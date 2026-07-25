import argparse
import torch
import re
import os
from Bio.PDB import PDBParser  # 用于解析 PDB 文件
from stella.constants import PROT_TOKEN_INDEX, DEFAULT_PROT_START_TOKEN, DEFAULT_PROT_END_TOKEN, DEFAULT_PROT_STRUC_TOKEN, PROT_PLACEHOLDER
from stella.conversation import conv_templates, SeparatorStyle
from stella.model.builder import load_pretrained_model
from stella.utils import disable_torch_init, rank0_log
from stella.mm_utils import tokenizer_prot_token, get_model_name_from_path, KeywordsStoppingCriteria
from transformers import TextStreamer, GenerationConfig

import re

def replace_header_id(text):
    if 'user' in text:
        pattern = r"<\|start_header_id\|>user<\|end_header_id\|>\n*"
        replaced_text = re.sub(pattern, "User:\n", text)
    elif 'assisant' in text:
        pattern = r"<\|start_header_id\|>assisant<\|end_header_id\|>\n*:"
        replaced_text = re.sub(pattern, "Assistant:\n", text)
    return replaced_text

def parse_pdb_file(pdb_path):
    """从 PDB 文件解析出蛋白质结构信息"""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('protein_structure', pdb_path)
    atoms = [atom.get_name() for atom in structure.get_atoms()]
    return atoms  # 这里返回的只是原子名称，可以根据需求提取更详细的结构信息

def main(args):
    # 禁用 PyTorch 的初始化
    disable_torch_init()

    model_subdir, model_name = get_model_name_from_path(args.model_path)
    rank0_log(f'Using: {model_name}')
    tokenizer, model, _ = load_pretrained_model(args.model_path, args.model_base, model_name, args.load_8bit, args.load_4bit, device=args.device)

    if 'llama-2' in model_name.lower():
        conv_mode = "stella_llama_2"
    if 'llama-3' in model_name.lower():
        conv_mode = "stella_llama_3"
    elif 'mistral' in model_name.lower():
        conv_mode = "stella_mistral"
    elif 'galactica' in model_name.lower():
        conv_mode = "stella_galactica"
    elif "v1" in model_name.lower():
        conv_mode = "stella_v1"
    elif "mpt" in model_name.lower():
        conv_mode = "mpt"
    elif 'galactica_ft_opi' in model_name.lower():
        conv_mode = "vicuna_v1"
    else:
        conv_mode = "stella_v0"

    rank0_log(f'conv_mode: {conv_mode}')
    
    if args.conv_mode is not None and conv_mode != args.conv_mode:
        print('[WARNING] the auto-inferred conversation mode is {}, while `--conv-mode` is {}, using {}'.format(conv_mode, args.conv_mode, args.conv_mode))
    else:
        args.conv_mode = conv_mode
        rank0_log(f'Using conv_mode: {args.conv_mode}')

    conv = conv_templates[args.conv_mode].copy()
    if "mpt" in model_name.lower():
        roles = ('user', 'assistant')
    elif 'llama-3' in model_name.lower():
        roles = ('User', 'Assistant')
    else:
        roles = conv.roles
    
    generation_config = GenerationConfig(
        do_sample=True if args.temperature > 0 else False,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        use_cache=True,
        bos_token_id=tokenizer.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    
    total_structures = None

    if args.prot_struc:
        total_structures = [args.prot_struc]  # 解析 PDB 文件
        print("protein received:", total_structures)

    while True:
        try:
            qs = input(f"{roles[0]}: ")
        except EOFError:
            qs = ""
        if not qs:
            print("exit...")
            break
        print(f"{roles[1]}: ", end="")

        conv.append_message(conv.roles[0], qs)

        if total_structures:
            proteins = {'proteins': total_structures}
        else:
            proteins = {"proteins": None}

        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_prot_token(prompt, tokenizer, PROT_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(model.device)
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
        streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                **proteins,
                streamer=streamer,
                generation_config=generation_config,
                stopping_criteria=[stopping_criteria],
            )
        
        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        conv.messages[-1][-1] = outputs

        # if args.debug:
        #     print("\n", {"prompt": prompt, "outputs": outputs}, "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    # parser.add_argument("--prot-sequence", type=str, default='MKTPEDRVFRATDEYSDFVMACRYKGNEREFVIASHDKLNEAQVETLTSYLSGEWFKKTYITGIMNDSDGVLSQHEEYGDEVFCQPLDELRVDRYIMMV')
    parser.add_argument("--prot_struc", type=str, default="../STELLA/stella/eval/orig_pdb_files/5yh2.pdb")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--conv-mode", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=4000)
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    main(args)