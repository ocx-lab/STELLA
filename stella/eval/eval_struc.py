import os
import re
import argparse
import json
import torch
from tqdm import tqdm
from loguru import logger
from stella.constants import PROT_TOKEN_INDEX,DEFAULT_PROT_END_TOKEN,DEFAULT_PROT_START_TOKEN,DEFAULT_PROT_STRUC_TOKEN,DEFAULT_PROT_PATCH_TOKEN,PROT_PLACEHOLDER
from stella.conversation import conv_templates, SeparatorStyle
from stella.model.builder import load_pretrained_model
from stella.utils import disable_torch_init, jdump, rank0_log
from stella.mm_utils import tokenizer_prot_token, get_model_name_from_path, KeywordsStoppingCriteria
from transformers import GenerationConfig, set_seed, StoppingCriteriaList
import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")

import hydra


def read_eval_file(args):
    def get_struc_id_list(data_item):
        return data_item.get('pdb_id_list', data_item.get('PDB_id_list', data_item.get('AFDB_id_list')))

    def get_struc_id(data_item):
        return data_item.get('pdb_id', data_item.get('PDB_id', data_item.get('AFDB_id')))

    def get_eval_example(struc_id, embs_path):
        return os.path.join(embs_path, f'{struc_id}.pt')

    raw_seqs, swissprot_ids, struc_ids, user_questions, target_answers, eval_examples = [], [], [], [], [], []
    list_data_dict = json.load(open(args.test_data_path, "r"))

    if args.use_ICL_style:
        rank0_log('Using ICL-style testing samples...')
        for data_item in list_data_dict:
            user_questions.append(data_item['question'])
            target_answers.append(data_item['function'])
            swissprot_ids.append(data_item['swissprot_id'])
            struc_id_list_dict = get_struc_id_list(data_item)
            embs_path = os.path.join(os.path.dirname(args.test_data_path), 'embs_pt')
            struc_ids_ICL, eval_examples_ICL = [], []
            for struc_id in struc_id_list_dict.values():
                struc_ids_ICL.append(struc_id)
                eval_examples_ICL.append(get_eval_example(struc_id, embs_path))
            struc_ids.append(struc_ids_ICL)
            eval_examples.append(eval_examples_ICL)

    elif 'Enzyme' in args.test_data_path:
        rank0_log('Using Enzyme testing samples...')
        embs_path = os.path.join(os.path.dirname(args.test_data_path), 'embs_pt')
        for data_item in list_data_dict:
            struc_id = get_struc_id(data_item)
            user_questions.append(args.query)
            target_answers.append(data_item['enzyme_name'])
            struc_ids.append(struc_id)
            eval_examples.append(get_eval_example(struc_id, embs_path))

    else: # for function prediction
        for idx, data_item in enumerate(list_data_dict):
            struc_id = get_struc_id(data_item)
            conversation = data_item.get('conversations')
            if conversation:
                user_question = conversation[0]['value']
                target_answer = conversation[1]['value']
            elif 'multichoice' in args.test_data_path:
                sys_prompt = '''You are an expert in protein function prediction. {} Please respond to the question with an answer choice, which is either "A", "B", "C" or "D".'''
                user_question = sys_prompt.format(data_item['question'])
                target_answer = data_item['target']
            elif 'functional_prot_design' in args.test_data_path:
                sys_prompt = '''You are an expert in functional protein design. {} '''
                user_question = sys_prompt.format(data_item['question'])
                target_answer = data_item['target']
            else:
                user_question = args.query
                target_answer = data_item['function']
            struc_ids.append(struc_id)
            user_questions.append(user_question)
            target_answers.append(target_answer)
            raw_seqs.append(data_item['sequence'])
            swissprot_ids.append(data_item['swissprot_id'])
            if args.use_pdb_graph_embed:
                assert args.pdb_graph_embed_path is not None, "Please set --pdb_graph_embed_path to the directory containing Prot2Text pdb graph embeddings."
                pdb_graph_embed_path = args.pdb_graph_embed_path
                eval_example = os.path.join(pdb_graph_embed_path, f'{struc_id}_processed.pt')
            elif args.use_raw_afdb:
                assert args.raw_afdb_path is not None, "Please set --raw_afdb_path to the directory containing AlphaFold DB PDB files."
                eval_example = os.path.join(args.raw_afdb_path, f'{struc_id}.pdb')
            else:
                embs_path = os.path.join(os.path.dirname(args.test_data_path), 'embs_pt')
                eval_example = get_eval_example(struc_id, embs_path)
            eval_examples.append(eval_example)

    return raw_seqs, swissprot_ids, struc_ids, user_questions, target_answers, eval_examples

def eval_model(args):
    # Model
    set_seed(42)
    disable_torch_init()
    model_subdir, model_name = get_model_name_from_path(args.model_path)
    rank0_log(f'Using model_name: {model_name}')
    tokenizer, model, context = load_pretrained_model(args.model_path, args.model_base, model_name, args, args.load_8bit, args.load_4bit, device=args.device)
    
    os.makedirs(f'./results_eval/{model_subdir}', exist_ok=True)
    
    # assert f'{model_subdir}/Eval-{model_name}' in args.save_name, "please check the model path"
    
    params = {
        'top_k': '-K{}',
        'top_p': '-P{}',
        'temperature': '-T{}',
        'repetition_penalty': '-RP{}',
        'length_penalty': '-LP{}',
        'no_repeat_ngram_size': '-NRNS{}',
        'max_new_tokens': '-M{}'
    }
    for param, format_str in params.items():
        value = getattr(args, param, None)
        if value is not None:
            args.save_name += format_str.format(value)
    
    # conditions = {
    #     'test_SwissProt_v2401': "-SwissProt_v2401",
    # }
    # for key, suffix in conditions.items():
    #     if key in args.test_data_path:
    #         args.save_name += suffix
        
    rank0_log(f'The final save_name of the evaluation result file is: ./results_eval/{model_subdir}/{args.save_name}.json')
    
    if any(keyword in model_name.lower() for keyword in ['llama-2', 'llama2', 'llama_2', 'biomedgpt']):
        conv_mode = "stella_llama_2"  
    elif any(keyword in model_name.lower() for keyword in ['llama-3', 'llama3', 'llama_3']):
        conv_mode = "stella_llama_3"  
    elif any(keyword in model_name.lower() for keyword in ['phi-3', 'phi3', 'phi_3']):
        conv_mode = "stella_phi_3"  
    elif 'mistral' in model_name.lower():
        conv_mode = "stella_mistral"
    elif 'gemma' in model_name.lower():
        conv_mode = "stella_gemma"
    elif 'galactica' in model_name.lower():
        conv_mode = "stella_galactica"
    elif "v1" in model_name.lower():
        conv_mode = "stella_v1"
    else:
        conv_mode = "stella_v0"


    if args.conv_mode is not None and conv_mode != args.conv_mode:
        rank0_log('[WARNING] the auto inferred conversation mode is {}, while `--conv-mode` is {}, using {}'.format(conv_mode, args.conv_mode, args.conv_mode))
    else:
        args.conv_mode = conv_mode
        rank0_log(f'Using conv_mode: {args.conv_mode}')
    
    if args.test_data_path:
        raw_seqs, swissprot_ids, struc_ids, user_questions, target_answers, eval_examples = read_eval_file(args)
    else:
        # eval_examples = ['../STELLA/stella/eval/orig_pdb_files/5yh2.pdb']
        eval_examples = ['../STELLA/stella/eval/saprot_afdb_embs/AF-B4T0I5-F1-model_v4.pt']
    
    results = []
    with torch.inference_mode():
        for i in tqdm(range(0,len(eval_examples),args.batch_size)):
            current_batch_size = min(args.batch_size, len(eval_examples) - i)
            prompts=[]
            qs_list = user_questions[i:i+current_batch_size]
            for qs in qs_list:
                if not args.use_ICL_style:
                    qs = qs.replace(DEFAULT_PROT_STRUC_TOKEN,"").strip()
                    prot_token_se = DEFAULT_PROT_START_TOKEN + DEFAULT_PROT_STRUC_TOKEN + DEFAULT_PROT_END_TOKEN
                    if PROT_PLACEHOLDER in qs:
                        if getattr(model.config,'mm_use_prot_start_end',False):
                            qs = re.sub(PROT_PLACEHOLDER, prot_token_se, qs)
                        else:
                            qs = re.sub(PROT_PLACEHOLDER, DEFAULT_PROT_STRUC_TOKEN, qs)
                    else:
                        if getattr(model.config,'mm_use_prot_start_end',False):
                            qs = prot_token_se + "\n" + qs
                        else:
                            qs = DEFAULT_PROT_STRUC_TOKEN + "\n" + qs
                conv = conv_templates[args.conv_mode].copy()
                conv.append_message(conv.roles[0], qs)
                conv.append_message(conv.roles[1], None)
                prompt = conv.get_prompt()
                prompts.append(prompt)
            
            # if any(keyword in model_name.lower() for keyword in ['llama-3', 'llama3', 'llama_3']):
            #     tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids('<|finetune_right_pad_id|>')
                
            # input_ids = tokenizer_prot_token(prompt, tokenizer, PROT_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda() #torch.Size([1, 67])
            input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, PROT_TOKEN_INDEX, return_tensors='pt').cuda() for prompt in prompts], dim=0) #torch.Size([1, 29])
            keywords=[]
            if args.conv_mode == "stella_llama_3":
                stop_str = conv.sep
                keywords.append(stop_str)
            if args.conv_mode == "stella_mistral":
                stop_str = conv.sep2 if conv.sep_style != SeparatorStyle.TWO else conv.sep
                keywords.append(stop_str)
            if args.conv_mode == "stella_phi_3":
                stop_str = conv.sep
                keywords.append(stop_str)
                # keywords.append("<|endoftext|>")
                keywords.append("<|assistant|>")
                keywords.append("<|end|> <|assistant|>")
            stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

            if any(keyword in model_name.lower() for keyword in ['llama-3', 'llama3', 'llama_3']):
                terminators = [
                    tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|eot_id|>")
                ]
                eos_token_id = terminators
                pad_token_id = tokenizer.convert_tokens_to_ids('<|finetune_right_pad_id|>')
            else:
                eos_token_id = None
                pad_token_id = tokenizer.pad_token_id

            generation_config = GenerationConfig(
                # Parameters that control the length of the output
                max_new_tokens=args.max_new_tokens,
                # early_stopping=True,
                # Parameters that control the generation strategy
                do_sample=args.do_sample,
                num_beams=1,
                use_cache=True,
                # Parameters for manipulation of the model output logits
                top_k=args.top_k if args.top_k is not None else 50,
                top_p=args.top_p if args.top_p is not None else 1.0,
                temperature=args.temperature if args.temperature is not None else 1.0,
                repetition_penalty=args.repetition_penalty if args.repetition_penalty is not None else 1.0,
                length_penalty=args.length_penalty if args.length_penalty is not None else 1.0,
                no_repeat_ngram_size=args.no_repeat_ngram_size if args.no_repeat_ngram_size is not None else 0,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )

            output_ids = model.generate(
                input_ids,
                proteins = [ex for ex in eval_examples[i:i+current_batch_size]],
                generation_config=generation_config,
                stopping_criteria=[stopping_criteria],
            )
            # print(output_ids)
            # print(tokenizer.convert_ids_to_tokens(483)) # ine
            outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
            # print(outputs)
            if any(keyword in model_name.lower() for keyword in ['phi-3', 'phi3', 'phi_3']):
                outputs = [ output.split('<|end|>')[0].strip() if '<|end|>' in output
                           else output.split('<|end|> <|assistant|>')[0].strip() if '<|end|> <|assistant|>' in output 
                           else output.strip() 
                           for output in outputs]
            else:
                outputs = [output.strip() for output in outputs]
            if args.use_ICL_style:
                for j in range(current_batch_size):
                    saved_dict = dict(
                        swissprot_id=swissprot_ids[i:i+current_batch_size][j],
                        AFDB_id_list=struc_ids[i:i+current_batch_size][j],
                        user_question=user_questions[i:i+current_batch_size][j],
                        target_answer=target_answers[i:i+current_batch_size][j],
                        predict_answer=outputs[j],
                    )
                    results.append(saved_dict)
            elif 'Enzyme' in args.test_data_path:
                for j in range(current_batch_size):
                    saved_dict = dict(
                        struc_id=struc_ids[i:i+current_batch_size][j],
                        user_question=user_questions[i:i+current_batch_size][j],
                        target_answer=target_answers[i:i+current_batch_size][j],
                        predict_answer=outputs[j],
                    )
                    results.append(saved_dict)
            else:
                for j in range(current_batch_size):
                    saved_dict = dict(
                        sequence=raw_seqs[i:i+current_batch_size][j],
                        swissprot_id=swissprot_ids[i:i+current_batch_size][j],
                        struc_id=struc_ids[i:i+current_batch_size][j],
                        user_question=user_questions[i:i+current_batch_size][j],
                        target_answer=target_answers[i:i+current_batch_size][j],
                        predict_answer=outputs[j],
                    )
                    results.append(saved_dict)
       
            jdump(results, './results_eval/{}/{}.json'.format(model_subdir,args.save_name))
            
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--test_data_path", type=str, default='')
    parser.add_argument("--prot-trunc-length", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--query", type=str)
    parser.add_argument("--conv_mode", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--task", type=str, default='test')
    parser.add_argument("--load_8bit", action='store_true')
    parser.add_argument("--load_4bit", action='store_true')
    parser.add_argument("--bf16", action='store_true')
    parser.add_argument("--freeze_prot", default=True)
    parser.add_argument("--do_sample", type=bool, default=True)
    parser.add_argument("--max_new_tokens", type=int, default=400)#M
    parser.add_argument("--top_k", type=int,default=None)#P
    parser.add_argument("--top_p", type=float,default=None)#P
    parser.add_argument("--temperature", type=float,default=None)#T
    parser.add_argument("--repetition_penalty", type=float,default=None)#RP
    parser.add_argument("--length_penalty", type=float,default=None)#LP
    parser.add_argument("--no_repeat_ngram_size", type=int,default=None) #NRNS
    parser.add_argument("--use_raw_pdb", type=bool, default=False)
    parser.add_argument("--use_raw_afdb", type=bool, default=False)
    parser.add_argument("--use_pdb_graph_embed", type=bool, default=False)
    parser.add_argument("--use_ICL_style", action='store_true')
    parser.add_argument("--save_name", type=str, default="")
    
    
    args = parser.parse_args()
    eval_model(args)