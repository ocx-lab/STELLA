# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import wandb
import logging
import pathlib
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, List
import torch
import transformers
from transformers.trainer_utils import IntervalStrategy
import torch.distributed as dist
from stella import conversation as conversation_lib
from stella.model import *
from stella.utils import rank0_log
from stella.train.stella_trainer import stellaTrainer
from stella.datasets.prot_datasets import make_supervised_data_module
from Prot2Text.prot2text_model.tokenization_prot2text import Prot2TextTokenizer

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")
warnings.filterwarnings("ignore", category=UserWarning, message="Positional args are being deprecated")
warnings.filterwarnings("ignore", category=UserWarning, message="torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly.")

local_rank = None

transformers.set_seed(42)

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    prompt_version: Optional[str] = field(default="v0")
    freeze_llm: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    mm_mlp_adapter_type: Optional[str] = field(default='linear')
    prot_struc_tower_path: Optional[str] = field(default=None)
    freeze_prot: bool = field(default=False)
    pretrain_mm_mlp_prot_struc_adapter: Optional[str] = field(default=None)
    mm_use_restype_tokens: bool = field(default=False)
    two_in_one: bool = field(default=False)
    mm_esm_embeds_mode: Optional[str] = field(default="per_tok")


@dataclass
class DataArguments:
    # data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    data_path: List[str] = field(default_factory=list, metadata={"help": "List of dataset paths"})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    use_pdb_graph_embed: bool = False
    use_raw_pdb: bool = False
    use_raw_afdb: bool = False
    ICL: bool = field(default=False)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    use_fast: bool = field(default=True)
    cache_dir: Optional[str] = field(default=None)
    output_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
            "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_mlp_adapter_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
    dataloader_drop_last: bool = field(default=False)
    skip_memory_metrics: bool = field(default=True)
    debug_only: bool = field(default=False)
    run_name_specified: str = ""
    resume_from_checkpoint: str = ""
    

def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param

# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v, name=k) for k, v in to_return.items()}
    return to_return


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    # Explicitly include the embedding layer parameters
    embedding_params = {k: t for k, t in named_params if any(key_match in k for key_match in ['embed_tokens','lm_head'])}
    to_return.update(embedding_params)
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def get_prot_encoder_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t.to(torch.float32) for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    multimodal_keywords = ['mm_prot_struc_projector', 'prot_struc_tower']
    for name, module in model.named_modules():
        if any(keyword in name for keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names: # needed for 16-bit
        lora_module_names.remove('lm_head')
    rank0_log(f'LoRA target modules: {list(lora_module_names)}')
    return list(lora_module_names)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    if getattr(trainer.args, "tune_mm_mlp_adapter", False) and not getattr(trainer.args, "two_in_one", False):
        rank0_log('Save pre-trained adapter at the end of stage-1 training.')
        # Only save Adapter
        trainer.model.config.save_pretrained(output_dir)
        keys_to_match_prot = ['mm_prot_struc_projector']

        if getattr(trainer.model.config, "mm_use_restype_tokens", None):
            keys_to_match_prot.extend(['embed_tokens','lm_head'])

        weight_to_save = get_mm_adapter_state_maybe_zero_3(trainer.model.named_parameters(), keys_to_match_prot)

        current_folder = output_dir.split('/')[-1]
        parent_folder = os.path.dirname(output_dir)
        if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
            if current_folder.startswith('checkpoint-'):
                mm_projector_folder_struc = os.path.join(parent_folder, "mm_prot_struc_projector")
                os.makedirs(mm_projector_folder_struc, exist_ok=True)
                if getattr(trainer.model.config,"mm_prot_struc_tower",None):
                    torch.save(weight_to_save, os.path.join(mm_projector_folder_struc, f'{current_folder}.bin'))

            else:
                if getattr(trainer.model.config,"mm_prot_struc_tower",None):
                    torch.save(weight_to_save, os.path.join(output_dir, f'mm_prot_struc_projector.bin'))
                    
        if not getattr(trainer.model.config, "freeze_prot", True):
            rank0_log('Save fine-tuned protein encoder at the end of stage-1 training.')
            if "prot2text" in trainer.model.config.mm_prot_struc_tower.lower():
                keys_to_match = ['prot_struc_tower']
                state_dict_prot_encoder = get_prot_encoder_state_maybe_zero_3(trainer.model.named_parameters(), keys_to_match)
                trainer.model.save_pretrained(os.path.join(output_dir,'prot_encoder/'), state_dict=state_dict_prot_encoder, safe_serialization=False)
                # replace config file
                import shutil
                src_config = os.path.join(trainer.model.config.mm_prot_struc_tower, 'config.json')
                dst_config = os.path.join(output_dir,'prot_encoder','config.json')
                shutil.copy2(src_config, dst_config)
                tokenizer = Prot2TextTokenizer.from_pretrained(trainer.model.config.mm_prot_struc_tower)
                tokenizer.save_pretrained(os.path.join(output_dir,'prot_encoder/'))
        return

    rank0_log('Finally save the whole finetuned model at the end of stage-2 training. or two_in_one mode.')
    if trainer.deepspeed:
        rank0_log('trainer.deepspeed is True')
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, cpu_state_dict)

def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))
    rank0_log(f'NUM_SPECIAL_TOKENS:{num_new_tokens}')
    if num_new_tokens > 0:
        _update_embeddings(model, num_new_tokens)

    _set_embedding_requires_grad(model, input=True, output=True)

def _update_embeddings(model, num_new_tokens):
    rank0_log("Update the embeddings with average values for new added specical tokens.")
    input_embeddings = model.get_input_embeddings().weight.data
    output_embeddings = model.get_output_embeddings().weight.data
    embedding_dim = input_embeddings.size(1)
    
    input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
    output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

    input_embeddings[-num_new_tokens:] = input_embeddings_avg.expand(num_new_tokens, embedding_dim)
    output_embeddings[-num_new_tokens:] = output_embeddings_avg.expand(num_new_tokens, embedding_dim)
    
    input_embeddings[-num_new_tokens:] = input_embeddings[-num_new_tokens:].float()
    output_embeddings[-num_new_tokens:] = output_embeddings[-num_new_tokens:].float()


def _set_embedding_requires_grad(model, input=True, output=True):
    rank0_log("Set requires_grad for input and output embeddings of new added specical tokens.")
    for p in model.get_input_embeddings().parameters():
        p.requires_grad = input
    for p in model.get_output_embeddings().parameters():
        p.requires_grad = output

def train(attn_implementation=None):
    global local_rank
    
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    assert not (training_args.lora_enable and not model_args.freeze_llm), "lora_enable and freeze_llm should be TRUE at the same time."
    if training_args.run_name_specified != "":
        training_args.output_dir += '-'+ training_args.run_name_specified
    if training_args.debug_only:
        training_args.output_dir += '-debug_only'
    rank0_log(f'The final output_dir is: {training_args.output_dir}')
    training_args.run_name = os.path.basename(training_args.output_dir)
    
    local_rank = training_args.local_rank
    compute_dtype = (torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))
    
    bnb_model_from_pretrained_args = {}
    if training_args.bits in [4, 8]:
        from transformers import BitsAndBytesConfig
        bnb_model_from_pretrained_args.update(dict(
            # device_map={"": training_args.device},
            load_in_4bit=training_args.bits == 4,
            load_in_8bit=training_args.bits == 8,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=training_args.bits == 4,
                load_in_8bit=training_args.bits == 8,
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=training_args.double_quant,
                bnb_4bit_quant_type=training_args.quant_type # {'fp4', 'nf4'}
            )))

    if model_args.prot_struc_tower_path is not None:
        if 'llama' in model_args.model_name_or_path.lower() or 'biomedgpt' in model_args.model_name_or_path.lower():
            rank0_log('Start training StellaLlamaForCausalLM...')
            model = StellaLlamaForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
                **bnb_model_from_pretrained_args
            )
        elif 'mistral' in model_args.model_name_or_path.lower():
            rank0_log('Start training StellaMistralForCausalLM...')
            model = StellaMistralForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
                **bnb_model_from_pretrained_args
            )
        elif 'phi' in model_args.model_name_or_path.lower():
            rank0_log('Start training StellaPhiForCausalLM...')
            model = StellaPhiForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
                **bnb_model_from_pretrained_args
            )
        elif 'gemma' in model_args.model_name_or_path.lower():
            rank0_log('Start training StellaGemmaForCausalLM...')
            model = StellaGemmaForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
                **bnb_model_from_pretrained_args
            )
        elif 'biomedlm' in model_args.model_name_or_path.lower():
            rank0_log('Start training StellaBioMedLMForCausalLM...')
            model = StellaBioMedLMForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
                **bnb_model_from_pretrained_args
            )
        elif 'galactica' in model_args.model_name_or_path.lower():
            rank0_log('Start training StellaGalacticaForCausalLM...')
            config = transformers.AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
            model = StellaGalacticaForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                config=config,
                cache_dir=training_args.cache_dir,
            )
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            **bnb_model_from_pretrained_args
        )

    model.config.use_cache = False
    
    if model_args.freeze_llm:
        rank0_log("LLM is frozen.") 
        if 'biomedlm' in model_args.model_name_or_path.lower():
            model.transformer.requires_grad_(False)
        else:
            model.model.requires_grad_(False)
    else:
        rank0_log("LLM is NOT frozen!") 
    model.config.freeze_llm = training_args.freeze_llm = model_args.freeze_llm
    
    if training_args.bits in [4, 8]:
        from peft import prepare_model_for_kbit_training
        model.config.torch_dtype=(torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32))
        loaded_in_kbit = getattr(model, "is_loaded_in_8bit", False)
        rank0_log('loaded_in_kbit:',loaded_in_kbit)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=training_args.gradient_checkpointing)

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=find_all_linear_names(model),
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            task_type="CAUSAL_LM",
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        rank0_log("Adding LoRA adapters...")
        model = get_peft_model(model, lora_config)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        # model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if model_args.prompt_version == "v0":
        rank0_log(f'Using prompt_version: {model_args.prompt_version}')
        if tokenizer.pad_token is None:
            smart_tokenizer_and_embedding_resize(
                special_tokens_dict=dict(pad_token="[PAD]"),
                tokenizer=tokenizer,
                model=model,)
    elif 'alpaca' in model_args.prompt_version and 'galactica' in model_args.model_name_or_path.lower():
        smart_tokenizer_and_embedding_resize(
                special_tokens_dict=dict(bos_token="<s>",pad_token="<pad>",eos_token="</s>",unk_token="<unk>"),
                tokenizer=tokenizer,
                model=model,)
        if model_args.prompt_version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.prompt_version]
        rank0_log(f'Using conversation template: {conversation_lib.default_conversation} for galactica')
    elif any(keyword in model_args.prompt_version for keyword in ['llama_2','llama2', 'llama_2', 'mistral']):
        tokenizer.pad_token = tokenizer.unk_token
        if model_args.prompt_version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.prompt_version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["stella_mistral"]
        rank0_log(f'Using conversation template: {conversation_lib.default_conversation} for llama-2 or mistral model')
    elif any(keyword in model_args.prompt_version for keyword in ['llama-3', 'llama3', 'llama_3']):
        if training_args.lora_enable:
            rank0_log("LoRA tuning for llama-3 model, setting pad_token_id to <|finetune_right_pad_id|>")
        elif model_args.freeze_llm:
            rank0_log("Setting pad_token_id to <|finetune_right_pad_id|> for llama-3 model")
        else:
            rank0_log("Full SFT for llama-3 model, setting pad_token_id to <|finetune_right_pad_id|>")
        tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids('<|finetune_right_pad_id|>')
        if model_args.prompt_version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.prompt_version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["stella_llama_3"]
        rank0_log(f'Using conversation template: {conversation_lib.default_conversation} for llama-3 model')
    elif any(keyword in model_args.prompt_version for keyword in ['phi_3','phi3', 'phi_3']):
        if model_args.prompt_version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.prompt_version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["stella_phi_3"]
        rank0_log(f'Using conversation template: {conversation_lib.default_conversation} for phi-3 model')
    else: # prompt_version: plain
        if any(keyword in model_args.model_name_or_path.lower() for keyword in ['llama-2', 'llama2', 'llama_2', 'mistral', 'biomedgpt']):
            tokenizer.pad_token = tokenizer.unk_token
        if any(keyword in model_args.model_name_or_path.lower() for keyword in ['llama-3', 'llama3', 'llama_3']):
            if tokenizer.pad_token is None:
                rank0_log(f"setting pad_token_id to <|finetune_right_pad_id|> for llama_3")
                tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids('<|finetune_right_pad_id|>')
        if model_args.prompt_version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.prompt_version]
        rank0_log(f'Using conversation template: {conversation_lib.default_conversation}')
    
    model.config.deepspeed = model_args.deepspeed = training_args.deepspeed

    # Initialize protein encoder modules
    if model_args.prot_struc_tower_path is not None:
        model.get_model().initialize_prot_modules(model_args=model_args, fsdp=training_args.fsdp)
        
        prot_struc_tower = model.get_prot_struc_tower()
        if prot_struc_tower is not None:
            prot_struc_tower.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)

        data_args.is_multimodal = True

        model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
        model.config.two_in_one = training_args.two_in_one = model_args.two_in_one
        if model_args.tune_mm_mlp_adapter:
            if prot_struc_tower is not None:
                if model.get_model().mm_prot_struc_projector is not None:
                    for p in model.get_model().mm_prot_struc_projector.parameters():
                        p.requires_grad = True

        model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter  #stage-2
        if training_args.freeze_mm_mlp_adapter:
            if prot_struc_tower is not None:
                if model.get_model().mm_prot_struc_projector is not None:
                    for p in model.get_model().mm_prot_struc_projector.parameters():
                        p.requires_grad = False

        if training_args.bits in [4, 8]:
            model.get_model().mm_prot_struc_projector.to(dtype=compute_dtype, device=training_args.device)

        model.config.mm_use_restype_tokens = data_args.mm_use_restype_tokens = model_args.mm_use_restype_tokens
        training_args.use_restype_tokens = model_args.mm_use_restype_tokens
        model.config.mm_mlp_adapter_lr = training_args.mm_mlp_adapter_lr
        model.initialize_prot_tokenizer(model_args, tokenizer=tokenizer)

    if model_args.freeze_prot:
        rank0_log('Protein encoder is frozen.')
    else:
        rank0_log('Protein encoder is NOT frozen.')
        prot_struc_tower.requires_grad_(True)
    model.config.freeze_prot = training_args.freeze_prot = model_args.freeze_prot        
            
    if training_args.bits in [4, 8]:
        from peft.tuners.lora import LoraLayer
        for name, module in model.named_modules():
            if isinstance(module, LoraLayer):
                if training_args.bf16:
                    module = module.to(torch.bfloat16)
            if 'norm' in name:
                module = module.to(torch.float32)
            if 'lm_head' in name or 'embed_tokens' in name:
                if hasattr(module, 'weight'):
                    if training_args.bf16 and module.weight.dtype == torch.float32:
                        module = module.to(torch.bfloat16)

    data_args.per_device_train_batch_size = training_args.per_device_train_batch_size
    data_args.per_device_eval_batch_size = training_args.per_device_eval_batch_size
    data_module = make_supervised_data_module(tokenizer=tokenizer,data_args=data_args)
            
    trainer = stellaTrainer(model=model,
                    tokenizer=tokenizer,
                    args=training_args,
                    **data_module)
    
    if trainer.state and trainer.state.is_world_process_zero:
        try:
            wandb.init(project="STELLA", 
                       name=training_args.run_name, 
                       group=model_args.model_name_or_path.split('/')[-2],
                       resume = "allow",
                    )
        except Exception as e:
            rank0_log(f"wandb init failed: {e}")
            
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        print('resuming...')
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()
    model.config.use_cache = True

    if training_args.lora_enable:
        state_dict = get_peft_state_maybe_zero_3(model.named_parameters(), training_args.lora_bias)
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(model.named_parameters())
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            if training_args.save_strategy == IntervalStrategy.STEPS:
                model.config.save_pretrained(training_args.output_dir)
                model.save_pretrained(training_args.output_dir, state_dict=state_dict)
                torch.save(non_lora_state_dict, os.path.join(training_args.output_dir, 'non_lora_trainables.bin'))
            else:
                pass
    else:
        safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
