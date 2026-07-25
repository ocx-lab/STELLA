## This code is adopted from https://github.com/haotian-liu/llava/
#    Copyright 2023 Haotian Liu 

#   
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
import json
import shutil
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
from loguru import logger
from stella.utils import rank0_log
from stella.model import *
from stella.constants import DEFAULT_PROT_PATCH_TOKEN, DEFAULT_PROT_START_TOKEN, DEFAULT_PROT_END_TOKEN, RESTYPES


def load_pretrained_model(model_path, model_base, model_name, args, load_8bit=False, load_4bit=False, device_map="auto", device='cuda', **kwargs):  #"auto", "balanced", "balanced_low_0", "sequential"
    if any(keyword in model_path for keyword in ['STELLA-Prot2Text']):
        '''
        xxx does not support `device_map='auto'`. 
        To implement support, the model class needs to implement the `_no_split_modules` attribute.
        '''
        device_map={"": "cuda"}
    kwargs = {"device_map": device_map, **kwargs}
    # kwargs['max_memory']={0: "35GiB", 1: "30GiB", "cpu": "30GiB"}
    
    if device != "cuda":
        kwargs['device_map'] = {"": device}

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch.float16

    if 'stella' in model_name.lower():
        # Load stella model
        if 'lora' in model_name.lower() and model_base is None:
            warnings.warn('There is `lora` in model name but no `model_base` is provided. If you are loading a LoRA model, please provide the `model_base` argument.')
        if 'lora' in model_name.lower() and model_base is not None:
            base_cfg=AutoConfig.from_pretrained(model_base)
            lora_cfg_pretrained = AutoConfig.from_pretrained(model_path)
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            new_vocab_size = lora_cfg_pretrained.vocab_size
            if base_cfg.vocab_size != lora_cfg_pretrained.vocab_size:
                rank0_log(f'Base model and lora model have different vocab size. Base model: {base_cfg.vocab_size}, lora model: {lora_cfg_pretrained.vocab_size}')
                rank0_log(f'Change the vocab_size of lora model config to {base_cfg.vocab_size} for merging base model')
                lora_cfg_pretrained.vocab_size = base_cfg.vocab_size
                
            rank0_log('Loading lora adapter + base model.')
            if 'llama' in model_name.lower():
                model = StellaLlamaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=lora_cfg_pretrained, **kwargs)
            elif 'mistral' in model_name.lower():
                model = StellaMistralForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=lora_cfg_pretrained, **kwargs)
            elif 'phi' in model_name.lower():
                model = StellaPhiForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=lora_cfg_pretrained, **kwargs)

            token_num, token_dim = model.lm_head.out_features, model.lm_head.in_features
            rank0_log(f'Token num of base model: {token_num}, token dim of base model: {token_dim}')
            
            # if model.lm_head.weight.shape[0] != token_num:
            #     model.lm_head.weight = torch.nn.Parameter(torch.empty(token_num, token_dim, device=model.device, dtype=model.dtype))
            #     model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(token_num, token_dim, device=model.device, dtype=model.dtype))

            if new_vocab_size!= token_num:
                rank0_log(f"Adjusting model vocab size from {token_num} to {new_vocab_size} to match the LoRA adapter.")
                model.resize_token_embeddings(new_vocab_size)
                
            if os.path.exists(os.path.join(model_path, 'non_lora_trainables.bin')):
                rank0_log(f'Loading non-lora-trainables from {os.path.join(model_path, "non_lora_trainables.bin")}')
                non_lora_trainables = torch.load(os.path.join(model_path, 'non_lora_trainables.bin'), map_location='cpu')
            else:
                # this is probably from HF Hub
                from huggingface_hub import hf_hub_download
                def load_from_hf(repo_id, filename, subfolder=None):
                    cache_file = hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        subfolder=subfolder)
                    return torch.load(cache_file, map_location='cpu')
                non_lora_trainables = load_from_hf(model_path, 'non_lora_trainables.bin')
            non_lora_trainables = {(k[11:] if k.startswith('base_model.') else k): v for k, v in non_lora_trainables.items()}

            if any(k.startswith('model.model.') for k in non_lora_trainables):
                non_lora_trainables = {(k[6:] if k.startswith('model.') else k): v for k, v in non_lora_trainables.items()}
            model.load_state_dict(non_lora_trainables, strict=False)
            rank0_log('Loaded non_lora_trainables weights.')

            from peft import PeftModel
            rank0_log('Loading LoRA weights...')
            model = PeftModel.from_pretrained(model, model_path)
            rank0_log('Merging LoRA weights...')
            model = model.merge_and_unload()
            rank0_log('Model is loaded...')
        elif model_base is not None:
            # load mm_projector + base model
            if 'stella' in model_base.lower():
                rank0_log('Loading projector + base model(stella_* model)')    
                cfg_pretrained = AutoConfig.from_pretrained(model_path)
                if 'llama' in model_name.lower():
                    rank0_log(f'kwargs: {kwargs}')
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaLlamaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)       
                if 'mistral' in model_name.lower():
                    rank0_log(f'kwargs: {kwargs}')
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaMistralForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)       
                if 'phi' in model_name.lower():
                    rank0_log(f'kwargs: {kwargs}')
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaPhiForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)       
                if 'gemma' in model_name.lower():
                    rank0_log(f'kwargs: {kwargs}')
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaGemmaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)       
                elif 'galactica' in model_name.lower():
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaGalacticaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
                else:
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = AutoModelForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)

                mm_prot_struc_projector_weights = torch.load(os.path.join(model_path, 'mm_prot_struc_projector.bin'), map_location='cpu')
                mm_prot_struc_projector_weights = {k: v.to(dtype=torch.float16) for k, v in mm_prot_struc_projector_weights.items()}
                model.load_state_dict(mm_prot_struc_projector_weights, strict=False)
            
            else: # only load the LLM model as the base model
                rank0_log('Loading projector + base model (only the LLM model)')    
                cfg_pretrained = AutoConfig.from_pretrained(model_path)
                if 'llama' in model_name.lower():
                    rank0_log(' - Loading projector + Llama 2 as base model')
                    rank0_log(f' - kwargs: {kwargs}')
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaLlamaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs) 
                if 'mistral' in model_name.lower():
                    rank0_log(' - Loading projector + Mistral as base model')
                    rank0_log(f' - kwargs: {kwargs}')
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaMistralForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs) 
                if 'phi' in model_name.lower():
                    rank0_log(' - Loading projector + Phi as base model')
                    rank0_log(f' - kwargs: {kwargs}')
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaPhiForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs) 
                if 'gemma' in model_name.lower():
                    rank0_log(' - Loading projector + Gemma as base model')
                    rank0_log(f' - kwargs: {kwargs}')
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaGemmaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs) 
                if 'galactica' in model_name.lower():
                    rank0_log(' - Loading projector + Galactica as base model')
                    rank0_log(f' - kwargs: {kwargs}')
                    tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
                    model = StellaGalacticaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs) 
                    
                model.get_model().initialize_prot_modules(cfg_pretrained, fsdp=None, args=args)
                prot_struc_tower = model.get_prot_struc_tower()
                prot_struc_tower.to(device=model.device)
                prot_struc_tower.requires_grad_(False)
            
        else:
            rank0_log(f'Loaded whole finetuned model: {model_name}.')
            rank0_log(f'kwargs: {kwargs}')
            if 'llama' in model_name.lower() or 'biomedgpt' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = StellaLlamaForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
            elif 'mistral' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path,use_fast=False)
                model = StellaMistralForCausalLM.from_pretrained(model_path,low_cpu_mem_usage=True, **kwargs)
                # rank0_log('Loaded whole finetuned stella-mistral model.')
                # rank0_log(f'kwargs: {kwargs}')
            elif 'phi' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path,use_fast=False)
                model = StellaPhiForCausalLM.from_pretrained(model_path,low_cpu_mem_usage=True, **kwargs)
                # rank0_log('Loaded whole finetuned stella-phi model.')
                # rank0_log(f'kwargs: {kwargs}')
            elif 'gemma' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = StellaGemmaForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)   
                # rank0_log('Loaded whole finetuned stella-gemma model.')
                # rank0_log(f'kwargs: {kwargs}')
            elif 'galactica' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = StellaGalacticaForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
                # rank0_log('Loaded whole finetuned stella-galactica model.')
                # rank0_log(f'kwargs: {kwargs}')
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
    else:
        # Load llm only
        if model_base is not None:
            # PEFT model
            from peft import PeftModel
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            model = AutoModelForCausalLM.from_pretrained(model_base, torch_dtype=torch.float16, low_cpu_mem_usage=True)
            rank0_log(f"Loading LoRA weights from {model_path}")
            model = PeftModel.from_pretrained(model, model_path)
            rank0_log(f"Merging weights")
            model = model.merge_and_unload()
            rank0_log('Convert to FP16...')
            model.to(torch.float16)
        else:
            rank0_log('Loading vanilla LLM...')
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
            if 'mistral' in model_path.lower() or 'llama' in model_path.lower():
                tokenizer.pad_token = tokenizer.unk_token
            model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)

    # if 'stella' in model_name.lower() and model_base is None: # after loading a whole finetuned stella model
    if 'stella' in model_name.lower():
        # mm_use_prot_start_end = getattr(model.config, "mm_use_prot_start_end", False)
        # mm_use_prot_patch_token = getattr(model.config, "mm_use_prot_patch_token", True)
        # # rank0_log(f'mm_use_prot_start_end,mm_use_prot_patch_token: {mm_use_prot_start_end},{mm_use_prot_patch_token}')
        
        # if mm_use_prot_patch_token:
        #     tokenizer.add_tokens([DEFAULT_PROT_PATCH_TOKEN], special_tokens=True)
        # if mm_use_prot_start_end:
        #     tokenizer.add_tokens([DEFAULT_PROT_START_TOKEN, DEFAULT_PROT_END_TOKEN], special_tokens=True)
        # model.resize_token_embeddings(len(tokenizer))
        
        mm_use_restype_tokens = getattr(model.config, "mm_use_restype_tokens", False)
        if mm_use_restype_tokens:
            tokenizer.add_tokens(RESTYPES, special_tokens=False)
            model.resize_token_embeddings(len(tokenizer))
        
        prot_struc_tower = model.get_prot_struc_tower()
        if prot_struc_tower is not None:
            if not prot_struc_tower.is_loaded:
                prot_struc_tower.load_model()
            prot_struc_tower.to(device=device, dtype=torch.bfloat16)
            rank0_log('Loaded protein structure tower for stella.')

        if hasattr(model.config, "freeze_prot") and model.config.freeze_prot is False:
            rank0_log('Update protein structure tower weights.')
            if 'lora' in model_name.lower():
                assert model_base is not None
                prot_struc_non_lora_trainables = {k[24:]: v for k, v in non_lora_trainables.items() if
                                            k.startswith('model.prot_struc_tower.')}
                prot_struc_tower.load_state_dict(prot_struc_non_lora_trainables, strict=False)
            else:
                assert model_base is None
                from safetensors.torch import load_file
                prot_struc_tower_weights = {}
                for file_name in os.listdir(model_path):
                    if file_name.endswith('safetensors'):
                        prot_struc_tower_weights.update(
                            {k[23:]: v for k, v in load_file(os.path.join(model_path, file_name)).items() if
                            k.startswith('model.prot_struc_tower.')})
                    elif file_name.startswith('pytorch_model') and file_name.endswith('bin'):
                        prot_struc_tower_weights.update(
                            {k[23:]: v for k, v in torch.load(os.path.join(model_path, file_name)).items() if
                            k.startswith('model.prot_struc_tower.')})
                prot_struc_tower.load_state_dict(prot_struc_tower_weights, strict=True)

    if hasattr(model.config, "model_max_length"):
        context_len = model.config.model_max_length
    else:
        context_len = 2048
    # model = torch.compile(model)
    return tokenizer, model, context_len
