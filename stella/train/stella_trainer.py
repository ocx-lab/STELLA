import os
import json
import torch
import dataclasses
from torch import nn,Tensor
from typing import Optional
from stella.utils import rank0_log
from transformers import Trainer
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    logger,
)
import logging
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR, IntervalStrategy
from Prot2Text.prot2text_model.tokenization_prot2text import Prot2TextTokenizer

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
    to_return = {k: maybe_zero_3(v, ignore_status=True, name=k).cpu() for k, v in to_return.items()}
    return to_return

def get_prot_encoder_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


class stellaTrainer(Trainer):

    def create_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        # """

        opt_model = self.model_wrapped if is_sagemaker_mp_enabled() else self.model

        if self.optimizer is None:
            decay_parameters = self.get_decay_parameter_names(opt_model)
            if self.args.mm_mlp_adapter_lr is not None:
                projector_parameters = [name for name, _ in opt_model.named_parameters() if "_projector" in name]
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() 
                            if (n in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() 
                            if (n not in decay_parameters and n not in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() 
                            if (n in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.mm_mlp_adapter_lr,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() 
                            if (n not in decay_parameters and n in projector_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.mm_mlp_adapter_lr,
                    },
                ]
            else:   
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() 
                            if (n in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() 
                            if (n not in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]

            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)


            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped/2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped/2**20}M params")

        return self.optimizer

    def _save_checkpoint(self, model, trial, metrics=None):
        
        if self.args.save_strategy == IntervalStrategy.STEPS:
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        elif self.args.save_strategy == IntervalStrategy.EPOCH:
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-e{round(self.state.epoch)}-{self.state.global_step}"
        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)
        
        if getattr(self.args, 'tune_mm_mlp_adapter', False) and not getattr(self.args, 'two_in_one', False):
            # Only save the multimodal adapter
            rank0_log(f'_save_checkpoint for adapter in stage_1 to {output_dir}')
            keys_to_match_prot_struc = ['mm_prot_struc_projector']

            if getattr(self.args, "mm_use_restype_token", False):
                keys_to_match_prot_struc.extend(['embed_tokens', 'embed_in'])

            weight_to_save_struc = get_mm_adapter_state_maybe_zero_3(self.model.named_parameters(), keys_to_match_prot_struc)

            if self.args.local_rank == 0 or self.args.local_rank == -1:
                self.model.config.save_pretrained(output_dir)

                if getattr(self.model.config,"mm_prot_struc_tower", None):
                    torch.save(weight_to_save_struc, os.path.join(output_dir, f'mm_prot_struc_projector.bin'))

            if not getattr(self.model.config, 'freeze_prot', True):
                rank0_log('_save_checkpoint for protein encoder in stage_1')
                if "prot2text" in self.model.config.mm_prot_struc_tower.lower():
                    keys_to_match = ['prot_struc_tower']
                    state_dict_prot_encoder = get_prot_encoder_state_maybe_zero_3(self.model.named_parameters(), keys_to_match)
                    rank0_log(f'prot2text: {self.model.model.prot_struc_tower.model.encoder.fc0.weight}')
                    rank0_log(f'prot2text: {self.model.model.prot_struc_tower.model.encoder.fc0.weight.grad}')
                    self.model.save_pretrained(os.path.join(output_dir,'prot_encoder/'), state_dict=state_dict_prot_encoder, safe_serialization=False)
                    # replace config file
                    import shutil
                    src_config = os.path.join(self.model.config.mm_prot_struc_tower, 'config.json')
                    dst_config = os.path.join(output_dir,'prot_encoder','config.json')
                    shutil.copy2(src_config, dst_config)
                    tokenizer = Prot2TextTokenizer.from_pretrained(self.model.config.mm_prot_struc_tower)
                    tokenizer.save_pretrained(os.path.join(output_dir,'prot_encoder/'))
                if "saprot" in self.model.config.mm_prot_struc_tower.lower():
                    keys_to_match = ['prot_struc_tower']
                    state_dict_prot_encoder = get_prot_encoder_state_maybe_zero_3(self.model.named_parameters(), keys_to_match)
                    rank0_log(f'saprot: {self.model.model.prot_struc_tower.model.layers[0].fc1.weight}')
                    rank0_log(f'saprot: {self.model.model.prot_struc_tower.model.layers[0].fc1.weight.grad}')
                    self.model.save_pretrained(os.path.join(output_dir,'prot_encoder/'), state_dict=state_dict_prot_encoder, safe_serialization=False)
                    
        else:
            rank0_log('_save_checkpoint for stage_2 or two_in_one-stage')
            if not getattr(self.model.config, 'freeze_prot', True):
                rank0_log('_save_checkpoint for protein encoder in stage_2')
                keys_to_match = ['prot_struc_tower']
                state_dict_prot_encoder = get_prot_encoder_state_maybe_zero_3(self.model.named_parameters(), keys_to_match)

            if self.args.save_strategy == IntervalStrategy.STEPS:
                super(stellaTrainer, self)._save_checkpoint(model, trial, metrics)
            elif self.args.save_strategy == IntervalStrategy.EPOCH:
                if self.args.lora_enable:
                    old_output_dir = self.args.output_dir
                    self.args.output_dir = output_dir
                    super(stellaTrainer, self)._save_checkpoint(model, trial, metrics)
                    self.args.output_dir = old_output_dir

                    state_dict = get_peft_state_maybe_zero_3(model.named_parameters(), self.args.lora_bias)
                    non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(model.named_parameters())
                    if self.args.local_rank == 0 or self.args.local_rank == -1:
                        self.model.config.save_pretrained(output_dir)
                        self.model.save_pretrained(output_dir, state_dict=state_dict)
                        torch.save(non_lora_state_dict, os.path.join(output_dir, 'non_lora_trainables.bin'))
                else:
                    old_output_dir = self.args.output_dir
                    self.args.output_dir = output_dir
                    super(stellaTrainer, self)._save_checkpoint(model, trial, metrics)
                    self.args.output_dir = old_output_dir

    def save_state(self):
        """
        Saves the Trainer state, since Trainer.save_model saves only the tokenizer with the model

        Under distributed environment this is done only for a process with rank 0.
        """
        if not self.is_world_process_zero():
            return

        path = os.path.join(self.args.output_dir, "trainer_state.json")
        self.save_to_json(path)
        
    def save_to_json(self, json_path: str):
        """Save the content of this instance in JSON format inside `json_path`."""
        instance_dict = dataclasses.asdict(self.state)
        if getattr(self.args, 'tune_mm_mlp_adapter', False):
            for key, value in instance_dict.items():
                if key == 'log_history':
                    value = [
                        {**v, 'grad_norm': float(v['grad_norm'].to('cpu').numpy())}
                        for v in value
                        if 'grad_norm' in v and isinstance(v['grad_norm'], torch.Tensor)
                    ]
                    instance_dict[key] = value
                instance_dict[key] = value
            
        json_string = json.dumps(instance_dict, indent=2, sort_keys=True) + "\n"
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(json_string)