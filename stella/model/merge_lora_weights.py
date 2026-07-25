import os
import argparse
from stella.model.builder import load_pretrained_model
from stella.mm_utils import get_model_name_from_path
import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="TypedStorage is deprecated")
from stella.utils import rank0_log

def merge_lora(args):
    assert args.ckpt_root_dir is not None, "Please set --ckpt_root_dir to the root directory of STELLA checkpoints."
    ckpt_root_dir = args.ckpt_root_dir
    model_subdir, model_name = get_model_name_from_path(os.path.join(ckpt_root_dir, args.lora_model))
    rank0_log(f'model_subdir: {model_subdir}')
    rank0_log(f'model_name: {model_name}')

    tokenizer, model, _  = load_pretrained_model(os.path.join(ckpt_root_dir, args.lora_model), args.base_model, model_name, args, device_map='cpu')

    saved_path = os.path.join(ckpt_root_dir, f"{model_subdir}/{model_name.replace('lora','merge')}")
    model.save_pretrained( saved_path)
    tokenizer.save_pretrained(saved_path)
    rank0_log(f'Saved model to {saved_path}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_model", type=str)
    parser.add_argument("lora_model", type=str)
    parser.add_argument("--ckpt_root_dir", type=str, required=True, help="root directory of STELLA checkpoints")

    args = parser.parse_args()

    merge_lora(args)
