#!/bin/bash
# Stage 2: Fine-tune the LLM with the pretrained adapter from Stage 1.
# Usage: bash run_scripts/train_stage2.sh [--adapter_path /path/to/mm_prot_struc_projector.bin]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../configs/paths.sh"

# Parse optional --adapter_path argument
adapter_path=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --adapter_path) adapter_path="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Select LLM
echo "Enter a number to select a LLM:"
select llm_name in "${!LLM_PATHS[@]}"; do
    if [ -n "$llm_name" ]; then
        selected_llm_path="${LLM_PATHS[$llm_name]}"
        selected_prompt_version="${LLM_TO_PROMPT[$llm_name]}"
        echo "LLM: $llm_name  |  Prompt: $selected_prompt_version"
        break
    else
        echo "Invalid selection. Please try again."
    fi
done

# Select protein encoder
echo ""
echo "Enter a number to select a protein encoder:"
select prot_encoder_name in "${!PROT_ENCODER_PATHS[@]}"; do
    if [ -n "$prot_encoder_name" ]; then
        selected_prot_encoder_path="${PROT_ENCODER_PATHS[$prot_encoder_name]}"
        echo "Encoder: $prot_encoder_name"

        # Select data (filtered by encoder)
        allowed_data_names=(${ENCODER_TO_DATA[$prot_encoder_name]})
        echo ""
        echo "Enter a number to select training data:"
        select data_name in "${allowed_data_names[@]}"; do
            if [ -n "$data_name" ]; then
                selected_data_path="${DATA_PATHS[$data_name]}"
                echo "Data: $data_name"
                break
            else
                echo "Invalid selection. Please try again."
            fi
        done
        break
    else
        echo "Invalid selection. Please try again."
    fi
done

# Prompt for adapter path if not provided via argument
if [ -z "$adapter_path" ]; then
    echo ""
    read -p "Enter the path to pretrained adapter (mm_prot_struc_projector.bin from Stage 1): " adapter_path
fi

if [ ! -f "$adapter_path" ]; then
    echo "ERROR: Adapter file not found: $adapter_path"
    exit 1
fi
echo "Adapter: $adapter_path"

num_train_epochs=1
mm_mlp_adapter_type="mlp2x_gelu"
timestamp=$(date +"%Y%m%d_%H%M%S")
output_dir="$OUTPUT_DIR/${llm_name}/STELLA-${llm_name}-${prot_encoder_name}-${data_name}-e${num_train_epochs}-stage2-${mm_mlp_adapter_type}-${timestamp}"
echo ""
echo -e "Output: $output_dir\n"

PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/esm:${PROJECT_ROOT}/Prot2Text:$PYTHONPATH"

deepspeed --master_port=${MASTER_PORT:-29500} stella/train/train.py \
    --deepspeed ds_configs/zero3_offload.json \
    --model_name_or_path $selected_llm_path \
    --prompt_version $selected_prompt_version \
    --prot_struc_tower_path $selected_prot_encoder_path \
    --data_path $selected_data_path \
    --output_dir $output_dir \
    --num_train_epochs $num_train_epochs \
    --pretrain_mm_mlp_prot_struc_adapter $adapter_path \
    --freeze_llm False \
    --freeze_prot True \
    --freeze_mm_mlp_adapter False \
    --mm_mlp_adapter_type $mm_mlp_adapter_type \
    --mm_mlp_adapter_lr 2e-4 \
    --bf16 True \
    --gradient_checkpointing True \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --save_strategy "epoch" \
    --save_steps 500 \
    --save_total_limit 1 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --warmup_steps 48 \
    --logging_steps 1 \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to wandb \
    --save_safetensor False \
    --eval_strategy "no"
