#!/bin/bash
# Stage 1: Train the multimodal projector (adapter) while freezing both LLM and protein encoder.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../configs/paths.sh"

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

num_train_epochs=1
mm_mlp_adapter_type="mlp2x_gelu"
timestamp=$(date +"%Y%m%d_%H%M%S")
output_dir="$OUTPUT_DIR/${llm_name}/STELLA-${llm_name}-${prot_encoder_name}-${data_name}-e${num_train_epochs}-stage1-${mm_mlp_adapter_type}-${timestamp}"
echo ""
echo -e "Output: $output_dir\n"

PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/esm:${PROJECT_ROOT}/Prot2Text:$PYTHONPATH"

deepspeed --master_port=${MASTER_PORT:-29500} stella/train/train.py \
    --deepspeed ds_configs/zero3.json \
    --model_name_or_path $selected_llm_path \
    --prompt_version $selected_prompt_version \
    --prot_struc_tower_path $selected_prot_encoder_path \
    --data_path $selected_data_path \
    --output_dir $output_dir \
    --num_train_epochs $num_train_epochs \
    --freeze_llm True \
    --freeze_prot True \
    --tune_mm_mlp_adapter True \
    --mm_mlp_adapter_type $mm_mlp_adapter_type \
    --bf16 True \
    --gradient_checkpointing True \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --save_strategy "steps" \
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
