#!/bin/bash
# Evaluate a trained STELLA model on test data.
# Usage: bash run_scripts/eval.sh <gpu_id> [--model_path /path/to/model]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../configs/paths.sh"

gpu_id=${1:-0}
shift 2>/dev/null

# Parse optional --model_path argument
model_path=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --model_path) model_path="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# Prompt for model path if not provided
if [ -z "$model_path" ]; then
    echo ""
    read -p "Enter the path to your trained STELLA model: " model_path
fi

if [ ! -d "$model_path" ]; then
    echo "ERROR: Model directory not found: $model_path"
    exit 1
fi
echo "Model: $model_path"

# Extract model name from path for save_name
stella_model_name=$(basename "$model_path")

# Select test data
echo ""
echo "Enter a number to select test data:"
select test_data_name in "${!TEST_DATA_PATHS[@]}"; do
    if [ -n "$test_data_name" ]; then
        selected_test_data_path="${TEST_DATA_PATHS[$test_data_name]}"
        selected_user_prompt="${TEST_DATA_TO_USER_PROMPT[$test_data_name]}"
        echo "Test data: $test_data_name"
        echo "User prompt: $selected_user_prompt"
        break
    else
        echo "Invalid selection. Please try again."
    fi
done

# Auto-detect conv_mode based on model name keywords
shopt -s nocasematch
case "$stella_model_name" in
    *deepseek*qwen*|*qwen*deepseek*) selected_conv_mode="stella_deepseek_r1_distill_qwen" ;;
    *deepseek*llama*|*llama*deepseek*) selected_conv_mode="stella_deepseek_r1_distill_llama" ;;
    *qwen*) selected_conv_mode="stella_qwen" ;;
    *llama3*|*llama-3*) selected_conv_mode="stella_llama_3" ;;
    *mistral*) selected_conv_mode="stella_mistral" ;;
    *phi*) selected_conv_mode="stella_phi_3" ;;
    *biomedgpt*) selected_conv_mode="stella_llama_2" ;;
    *) selected_conv_mode="stella_llama_3" ;;
esac
shopt -u nocasematch
echo "Conv mode: $selected_conv_mode"

bs=1
save_name="${stella_model_name}-${test_data_name}_bs${bs}"
echo "Results file: $save_name"

PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/esm:${PROJECT_ROOT}/Prot2Text:$PYTHONPATH"

CUDA_VISIBLE_DEVICES=$gpu_id python stella/eval/eval_struc.py \
    --model_path $model_path \
    --test_data_path $selected_test_data_path \
    --save_name $save_name \
    --conv_mode $selected_conv_mode \
    --top_p 0.75 \
    --temperature 0.2 \
    --max_new_tokens 1000 \
    --do_sample True \
    --query "$selected_user_prompt" \
    --batch_size $bs
