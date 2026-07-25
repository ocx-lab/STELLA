#!/bin/bash
# Launch STELLA model worker for Gradio web demo.
# Usage: bash run_scripts/serve/step3.sh <model_path>

CUDA_VISIBLE_DEVICES=${CUDA_DEVICE:-0} python -m stella.serve.model_worker \
    --host 0.0.0.0 --controller http://localhost:8000 \
    --port 9002 --worker http://localhost:9002 \
    --model-path "$1"
