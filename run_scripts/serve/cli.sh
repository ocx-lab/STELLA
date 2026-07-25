#!/bin/bash
# Launch STELLA CLI demo.
# Usage: bash run_scripts/serve/cli.sh <model_path> <prot_struc_file>

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/esm:${PROJECT_ROOT}/Prot2Text:$PYTHONPATH"

CUDA_VISIBLE_DEVICES=${CUDA_DEVICE:-0} python -m stella.serve.cli \
    --model-path "$1" --prot_struc "$2" --debug
