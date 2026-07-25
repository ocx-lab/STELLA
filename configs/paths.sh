#!/bin/bash
# ============================================================
# STELLA Configuration
# Edit the paths below before running any training/eval scripts.
# ============================================================

# Root directory for LLM checkpoints (e.g., Llama, Mistral, Phi-3, etc.)
LLM_CKPT_DIR="/path/to/LLM_checkpoints"

# Root directory for protein structure embeddings data
DATA_DIR="/path/to/OPI-Struc" # This should point to the directory containing the OPI-Struc dataset, which includes protein embeddings and annotations. The dataset can be downloaded from https://huggingface.co/datasets/BAAI/OPI-Struc.

# Directory to save training outputs
OUTPUT_DIR="/path/to/results"

# Protein encoder checkpoint paths
PROT2TEXT_PATH="/path/to/prot2text_large"
SAPROT_PATH="/path/to/SaProt_650M_AF2/SaProt_650M_AF2.pt"
ESM3_PATH="/path/to/esm3-sm-open-v1"

# ============================================================
# LLM paths (relative to LLM_CKPT_DIR)
# ============================================================
declare -A LLM_PATHS=(
    ["Llama-3.1-8B-Instruct"]="$LLM_CKPT_DIR/Llama3.1/Llama-3.1-8B-Instruct"
    ["Mistral-7B-Instruct-v0.2"]="$LLM_CKT_DIR/Mistral/Mistral-7B-Instruct-v0.2"
    ["Phi-3-mini-128k-instruct"]="$LLM_CKPT_DIR/Phi3/Phi-3-mini-128k-instruct"
    ["BioMedGPT-LM-7B"]="$LLM_CKT_DIR/BioMedGPT/BioMedGPT-LM-7B"
    ["BioMistral-7B-DARE"]="$LLM_CKT_DIR/BioMistral/BioMistral-7B-DARE"
)

declare -A LLM_TO_PROMPT=(
    ["Llama-3.1-8B-Instruct"]="stella_llama_3"
    ["Mistral-7B-Instruct-v0.2"]="stella_mistral"
    ["Phi-3-mini-128k-instruct"]="stella_phi_3"
    ["BioMedGPT-LM-7B"]="stella_llama_2"
    ["BioMistral-7B-DARE"]="stella_mistral"
)

# ============================================================
# Protein encoder paths
# ============================================================
declare -A PROT_ENCODER_PATHS=(
    ["ESM3"]="$ESM3_PATH"
    ["Prot2Text"]="$PROT2TEXT_PATH"
    ["SaProt"]="$SAPROT_PATH"
)

# ============================================================
# Training data paths (relative to DATA_DIR)
# ============================================================
declare -A DATA_PATHS=(
    ["func_ftqa_esm3_embs"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/ann.json"
    ["func_mcqa_esm3_embs"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/ann_multichoice_24k.json"
    ["func_ftqa_mcqa_esm3_embs"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/ann.json $DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/ann_multichoice_24k.json"
    ["enzyme_esm3_embs"]="$DATA_DIR/Enzyme/esm3/train/ann.json"
    ["func_ftqa_enzyme_esm3_embs"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/ann.json $DATA_DIR/Enzyme/esm3/train/ann.json"
    ["esm3_embs_Hybrid"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/ann.json $DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/function_aug_49k.json $DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/ann_multichoice_24k.json $DATA_DIR/Enzyme/esm3/train/ann.json"
    ["esm3_embs_Hybrid_wo_aug"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/ann.json $DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/train/ann_multichoice_24k.json $DATA_DIR/Enzyme/esm3/train/ann.json"
    ["func_prot2text_embs"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/Prot2Text/train/ann.json"
    ["func_saprot_embs"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/SaProt_repr/train/ann.json"
)

# Encoder -> allowed data mapping
declare -A ENCODER_TO_DATA=(
    ["ESM3"]="func_ftqa_esm3_embs func_mcqa_esm3_embs func_ftqa_mcqa_esm3_embs enzyme_esm3_embs func_ftqa_enzyme_esm3_embs esm3_embs_Hybrid esm3_embs_Hybrid_wo_aug"
    ["Prot2Text"]="func_prot2text_embs"
    ["SaProt"]="func_saprot_embs"
)

# ============================================================
# Test data paths (for eval.sh)
# ============================================================
declare -A TEST_DATA_PATHS=(
    ["func_test_ftqa"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/test/ann.json"
    ["func_test_ftqa_trunc90"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/test_struct_trunc90/ann.json"
    ["func_test_ftqa_v2401"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/test_SwissProt_v2401/ann.json"
    ["func_test_mcqa1x"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/test/ann_multichoice_1x.json"
    ["func_test_mcqa4x"]="$DATA_DIR/SwissProt-release_2022_04-Prot2Text-split-alldata/esm3/test/ann_multichoice_4x.json"
    ["enzyme_test"]="$DATA_DIR/Enzyme/esm3/test/ann.json"
    ["enzyme_ec_number_test"]="$DATA_DIR/Enzyme/esm3/test/ann_ec_number.json"
)

declare -A TEST_DATA_TO_USER_PROMPT=(
    ["func_test_ftqa"]="What are the main functions of this protein?"
    ["func_test_ftqa_trunc90"]="What are the main functions of this protein?"
    ["func_test_ftqa_v2401"]="What are the main functions of this protein?"
    ["func_test_mcqa1x"]="Using the user question in json"
    ["func_test_mcqa4x"]="Using the user question in json"
    ["enzyme_test"]="What is the enzyme name linked to this protein?"
    ["enzyme_ec_number_test"]="What is the Enzyme Commission number (EC number) linked to this protein?"
)
