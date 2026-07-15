#!/bin/bash

# ====== User Configurable Variables ======
# Path to input JSONL file
INPUT_JSONL="example_en.jsonl"
# Path to output JSONL file
OUTPUT_JSONL="example_en_score.jsonl"
# Path to prompt template
PROMPT_FILE="eval_prompt.txt"
# OpenAI-compatible base URL of the vLLM server
BASE_URL="http://localhost:8000/v1"
# API key (vLLM default is EMPTY unless started with --api-key)
API_KEY="EMPTY"
# Served model name
MODEL_NAME="Qwen/Qwen3-Omni-30B-A3B-Instruct"
# Instruction type: ALL, APS, DSD, RP
INSTRUCTION_TYPE="ALL"
# Number of concurrent request threads
NUM_WORKERS=8

# ====== Run Evaluation ======
python qwen_omni_eval.py \
    --input_jsonl "$INPUT_JSONL" \
    --output_jsonl "$OUTPUT_JSONL" \
    --prompt_file "$PROMPT_FILE" \
    --base_url "$BASE_URL" \
    --api_key "$API_KEY" \
    --model_name "$MODEL_NAME" \
    --instruction_type "$INSTRUCTION_TYPE" \
    --num_workers "$NUM_WORKERS" \
    --resume

echo "Evaluation completed! Results saved in $OUTPUT_JSONL"
