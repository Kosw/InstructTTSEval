# TTS Evaluation with Gemini API

This folder evaluates TTS-generated audio using Google's Gemini API for style consistency assessment.

> **Cheaper alternative:** you can also use a self-hosted [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) as the judge instead of the Gemini API — see [Evaluation with Qwen3-Omni (vLLM)](#evaluation-with-qwen3-omni-vllm) below.

## Environment Setup

### 1. Install Python Dependencies

```bash
# Install required packages
pip install google-genai requests tqdm

# Or install from requirements.txt
pip install -r requirements.txt
```

### 2. Set Up API Key

```bash
# Set your Gemini API key as environment variable
export GENAI_API_KEY="your_api_key_here"
```

## Data Format Requirements

Please prepare separate JSONL files for English (EN) and Chinese (ZH) splits. Each line in your JSONL file must follow this exact structure:

```json
{
  "id": "sample_id",
  "text": "The text content to be synthesized",
  "APS": {
    "instruction": "Detailed voice style instruction for APS type",
    "gen_path": "path/to/generated_audio_aps.wav"
  },
  "DSD": {
    "instruction": "Detailed voice style instruction for DSD type", 
    "gen_path": "path/to/generated_audio_dsd.wav"
  },
  "RP": {
    "instruction": "Detailed voice style instruction for RP type",
    "gen_path": "path/to/generated_audio_rp.wav"
  }
}
```

### Required Fields:  

- **`id`**: Unique identifier for each sample (string)
- **`text`**: The text content that was synthesized (string)
- **`APS`**: Object containing APS (Attribute-based Prompt Style) instruction and audio
  - `instruction`: Detailed voice style description
  - `gen_path`: Path to the generated audio file (relative to script location)
- **`DSD`**: Object containing DSD (Direct Style Description) instruction and audio
- **`RP`**: Object containing RP (Role-based Prompt) instruction and audio

### Audio File Requirements:

- Audio files must exist at the paths specified in `gen_path`
- Supported formats: WAV, MP3, etc. (as supported by Gemini API)
- Use relative paths from the script execution directory


## Running the Evaluation

### 1. Using the Shell Script (Recommended)

Edit `run_gemini_eval.sh` :

```bash
# ====== User Configurable Variables ======
INPUT_JSONL="example_en.jsonl"           # Input JSONL file
OUTPUT_JSONL="example_en_score.jsonl"    # Output JSONL file
PROMPT_FILE="eval_prompt.txt"         # Prompt template
API_KEY="$GENAI_API_KEY"              # Gemini API key (use env variable or set directly)
MODEL_NAME="models/gemini-2.5-pro-preview-05-06"  # Gemini model name
INSTRUCTION_TYPE="ALL"                # ALL, APS, DSD, RP
NUM_WORKERS=10                         # Number of worker processes
```

Run:

```bash
chmod +x run_gemini_eval.sh
./run_gemini_eval.sh
```
Note that `eval_prompt.txt` is used both for EN and ZH subsets.

## Output Format

The evaluation script will:

1. **Process each audio file** using the corresponding instruction
2. **Call Gemini API** to assess style consistency
3. **Update `gemini_score`** fields with `true` (consistent with the given instruction) or `false` (inconsistent)
4. **Generate statistics** showing success rates for each instruction type
5. **Save results** to the output JSONL file

### Example Output Statistics:

```
============================================================
EVALUATION STATISTICS
============================================================
     APS:  88.80% ( 888/ 1000 valid,   0 null)
     DSD:  77.70% ( 777/ 1000 valid,   0 null)
      RP:  66.60% ( 666/ 1000 valid,   0 null)
     AVG:  77.70% (macro average)
============================================================
```

## Evaluation with Qwen3-Omni (vLLM)

`qwen_omni_eval.py` is a drop-in alternative to `gemini_eval.py` that uses a **self-hosted [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)** judge instead of the paid Gemini API. It talks to any OpenAI-compatible `/v1/chat/completions` endpoint that accepts audio input (e.g. vLLM), so the evaluation itself can run on a machine different from the GPU server.

### 1. Serve the model on your GPU server

```bash
# On the GPU server (needs ~70+ GB VRAM in BF16; use -tp N for multi-GPU)
pip install vllm
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8000
```

Check the [model card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) for the recommended vLLM version and multimodal flags. Only text output (the "thinker") is needed for judging.

### 2. Run the evaluation (same data format as above)

Edit `run_qwen_omni_eval.sh`:

```bash
INPUT_JSONL="example_en.jsonl"            # Input JSONL file
OUTPUT_JSONL="example_en_score.jsonl"     # Output JSONL file
PROMPT_FILE="eval_prompt.txt"             # Prompt template (same one as Gemini)
BASE_URL="http://<gpu-server>:8000/v1"    # vLLM OpenAI-compatible endpoint
API_KEY="EMPTY"                           # vLLM default
MODEL_NAME="Qwen/Qwen3-Omni-30B-A3B-Instruct"
INSTRUCTION_TYPE="ALL"                    # ALL, APS, DSD, RP
NUM_WORKERS=8                             # Concurrent request threads
```

Run:

```bash
chmod +x run_qwen_omni_eval.sh
./run_qwen_omni_eval.sh
```

### Differences from the Gemini script

- Scores are written to the **`qwen_score`** field (instead of `gemini_score`).
- Audio is sent inline as base64 (`input_audio` content part) — no file upload/delete round-trips.
- **Resumable:** with `--resume` (enabled in the shell script), re-running the same command keeps all non-null scores already present in the output file and only judges the missing/null ones. Results are flushed to disk after every item, so an interrupted run loses nothing.
- Logs go to `qwen_omni_eval.log`.