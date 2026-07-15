#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Concurrent scoring of generated TTS audio using a Qwen3-Omni judge served by vLLM
(or any OpenAI-compatible /v1/chat/completions endpoint that accepts audio input).

Drop-in alternative to gemini_eval.py:
- Load template from prompt file (with placeholder <此处插入待评测的语音风格描述>)
- For each record and instruction type (APS/DSD/RP), insert instruction text into template
  and send prompt + base64-encoded audio to the endpoint
- Parse JSON paragraph from returned text, extract "一致性" field (true/false)
- Stream write: write and flush after each item to prevent data loss
- Resumable: with --resume, already-scored items in the output file are kept and skipped

Serve the model first, e.g.:
  vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8000

Usage example:
python qwen_omni_eval.py \
  --input_jsonl   generated_results.jsonl \
  --output_jsonl  generated_results_score.jsonl \
  --prompt_file   eval_prompt.txt \
  --base_url      http://localhost:8000/v1 \
  --model_name    Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --instruction_type ALL \
  --num_workers   8
"""
import os
import json
import time
import argparse
import re
import base64
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

SCORE_FIELD = "qwen_score"
PLACEHOLDER = "<此处插入待评测的语音风格描述>"

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='qwen_omni_eval.log',
    filemode='a',
    encoding='utf-8'  # Windows default cp949 cannot encode Chinese judge output
)


def parse_args():
    p = argparse.ArgumentParser(description="Use Qwen3-Omni (vLLM / OpenAI-compatible API) to score TTS generated audio for style consistency")
    p.add_argument("--input_jsonl", required=True, help="Input JSONL file path")
    p.add_argument("--output_jsonl", required=True, help="Output JSONL file path")
    p.add_argument("--prompt_file", required=True, help="Prompt template file path with placeholder")
    p.add_argument("--base_url", required=True, help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1")
    p.add_argument("--api_key", default="EMPTY", help="API key (vLLM default: EMPTY)")
    p.add_argument("--model_name", default="Qwen/Qwen3-Omni-30B-A3B-Instruct", help="Served model name")
    p.add_argument("--instruction_type", default="ALL", choices=["APS", "DSD", "RP", "ALL"],
                   help="Only process specified instruction type, ALL means process all types")
    p.add_argument("--num_workers", type=int, default=4, help="Number of concurrent request threads")
    p.add_argument("--max_retries", type=int, default=5, help="Max retries per audio")
    p.add_argument("--request_timeout", type=int, default=300, help="HTTP timeout in seconds per request")
    p.add_argument("--max_tokens", type=int, default=1024, help="Max tokens for the judge response")
    p.add_argument("--resume", action="store_true",
                   help="Reuse scores already present in --output_jsonl and only judge missing/null ones")
    return p.parse_args()


def load_template(path: str) -> str:
    """Load prompt template"""
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def extract_json_from_text(text):
    """Extract JSON object from text, handling multiple possible formats"""
    logging.info(f"Original response content:\n{text}")

    # Method 1: If JSON is wrapped in markdown code blocks
    try:
        if "```json" in text and "```" in text:
            json_text = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
            if json_text:
                parsed = json.loads(json_text.group(1))
                logging.info(f"Successfully extracted using method 1: {parsed}")
                return parsed
    except Exception as e:
        logging.warning(f"Method 1 extraction failed: {e}")

    # Method 2: Find JSON objects in text
    try:
        json_pattern = re.compile(r'\{(?:[^{}]|"(?:\\.|[^"\\])*")*\}')
        matches = json_pattern.findall(text)
        for match in matches:
            try:
                parsed = json.loads(match)
                if '一致性' in parsed:
                    logging.info(f"Successfully extracted using method 2: {parsed}")
                    return parsed
            except:
                continue
    except Exception as e:
        logging.warning(f"Method 2 extraction failed: {e}")

    # Method 3: Try to load the entire text directly
    try:
        parsed = json.loads(text.strip())
        logging.info(f"Successfully extracted using method 3: {parsed}")
        return parsed
    except Exception as e:
        logging.warning(f"Method 3 extraction failed: {e}")

    logging.error("All JSON extraction methods failed")
    return None


def audio_content_part(audio_path: str) -> dict:
    """Encode a local audio file as an OpenAI-style input_audio content part"""
    ext = os.path.splitext(audio_path)[1].lstrip('.').lower() or 'wav'
    with open(audio_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('ascii')
    return {"type": "input_audio", "input_audio": {"data": b64, "format": ext}}


def score_with_prompt(args, prompt_text, audio_path):
    """Score audio via the OpenAI-compatible chat completions endpoint"""
    url = args.base_url.rstrip('/') + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {args.api_key}",
        "Content-Type": "application/json",
    }

    prompt_summary = prompt_text[:100] + "..." if len(prompt_text) > 100 else prompt_text
    logging.info(f"Preparing to process audio: {audio_path}, prompt text: {prompt_summary}")

    try:
        audio_part = audio_content_part(audio_path)
    except Exception as e:
        logging.error(f"[Audio: {audio_path}] Failed to read/encode audio: {e}")
        return None, None

    payload = {
        "model": args.model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    audio_part,
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": args.max_tokens,
    }

    context_info = f"[Audio: {audio_path}]"

    for retry in range(args.max_retries):
        try:
            logging.info(f"Processing audio: {audio_path}, attempt {retry+1}/{args.max_retries}")
            resp = requests.post(url, headers=headers, json=payload, timeout=args.request_timeout)
            resp.raise_for_status()
            data = resp.json()

            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage")

            if retry != 0:
                logging.info(f"Attempt {retry+1} response content:\n{text}")

            logging.info(f"{context_info}API returned original text: {text}")

            # Extract JSON
            result = extract_json_from_text(text)

            if result and '一致性' in result:
                logging.info(f"{context_info}Successfully extracted consistency: {result['一致性']}")
                return result['一致性'], usage
            else:
                logging.error(f"{context_info}Failed to extract consistency field from text: {text}")
                time.sleep(1)  # Brief delay before retry

        except Exception as e:
            logging.error(f"{context_info} Error occurred during processing: {str(e)}")
            time.sleep(2)

    logging.error(f"{context_info} Failed to obtain scoring result after {args.max_retries} attempts")
    return None, None


def process_single_item(item, template, args, previous=None):
    """Process a single data item; reuse scores from `previous` record when resuming"""
    result = item.copy()

    # Determine instruction types to process
    instruction_types = ["APS", "DSD", "RP"] if args.instruction_type == "ALL" else [args.instruction_type]

    for inst_type in instruction_types:
        if inst_type not in result:
            continue

        # Resume: keep a previously obtained non-null score
        if previous and inst_type in previous:
            prev_score = previous[inst_type].get(SCORE_FIELD)
            if prev_score is not None:
                result[inst_type][SCORE_FIELD] = prev_score
                logging.info(f"Resume: reusing existing score for {result.get('id')} {inst_type}: {prev_score}")
                continue

        instruction_data = result[inst_type]
        instruction = instruction_data.get('instruction')
        audio_path = instruction_data.get('gen_path')

        if not audio_path or not os.path.isfile(audio_path):
            logging.warning(f"Audio file does not exist: {audio_path}")
            result[inst_type][SCORE_FIELD] = None
            continue

        if not instruction:
            logging.warning(f"Instruction is empty: {inst_type}")
            result[inst_type][SCORE_FIELD] = None
            continue

        logging.info(f"Processing {inst_type} type, instruction: {instruction[:50]}...")
        prompt_text = template.replace(PLACEHOLDER, instruction)

        score, usage = score_with_prompt(args, prompt_text, audio_path)
        logging.info(f"Obtained scoring result: {score}")

        result[inst_type][SCORE_FIELD] = score

    return result


def item_fully_scored(record, instruction_type):
    """True if every requested instruction type present in the record has a non-null score"""
    instruction_types = ["APS", "DSD", "RP"] if instruction_type == "ALL" else [instruction_type]
    for inst_type in instruction_types:
        if inst_type in record and record[inst_type].get(SCORE_FIELD) is None:
            return False
    return True


def load_previous_results(path):
    """Load previous output file for --resume; returns dict id -> record"""
    previous = {}
    if not os.path.isfile(path):
        return previous
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if 'id' in record:
                    previous[record['id']] = record
            except Exception as e:
                logging.warning(f"Skipping unparsable line in previous output: {e}")
    return previous


def calculate_statistics(results):
    """Calculate statistics for APS, DSD, RP scores"""
    stats = {
        'APS': {'total': 0, 'true_count': 0, 'null_count': 0},
        'DSD': {'total': 0, 'true_count': 0, 'null_count': 0},
        'RP': {'total': 0, 'true_count': 0, 'null_count': 0}
    }

    for result in results:
        for inst_type in ['APS', 'DSD', 'RP']:
            if inst_type in result:
                stats[inst_type]['total'] += 1
                score = result[inst_type].get(SCORE_FIELD)
                if score is True:
                    stats[inst_type]['true_count'] += 1
                elif score is None:
                    stats[inst_type]['null_count'] += 1

    # Calculate percentages
    for inst_type in stats:
        total = stats[inst_type]['total']
        true_count = stats[inst_type]['true_count']
        null_count = stats[inst_type]['null_count']

        if total > 0:
            valid_count = total - null_count
            if valid_count > 0:
                percentage = (true_count / valid_count) * 100
            else:
                percentage = 0.0
        else:
            percentage = 0.0

        stats[inst_type]['percentage'] = percentage
        stats[inst_type]['valid_count'] = total - null_count

    return stats


def print_statistics(stats):
    """Print formatted statistics"""
    print("\n" + "=" * 60)
    print("EVALUATION STATISTICS")
    print("=" * 60)

    for inst_type in ['APS', 'DSD', 'RP']:
        data = stats[inst_type]
        print(f"{inst_type:>8}: {data['percentage']:6.2f}% ({data['true_count']:3d}/{data['valid_count']:3d} valid, {data['null_count']:3d} null)")

    # Calculate macro average (simple average of percentages)
    valid_types = [inst_type for inst_type in ['APS', 'DSD', 'RP'] if stats[inst_type]['valid_count'] > 0]
    if valid_types:
        macro_avg_percentage = sum(stats[inst_type]['percentage'] for inst_type in valid_types) / len(valid_types)
        print(f"{'AVG':>8}: {macro_avg_percentage:6.2f}% (macro average)")

    print("=" * 60)

    # Also log the statistics
    logging.info("Evaluation Statistics:")
    for inst_type in ['APS', 'DSD', 'RP']:
        data = stats[inst_type]
        logging.info(f"{inst_type}: {data['percentage']:.2f}% ({data['true_count']}/{data['valid_count']} valid, {data['null_count']} null)")

    if valid_types:
        logging.info(f"AVG: {macro_avg_percentage:.2f}% (macro average)")


def main():
    args = parse_args()
    logging.info(f"Starting scoring program with parameters: {vars(args)}")

    # Load prompt template
    template = load_template(args.prompt_file)
    logging.info(f"Loaded prompt template, length: {len(template)} characters")

    # Read input data
    with open(args.input_jsonl, 'r', encoding='utf-8') as fin:
        items = [json.loads(line) for line in fin if line.strip()]
    logging.info(f"Parsed {len(items)} items")

    # Resume: load previous output
    previous = load_previous_results(args.output_jsonl) if args.resume else {}
    if previous:
        logging.info(f"Resume mode: loaded {len(previous)} previous records from {args.output_jsonl}")
        print(f"Resume mode: loaded {len(previous)} previous records")

    results = []
    write_lock = threading.Lock()

    with open(args.output_jsonl, 'w', encoding='utf-8', buffering=1) as fout:

        def write_result(record):
            with write_lock:
                fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                fout.flush()
                results.append(record)

        # Split items into already-done (resume) and to-process
        todo = []
        for item in items:
            prev = previous.get(item.get('id'))
            if prev is not None and item_fully_scored(prev, args.instruction_type):
                write_result(prev)
            else:
                todo.append((item, prev))

        if previous:
            print(f"{len(items) - len(todo)} items already scored, {len(todo)} remaining")

        if todo:
            with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                futures = {
                    executor.submit(process_single_item, item, template, args, prev): item
                    for item, prev in todo
                }
                for future in tqdm(as_completed(futures), total=len(futures), desc="Scoring"):
                    item = futures[future]
                    try:
                        write_result(future.result())
                    except Exception as e:
                        logging.error(f"Failed to process item {item.get('id')}: {str(e)}")
                        write_result(item)

    logging.info(f"Processing completed, results saved to: {args.output_jsonl}")
    logging.info(f"Total processed {len(results)} samples")

    # Calculate and print statistics
    stats = calculate_statistics(results)
    print_statistics(stats)


if __name__ == '__main__':
    main()
