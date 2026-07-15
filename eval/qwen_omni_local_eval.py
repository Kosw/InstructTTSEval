#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local (in-process) judging of generated TTS audio with a Qwen Omni model via transformers —
no API / no vLLM server needed. Fits a single consumer GPU with the default
Qwen/Qwen2.5-Omni-3B judge (thinker only, text output).

Same data format as gemini_eval.py / qwen_omni_eval.py:
- Load template from prompt file (with placeholder <此处插入待评测的语音风格描述>)
- For each record and instruction type (APS/DSD/RP), insert instruction into template,
  feed prompt + audio to the model, extract "一致性" (true/false) into `qwen_score`
- Stream write + --resume like qwen_omni_eval.py

Usage:
  python eval/qwen_omni_local_eval.py \
    --input_jsonl  testdata/en_gen_30.jsonl \
    --output_jsonl testdata/en_gen_30_score.jsonl \
    --prompt_file  eval/eval_prompt.txt \
    --model_name   Qwen/Qwen2.5-Omni-3B \
    --resume
"""
import os
import json
import re
import argparse
import logging
from math import gcd

import torch
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor

SCORE_FIELD = "qwen_score"
PLACEHOLDER = "<此处插入待评测的语音风格描述>"
JUDGE_SR = 16000

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='qwen_omni_local_eval.log',
    filemode='a',
    encoding='utf-8'  # Windows default cp949 cannot encode Chinese judge output
)


def parse_args():
    p = argparse.ArgumentParser(description="Judge TTS style consistency locally with a Qwen Omni model")
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_jsonl", required=True)
    p.add_argument("--prompt_file", required=True)
    p.add_argument("--model_name", default="Qwen/Qwen2.5-Omni-3B")
    p.add_argument("--instruction_type", default="ALL", choices=["APS", "DSD", "RP", "ALL"])
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--max_retries", type=int, default=2,
                   help="Attempts per audio; retries use sampling to escape bad greedy outputs")
    p.add_argument("--resume", action="store_true",
                   help="Reuse non-null scores already present in --output_jsonl")
    return p.parse_args()


def load_template(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def extract_json_from_text(text):
    """Extract JSON object from text, handling multiple possible formats"""
    try:
        if "```json" in text and "```" in text:
            m = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
            if m:
                return json.loads(m.group(1))
    except Exception as e:
        logging.warning(f"Method 1 extraction failed: {e}")

    try:
        json_pattern = re.compile(r'\{(?:[^{}]|"(?:\\.|[^"\\])*")*\}')
        for match in json_pattern.findall(text):
            try:
                parsed = json.loads(match)
                if '一致性' in parsed:
                    return parsed
            except Exception:
                continue
    except Exception as e:
        logging.warning(f"Method 2 extraction failed: {e}")

    try:
        return json.loads(text.strip())
    except Exception as e:
        logging.warning(f"Method 3 extraction failed: {e}")

    return None


def load_audio_16k(path):
    """Load audio file as mono float32 at 16 kHz"""
    wav, sr = sf.read(path, dtype='float32')
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != JUDGE_SR:
        g = gcd(sr, JUDGE_SR)
        wav = resample_poly(wav, JUDGE_SR // g, sr // g).astype(np.float32)
    return wav


def judge_audio(model, processor, prompt_text, audio_path, max_new_tokens, max_retries):
    """Run the judge on one audio clip; returns True/False/None"""
    try:
        audio = load_audio_16k(audio_path)
    except Exception as e:
        logging.error(f"[Audio: {audio_path}] Failed to load audio: {e}")
        return None

    messages = [
        {"role": "system", "content": [{"type": "text", "text": "You are a speech analysis expert."}]},
        {"role": "user", "content": [
            {"type": "audio", "audio": audio_path},
            {"type": "text", "text": prompt_text},
        ]},
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, audio=[audio], return_tensors="pt", padding=True)
    inputs = inputs.to(model.device)
    if "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].to(model.dtype)

    for attempt in range(max_retries):
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=(attempt > 0),   # greedy first, sample on retry
                temperature=0.7 if attempt > 0 else None,
            )
        resp = processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0].strip()
        logging.info(f"[Audio: {audio_path}] attempt {attempt+1} response: {resp}")

        result = extract_json_from_text(resp)
        if result and '一致性' in result:
            return result['一致性']
        logging.warning(f"[Audio: {audio_path}] no 一致性 in attempt {attempt+1}")

    logging.error(f"[Audio: {audio_path}] failed after {max_retries} attempts")
    return None


def item_fully_scored(record, instruction_type):
    types = ["APS", "DSD", "RP"] if instruction_type == "ALL" else [instruction_type]
    return all(record[t].get(SCORE_FIELD) is not None for t in types if t in record)


def load_previous_results(path):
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
    stats = {t: {'total': 0, 'true_count': 0, 'null_count': 0} for t in ['APS', 'DSD', 'RP']}
    for result in results:
        for t in ['APS', 'DSD', 'RP']:
            if t in result:
                stats[t]['total'] += 1
                score = result[t].get(SCORE_FIELD)
                if score is True:
                    stats[t]['true_count'] += 1
                elif score is None:
                    stats[t]['null_count'] += 1
    for t, d in stats.items():
        d['valid_count'] = d['total'] - d['null_count']
        d['percentage'] = (d['true_count'] / d['valid_count'] * 100) if d['valid_count'] else 0.0
    return stats


def print_statistics(stats):
    print("\n" + "=" * 60)
    print("EVALUATION STATISTICS")
    print("=" * 60)
    for t in ['APS', 'DSD', 'RP']:
        d = stats[t]
        print(f"{t:>8}: {d['percentage']:6.2f}% ({d['true_count']:3d}/{d['valid_count']:3d} valid, {d['null_count']:3d} null)")
    valid_types = [t for t in ['APS', 'DSD', 'RP'] if stats[t]['valid_count'] > 0]
    if valid_types:
        macro = sum(stats[t]['percentage'] for t in valid_types) / len(valid_types)
        print(f"{'AVG':>8}: {macro:6.2f}% (macro average)")
    print("=" * 60)


def main():
    args = parse_args()
    logging.info(f"Starting local judging with parameters: {vars(args)}")

    template = load_template(args.prompt_file)

    with open(args.input_jsonl, 'r', encoding='utf-8') as fin:
        items = [json.loads(line) for line in fin if line.strip()]
    print(f"Loaded {len(items)} items")

    previous = load_previous_results(args.output_jsonl) if args.resume else {}
    if previous:
        print(f"Resume mode: loaded {len(previous)} previous records")

    instruction_types = ["APS", "DSD", "RP"] if args.instruction_type == "ALL" else [args.instruction_type]

    # Only load the model if there is anything left to judge
    needs_model = any(
        not (previous.get(item.get('id')) and item_fully_scored(previous[item['id']], args.instruction_type))
        for item in items
    )
    model = processor = None
    if needs_model:
        print(f"Loading judge model {args.model_name} ...")
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            args.model_name,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        model.eval()
        processor = Qwen2_5OmniProcessor.from_pretrained(args.model_name)
        print("Judge model loaded")

    results = []
    with open(args.output_jsonl, 'w', encoding='utf-8', buffering=1) as fout:
        for item in tqdm(items, desc="Judging"):
            prev = previous.get(item.get('id'))
            if prev is not None and item_fully_scored(prev, args.instruction_type):
                result = prev
            else:
                result = item.copy()
                for inst_type in instruction_types:
                    if inst_type not in result:
                        continue
                    if prev and inst_type in prev and prev[inst_type].get(SCORE_FIELD) is not None:
                        result[inst_type][SCORE_FIELD] = prev[inst_type][SCORE_FIELD]
                        continue
                    instruction = result[inst_type].get('instruction')
                    audio_path = result[inst_type].get('gen_path')
                    if not audio_path or not os.path.isfile(audio_path):
                        logging.warning(f"Audio file does not exist: {audio_path}")
                        result[inst_type][SCORE_FIELD] = None
                        continue
                    if not instruction:
                        logging.warning(f"Instruction is empty: {inst_type}")
                        result[inst_type][SCORE_FIELD] = None
                        continue
                    prompt_text = template.replace(PLACEHOLDER, instruction)
                    score = judge_audio(model, processor, prompt_text, audio_path,
                                        args.max_new_tokens, args.max_retries)
                    result[inst_type][SCORE_FIELD] = score
            fout.write(json.dumps(result, ensure_ascii=False) + '\n')
            fout.flush()
            results.append(result)

    print(f"Results saved to: {args.output_jsonl}")
    stats = calculate_statistics(results)
    print_statistics(stats)


if __name__ == '__main__':
    main()
