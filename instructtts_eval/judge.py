#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Self-contained judge for the InstructTTSEval Qwen evaluation set.

Works both as a library and as a standalone script — this exact file is
published in the dataset repo as `judge.py`:

  # as a package (pip install git+https://github.com/Kosw/InstructTTSEval.git@qwen-omni-eval)
  import instructtts_eval
  out = instructtts_eval.judge(wav_dir="my_gen_wavs", resume=True)
  print(out["stats"])

  # as a standalone script
  hf download kosw/instructtts-qwen-eval judge.py --repo-type dataset --local-dir .
  python judge.py --wav_dir my_gen_wavs

Everything it needs comes from the Hugging Face Hub:
- text + style instructions from the dataset (kosw/instructtts-qwen-eval)
- the judge prompt template (eval_prompt.txt in the same dataset repo)

The only local input is a folder of wavs named {id}_{APS|DSD|RP}.wav. For each
clip, the Qwen2.5-Omni judge decides whether the audio matches the style
instruction (JSON field 一致性 -> `qwen_score` true/false). Results are
stream-written to output_jsonl (resumable) and per-type statistics returned.

Requires a CUDA GPU (~8 GB VRAM for the default Qwen/Qwen2.5-Omni-3B judge).
"""
import os
import json
import re
import time
import base64
import argparse
import logging
import threading
from math import gcd
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm
from datasets import load_dataset, Audio
from huggingface_hub import hf_hub_download

DEFAULT_REPO = "kosw/instructtts-qwen-eval"
INST_TYPES = ["APS", "DSD", "RP"]
SCORE_FIELD = "qwen_score"
PLACEHOLDER = "<此处插入待评测的语音风格描述>"
JUDGE_SR = 16000

logger = logging.getLogger("instructtts_eval")


def load_template(repo_id=DEFAULT_REPO, prompt_file=None):
    if prompt_file is None:
        prompt_file = hf_hub_download(repo_id, "eval_prompt.txt", repo_type="dataset")
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read()


def build_records(repo_id=DEFAULT_REPO, split="test", wav_dir="gen_wav"):
    """Group flat hub rows (one per id x instruction_type) into nested per-sample records."""
    ds = load_dataset(repo_id, split=split)
    ds = ds.cast_column("audio", Audio(decode=False))  # instructions only; skip audio decoding
    records, order = {}, []
    for row in ds:
        rid = row["id"]
        if rid not in records:
            records[rid] = {"id": rid, "text": row["text"]}
            order.append(rid)
        t = row["instruction_type"]
        records[rid][t] = {
            "instruction": row["instruction"],
            "gen_path": os.path.join(wav_dir, f"{rid}_{t}.wav").replace(os.sep, "/"),
        }
    return [records[rid] for rid in order]


def load_judge_model(model_name="Qwen/Qwen2.5-Omni-3B", device_map="cuda:0"):
    """Load the Qwen Omni judge (thinker only, text output). Returns (model, processor)."""
    import torch
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map=device_map,
        attn_implementation="sdpa",
    )
    model.eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(model_name)
    return model, processor


def extract_json_from_text(text):
    """Extract the judge's JSON verdict, tolerating fenced/embedded formats."""
    try:
        if "```json" in text and "```" in text:
            m = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
            if m:
                return json.loads(m.group(1))
    except Exception as e:
        logger.warning(f"Method 1 extraction failed: {e}")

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
        logger.warning(f"Method 2 extraction failed: {e}")

    try:
        return json.loads(text.strip())
    except Exception as e:
        logger.warning(f"Method 3 extraction failed: {e}")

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


def judge_audio(model, processor, prompt_text, audio_path, max_new_tokens=512, max_retries=2):
    """Run the judge on one audio clip; returns True/False/None"""
    import torch
    try:
        audio = load_audio_16k(audio_path)
    except Exception as e:
        logger.error(f"[Audio: {audio_path}] Failed to load audio: {e}")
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
        logger.info(f"[Audio: {audio_path}] attempt {attempt+1} response: {resp}")

        result = extract_json_from_text(resp)
        if result and '一致性' in result:
            return result['一致性']
        logger.warning(f"[Audio: {audio_path}] no 一致性 in attempt {attempt+1}")

    logger.error(f"[Audio: {audio_path}] failed after {max_retries} attempts")
    return None


def _audio_content_part(audio_path):
    """Encode a local audio file as an OpenAI-style input_audio content part"""
    ext = os.path.splitext(audio_path)[1].lstrip('.').lower() or 'wav'
    with open(audio_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('ascii')
    return {"type": "input_audio", "input_audio": {"data": b64, "format": ext}}


def judge_audio_api(base_url, api_key, model_name, prompt_text, audio_path,
                    max_new_tokens=512, max_retries=2, request_timeout=300):
    """Judge one clip via an OpenAI-compatible endpoint (e.g. vLLM serve).

    vLLM's continuous batching makes many concurrent calls of this function
    much faster than local sequential inference.
    """
    url = base_url.rstrip('/') + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        audio_part = _audio_content_part(audio_path)
    except Exception as e:
        logger.error(f"[Audio: {audio_path}] Failed to read/encode audio: {e}")
        return None

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a speech analysis expert."},
            {"role": "user", "content": [
                {"type": "text", "text": prompt_text},
                audio_part,
            ]},
        ],
        "temperature": 0,
        "max_tokens": max_new_tokens,
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=request_timeout)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            logger.info(f"[Audio: {audio_path}] attempt {attempt+1} response: {text}")
            result = extract_json_from_text(text)
            if result and '一致性' in result:
                return result['一致性']
            logger.warning(f"[Audio: {audio_path}] no 一致性 in attempt {attempt+1}")
            time.sleep(1)
        except Exception as e:
            logger.error(f"[Audio: {audio_path}] API error on attempt {attempt+1}: {e}")
            time.sleep(2)

    logger.error(f"[Audio: {audio_path}] failed after {max_retries} attempts")
    return None


def item_fully_scored(record, instruction_type="ALL"):
    types = INST_TYPES if instruction_type == "ALL" else [instruction_type]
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
                logger.warning(f"Skipping unparsable line in previous output: {e}")
    return previous


def calculate_statistics(results):
    stats = {t: {'total': 0, 'true_count': 0, 'null_count': 0} for t in INST_TYPES}
    for result in results:
        for t in INST_TYPES:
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
    valid_types = [t for t in INST_TYPES if stats[t]['valid_count'] > 0]
    stats['macro_avg'] = (
        sum(stats[t]['percentage'] for t in valid_types) / len(valid_types) if valid_types else 0.0
    )
    return stats


def print_statistics(stats):
    print("\n" + "=" * 60)
    print("EVALUATION STATISTICS")
    print("=" * 60)
    for t in INST_TYPES:
        d = stats[t]
        print(f"{t:>8}: {d['percentage']:6.2f}% ({d['true_count']:3d}/{d['valid_count']:3d} valid, {d['null_count']:3d} null)")
    print(f"{'AVG':>8}: {stats['macro_avg']:6.2f}% (macro average)")
    print("=" * 60)


def _score_item(item, prev, template, instruction_types, score_fn):
    """Score one record (all requested instruction types) with score_fn(prompt_text, audio_path)."""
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
            logger.warning(f"Audio file does not exist: {audio_path}")
            result[inst_type][SCORE_FIELD] = None
            continue
        prompt_text = template.replace(PLACEHOLDER, instruction)
        result[inst_type][SCORE_FIELD] = score_fn(prompt_text, audio_path)
    return result


def evaluate(wav_dir, repo_id=DEFAULT_REPO, split="test", output_jsonl=None,
             prompt_file=None, model_name="Qwen/Qwen2.5-Omni-3B",
             instruction_type="ALL", max_new_tokens=512, max_retries=2,
             resume=False, model=None, processor=None,
             base_url=None, api_key="EMPTY", num_workers=8, request_timeout=300):
    """Judge a folder of {id}_{APS|DSD|RP}.wav files against the hub eval set.

    Backends:
    - local (default): in-process transformers inference, one clip at a time.
      Pass a preloaded (model, processor) pair to reuse the judge across calls.
    - API: pass `base_url` (e.g. "http://localhost:8000/v1") to send concurrent
      requests to a vLLM / OpenAI-compatible server instead — vLLM's continuous
      batching cuts wall-clock time roughly by the `num_workers` factor.
      Serve first (Linux): vllm serve Qwen/Qwen2.5-Omni-3B --port 8000

    Returns {"results": [...], "stats": {...}, "output_jsonl": path}.
    """
    if output_jsonl is None:
        output_jsonl = str(wav_dir).rstrip("/\\") + "_score.jsonl"

    template = load_template(repo_id, prompt_file)

    items = build_records(repo_id, split, wav_dir)
    print(f"Loaded {len(items)} samples from {repo_id}:{split}")
    print(f"Judging wavs in {wav_dir} -> {output_jsonl}")

    previous = load_previous_results(output_jsonl) if resume else {}
    if previous:
        print(f"Resume mode: loaded {len(previous)} previous records")

    instruction_types = INST_TYPES if instruction_type == "ALL" else [instruction_type]

    # Split into already-done (resume) and to-score
    done, todo = [], []
    for item in items:
        prev = previous.get(item.get('id'))
        if prev is not None and item_fully_scored(prev, instruction_type):
            done.append(prev)
        else:
            todo.append((item, prev))

    if base_url is not None:
        print(f"Backend: OpenAI-compatible API at {base_url} ({num_workers} concurrent workers)")
        def score_fn(prompt_text, audio_path):
            return judge_audio_api(base_url, api_key, model_name, prompt_text, audio_path,
                                   max_new_tokens, max_retries, request_timeout)
    else:
        if todo and model is None:
            print(f"Backend: local transformers — loading judge model {model_name} ...")
            model, processor = load_judge_model(model_name)
            print("Judge model loaded")
        def score_fn(prompt_text, audio_path):
            return judge_audio(model, processor, prompt_text, audio_path,
                               max_new_tokens, max_retries)

    results = list(done)
    write_lock = threading.Lock()
    with open(output_jsonl, 'w', encoding='utf-8', buffering=1) as fout:
        for record in done:
            fout.write(json.dumps(record, ensure_ascii=False) + '\n')

        def write_result(record):
            with write_lock:
                fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                fout.flush()
                results.append(record)

        if todo and base_url is not None:
            # Concurrent items keep the vLLM server's continuous batching saturated
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(_score_item, item, prev, template, instruction_types, score_fn): item
                    for item, prev in todo
                }
                for future in tqdm(as_completed(futures), total=len(futures), desc="Judging"):
                    item = futures[future]
                    try:
                        write_result(future.result())
                    except Exception as e:
                        logger.error(f"Failed to process item {item.get('id')}: {e}")
                        write_result(item)
        else:
            for item, prev in tqdm(todo, desc="Judging"):
                write_result(_score_item(item, prev, template, instruction_types, score_fn))

    print(f"Results saved to: {output_jsonl}")
    return {"results": results, "stats": calculate_statistics(results), "output_jsonl": output_jsonl}


def main():
    p = argparse.ArgumentParser(description="Judge TTS wavs against the HF Hub eval set with Qwen Omni")
    p.add_argument("--wav_dir", required=True, help="Folder with {id}_{APS|DSD|RP}.wav files to judge")
    p.add_argument("--repo_id", default=DEFAULT_REPO)
    p.add_argument("--split", default="test")
    p.add_argument("--output_jsonl", default=None,
                   help="Default: <wav_dir>_score.jsonl next to the wav folder")
    p.add_argument("--prompt_file", default=None,
                   help="Local judge prompt template; default: download eval_prompt.txt from --repo_id")
    p.add_argument("--model_name", default="Qwen/Qwen2.5-Omni-3B")
    p.add_argument("--instruction_type", default="ALL", choices=["APS", "DSD", "RP", "ALL"])
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--max_retries", type=int, default=2,
                   help="Attempts per audio; retries use sampling to escape bad greedy outputs")
    p.add_argument("--resume", action="store_true",
                   help="Reuse non-null scores already present in --output_jsonl")
    p.add_argument("--base_url", default=None,
                   help="OpenAI-compatible endpoint (e.g. http://localhost:8000/v1) to judge via a "
                        "vLLM server with continuous batching instead of local inference")
    p.add_argument("--api_key", default="EMPTY", help="API key for --base_url (vLLM default: EMPTY)")
    p.add_argument("--num_workers", type=int, default=8,
                   help="Concurrent requests when using --base_url")
    p.add_argument("--request_timeout", type=int, default=300,
                   help="HTTP timeout in seconds per request when using --base_url")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename='instructtts_eval.log',
        filemode='a',
        encoding='utf-8'  # judge output contains Chinese; default cp949/latin locales can't encode it
    )
    logger.info(f"Starting hub-based judging with parameters: {vars(args)}")

    out = evaluate(
        wav_dir=args.wav_dir, repo_id=args.repo_id, split=args.split,
        output_jsonl=args.output_jsonl, prompt_file=args.prompt_file,
        model_name=args.model_name, instruction_type=args.instruction_type,
        max_new_tokens=args.max_new_tokens, max_retries=args.max_retries,
        resume=args.resume, base_url=args.base_url, api_key=args.api_key,
        num_workers=args.num_workers, request_timeout=args.request_timeout,
    )
    print_statistics(out["stats"])


if __name__ == '__main__':
    main()
