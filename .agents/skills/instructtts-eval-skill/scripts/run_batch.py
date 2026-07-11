#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InstructTTSEval-style consistency scoring via the Antigravity CLI (agy),
using the user's subscription session instead of a pay-per-token API key.

Ported from the original InstructTTSEval `gemini_eval.py`, but:
  - calls `agy -p ...` per item instead of the google-genai SDK
  - is deliberately SEQUENTIAL, not multiprocess/parallel, because the
    Antigravity CLI subscription quota is shared across the whole account
    and is easy to exhaust under concurrent load
  - is resumable: re-running with the same --output_jsonl skips
    (id, instruction_type) pairs already scored
  - detects quota-exceeded responses and stops cleanly (exit code 2)
    rather than burning through retries

Verified against agy 1.1.1 on Windows (2026-07):
  - real flags are `-p/--print`, `--model`, `--print-timeout`; there is NO
    `--output-format`, `--headless`, or `--approve` flag (older drafts of
    this script assumed those — they do not exist).
  - `agy -p` prints its answer to stdout fine under a normal (non-TTY)
    subprocess pipe, so no `script`/pty wrapper is needed (and `script`
    does not exist on Windows anyway).
  - agy prints the model's reply as PLAIN TEXT (often a ```json fenced
    block), not a JSON envelope.
  - audio is attached by putting `@<path>` inline in the prompt text; the
    file must actually exist or the model may hallucinate from the name.
  - the consistency verdict field emitted by eval_prompt.txt is `一致性`
    (Chinese), NOT `일치성`/`consistency`.

Usage:
  python run_batch.py \
    --input_jsonl   data.jsonl \
    --output_jsonl  data_score.jsonl \
    --prompt_file   references/eval_prompt.txt \
    --instruction_type ALL \
    --model "Gemini 3.5 Flash (Low)" \
    --limit 10 \
    --sleep 2
"""
import os
import re
import sys
import json
import time
import shutil
import logging
import argparse
import subprocess

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='run_batch.log',
    filemode='a'
)

CONSISTENCY_KEYS = ["一致性", "consistency", "일치성"]

QUOTA_ERROR_PATTERNS = [
    "quota reached",
    "individual quota",
    "rate limit",
    "resource exhausted",
    "quota exceeded",
    "you have reached your",
    "usage limit",
]

PLACEHOLDER = "<此处插入待评测的语音风格描述>"


def parse_args():
    p = argparse.ArgumentParser(description="Score TTS audio consistency via agy (Antigravity CLI)")
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_jsonl", required=True)
    p.add_argument("--prompt_file", required=True)
    p.add_argument("--instruction_type", default="ALL", choices=["APS", "DSD", "RP", "ALL"])
    p.add_argument("--limit", type=int, default=None, help="Only process the first N items (for pilot runs)")
    p.add_argument("--sleep", type=float, default=2.0, help="Seconds to sleep between calls")
    p.add_argument("--model", default="Gemini 3.5 Flash (Low)",
                   help="agy model name (see `agy models`). Use a Gemini Pro tier for the final scoring run.")
    p.add_argument("--agy_bin", default="agy", help="Path to the agy binary, if not on PATH")
    p.add_argument("--print_timeout", type=int, default=300, help="Per-call agy --print-timeout, in seconds")
    p.add_argument("--audio_root", default=".",
                   help="Directory that gen_path values are relative to (default: current dir)")
    p.add_argument("--max_retries", type=int, default=3)
    return p.parse_args()


def load_template(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_jsonl(path):
    items = []
    if not os.path.isfile(path):
        return items
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def already_scored_keys(output_path):
    """Return set of (id, instruction_type) pairs already present in output_jsonl."""
    done = set()
    for row in load_jsonl(output_path):
        rid = row.get("id")
        for inst_type in ("APS", "DSD", "RP"):
            if inst_type in row and row[inst_type].get("gemini_score") is not None:
                done.add((rid, inst_type))
    return done


def extract_json_from_text(text):
    """Same multi-strategy JSON extraction as the original gemini_eval.py."""
    try:
        if "```json" in text:
            m = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
            if m:
                return json.loads(m.group(1))
    except Exception:
        pass
    try:
        pattern = re.compile(r"\{(?:[^{}]|\"(?:\\.|[^\"\\])*\")*\}")
        for match in pattern.findall(text):
            try:
                parsed = json.loads(match)
                if any(k in parsed for k in CONSISTENCY_KEYS):
                    return parsed
            except Exception:
                continue
    except Exception:
        pass
    try:
        return json.loads(text.strip())
    except Exception:
        return None


def coerce_verdict(value):
    """Map the model's consistency value to a Python bool, or None if unclear."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "符合", "是", "1"):
            return True
        if v in ("false", "no", "不符合", "否", "0"):
            return False
    return None


def looks_like_quota_error(text):
    lowered = text.lower()
    return any(pat in lowered for pat in QUOTA_ERROR_PATTERNS)


def run_agy(agy_bin, prompt, model, print_timeout):
    """
    Run a single `agy -p <prompt> --model <model>` call and return
    (stdout_text, returncode). Uses explicit utf-8 decoding because agy
    emits Chinese rubric text and the Windows console default (cp949) would
    otherwise corrupt it.
    """
    cmd = [agy_bin, "-p", prompt, "--model", model, "--print-timeout", f"{print_timeout}s"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=print_timeout + 60,
        )
    except subprocess.TimeoutExpired:
        return "", -1
    out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return out, proc.returncode


def score_one(agy_bin, prompt_text, audio_path, model, print_timeout, max_retries):
    """Score a single audio+instruction pair.
    Returns (True/False/None verdict, raw_text_or_None, quota_hit: bool)."""
    if not os.path.isfile(audio_path):
        # Never send a missing path to agy: with the file absent it will
        # happily hallucinate a plausible-sounding verdict from the prompt.
        logging.warning(f"Audio file not found, scoring as null: {audio_path}")
        return None, None, False

    ref = "@" + audio_path.replace("\\", "/")
    full_prompt = f"{prompt_text}\n\n{ref}"

    raw_output = None
    for attempt in range(max_retries):
        raw_output, returncode = run_agy(agy_bin, full_prompt, model, print_timeout)

        if looks_like_quota_error(raw_output):
            logging.error(f"Quota error for {audio_path}: {raw_output[:300]}")
            return None, raw_output, True

        if not raw_output.strip():
            logging.warning(f"Empty output on attempt {attempt+1} for {audio_path}, retrying...")
            time.sleep(2)
            continue

        result = extract_json_from_text(raw_output)
        if result:
            for k in CONSISTENCY_KEYS:
                if k in result:
                    verdict = coerce_verdict(result[k])
                    if verdict is not None:
                        return verdict, raw_output, False

        logging.warning(f"No consistency verdict on attempt {attempt+1} for {audio_path}: {raw_output[:300]}")
        time.sleep(2)

    return None, raw_output, False


def calculate_statistics(results):
    stats = {t: {"total": 0, "true_count": 0, "null_count": 0} for t in ["APS", "DSD", "RP"]}
    for result in results:
        for inst_type in ["APS", "DSD", "RP"]:
            if inst_type in result:
                stats[inst_type]["total"] += 1
                score = result[inst_type].get("gemini_score")
                if score is True:
                    stats[inst_type]["true_count"] += 1
                elif score is None:
                    stats[inst_type]["null_count"] += 1
    for inst_type in stats:
        total = stats[inst_type]["total"]
        null_count = stats[inst_type]["null_count"]
        valid_count = total - null_count
        stats[inst_type]["valid_count"] = valid_count
        stats[inst_type]["percentage"] = (
            (stats[inst_type]["true_count"] / valid_count * 100) if valid_count > 0 else 0.0
        )
    return stats


def print_statistics(stats):
    print("\n" + "=" * 60)
    print("EVALUATION STATISTICS")
    print("=" * 60)
    valid_types = []
    for inst_type in ["APS", "DSD", "RP"]:
        d = stats[inst_type]
        print(f"{inst_type:>8}: {d['percentage']:6.2f}% ({d['true_count']:3d}/{d['valid_count']:3d} valid, {d['null_count']:3d} null)")
        if d["valid_count"] > 0:
            valid_types.append(inst_type)
    if valid_types:
        macro_avg = sum(stats[t]["percentage"] for t in valid_types) / len(valid_types)
        print(f"{'AVG':>8}: {macro_avg:6.2f}% (macro average)")
    print("=" * 60)


def main():
    args = parse_args()
    agy_bin = shutil.which(args.agy_bin) or args.agy_bin
    template = load_template(args.prompt_file)
    items = load_jsonl(args.input_jsonl)
    if args.limit:
        items = items[: args.limit]

    done = already_scored_keys(args.output_jsonl)
    if done:
        print(f"Resuming: {len(done)} (id, type) pairs already scored in {args.output_jsonl}")

    instruction_types = ["APS", "DSD", "RP"] if args.instruction_type == "ALL" else [args.instruction_type]

    quota_hit = False
    processed = 0

    with open(args.output_jsonl, "a", encoding="utf-8", buffering=1) as fout:
        for item in items:
            if quota_hit:
                break
            rid = item.get("id")
            row_result = {"id": rid}
            any_new = False

            for inst_type in instruction_types:
                if inst_type not in item:
                    continue
                if (rid, inst_type) in done:
                    continue

                block = item[inst_type]
                instr = block.get("instruction")
                gen_path = block.get("gen_path")
                if not instr or not gen_path:
                    continue
                audio_path = gen_path if os.path.isabs(gen_path) else os.path.join(args.audio_root, gen_path)

                prompt_text = template.replace(PLACEHOLDER, instr)
                print(f"Scoring id={rid} type={inst_type} audio={audio_path} ...", flush=True)
                verdict, raw, quota_error = score_one(
                    agy_bin, prompt_text, audio_path, args.model, args.print_timeout, args.max_retries
                )

                if quota_error:
                    print("\n!!! Quota-exceeded response detected. Stopping the batch cleanly.")
                    print("!!! Re-run this exact command later (or after upgrading tier) to resume.")
                    quota_hit = True
                    break

                print(f"    -> {verdict}", flush=True)
                row_result[inst_type] = {
                    "instruction": instr,
                    "gen_path": gen_path,
                    "gemini_score": verdict,
                }
                any_new = True
                processed += 1
                time.sleep(args.sleep)

            if any_new:
                fout.write(json.dumps(row_result, ensure_ascii=False) + "\n")

    print(f"\nProcessed {processed} new (id, type) pairs this run.")
    all_results = load_jsonl(args.output_jsonl)
    stats = calculate_statistics(all_results)
    print_statistics(stats)

    if quota_hit:
        sys.exit(2)


if __name__ == "__main__":
    main()
