#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
InstructTTSEval-style consistency scoring via Antigravity CLI (agy),
using the user's subscription session instead of a pay-per-token API key.

Ported from the original InstructTTSEval `gemini_eval.py`, but:
  - calls `agy -p ...` per item instead of the google-genai SDK
  - is deliberately SEQUENTIAL, not multiprocess/parallel, because
    Antigravity CLI subscription quota has been reported to run out
    very quickly under concurrent load
  - is resumable: re-running with the same --output_jsonl skips
    (id, instruction_type) pairs already scored
  - detects quota-exceeded responses and stops cleanly rather than
    burning through retries
  - works around the known "agy -p" non-TTY stdout-drop bug by running
    the call through a pseudo-terminal via the `script` command

Usage:
  python run_batch.py \
    --input_jsonl   data.jsonl \
    --output_jsonl  data_score.jsonl \
    --prompt_file   references/eval_prompt.txt \
    --instruction_type ALL \
    --limit 10 \
    --sleep 3

NOTE: `agy`'s exact CLI flags (--output-format, --headless, --approve,
non-TTY behavior) have been changing release to release since launch
(May 2026). Run `agy --help` and adjust AGY_BASE_ARGS below if flags
have moved.
"""
import os
import re
import sys
import json
import time
import shlex
import logging
import argparse
import subprocess
import tempfile

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='run_batch.log',
    filemode='a'
)

# Flags to pass to every agy invocation. Adjust if `agy --help` shows
# these have changed. --headless + --approve avoid the CLI hanging on
# an interactive approval prompt in a non-interactive script.
AGY_BASE_ARGS = ["--output-format", "json", "--headless", "--approve", "none"]

QUOTA_ERROR_PATTERNS = [
    "quota reached",
    "individual quota",
    "rate limit",
    "resource exhausted",
    "quota exceeded",
]


def parse_args():
    p = argparse.ArgumentParser(description="Score TTS audio consistency via agy (Antigravity CLI)")
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_jsonl", required=True)
    p.add_argument("--prompt_file", required=True)
    p.add_argument("--instruction_type", default="ALL", choices=["APS", "DSD", "RP", "ALL"])
    p.add_argument("--limit", type=int, default=None, help="Only process the first N items (for pilot runs)")
    p.add_argument("--sleep", type=float, default=3.0, help="Seconds to sleep between calls")
    p.add_argument("--agy_bin", default="agy", help="Path to the agy binary, if not on PATH")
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
        if "```json" in text and "```" in text:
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
                if "일치성" in parsed or "consistency" in parsed:
                    return parsed
            except Exception:
                continue
    except Exception:
        pass
    try:
        return json.loads(text.strip())
    except Exception:
        return None


def strip_script_wrapper(text):
    """
    `script -qec "<cmd>" <logfile>` prepends a "Script started on ..."
    line and appends a "Script done on ..." line around the real command
    output. Strip those so we're left with exactly what agy printed.
    """
    lines = text.splitlines()
    if lines and lines[0].startswith("Script started on"):
        lines = lines[1:]
    while lines and (lines[-1].strip() == "" or lines[-1].startswith("Script done on")):
        lines = lines[:-1]
    return "\n".join(lines)


def run_agy_via_pty(agy_bin, prompt, timeout=120):
    """
    Run `agy -p <prompt> ...` through a pseudo-terminal using the `script`
    command, working around the documented bug where agy silently drops
    stdout when invoked under a non-TTY (pipe/subprocess) context.
    Returns (stdout_text, returncode) with the `script` wrapper's own
    header/footer lines already stripped out.
    """
    with tempfile.NamedTemporaryFile(mode="r", suffix=".out", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        cmd = [agy_bin, "-p", prompt] + AGY_BASE_ARGS
        # `script -qec "<cmd>" <logfile>` allocates a pty so agy behaves
        # as if it were run interactively, then we read the logfile back.
        quoted_cmd = " ".join(shlex.quote(c) for c in cmd)
        wrapper = ["script", "-qec", quoted_cmd, tmp_path]
        proc = subprocess.run(wrapper, capture_output=True, text=True, timeout=timeout)
        with open(tmp_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        output = strip_script_wrapper(raw)
        return output, proc.returncode
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def looks_like_quota_error(text):
    lowered = text.lower()
    return any(pat in lowered for pat in QUOTA_ERROR_PATTERNS)


def score_one(agy_bin, prompt_text, audio_path, max_retries):
    """Score a single audio+instruction pair. Returns (True/False/None, raw_text_or_None, quota_hit: bool)."""
    if not os.path.isfile(audio_path):
        logging.warning(f"Audio file not found: {audio_path}")
        return None, None, False

    # Reference the audio file inline the same way you'd hand any local
    # file to the agent in the CLI.
    full_prompt = f"{prompt_text}\n\n@{audio_path}"

    for attempt in range(max_retries):
        raw_output, returncode = run_agy_via_pty(agy_bin, full_prompt)

        if looks_like_quota_error(raw_output):
            logging.error(f"Quota error detected for {audio_path}: {raw_output[:300]}")
            return None, raw_output, True

        if not raw_output.strip():
            logging.warning(f"Empty output on attempt {attempt+1} for {audio_path}, retrying...")
            time.sleep(2)
            continue

        # --output-format json wraps the model's reply in {"response": "...", "stats": {...}}
        wrapper_json = None
        try:
            wrapper_json = json.loads(raw_output)
        except Exception:
            # Some agy versions still emit ANSI-decorated TUI text even
            # under --output-format json when run via a pty; try to
            # find the JSON object embedded in the raw stream.
            wrapper_json = extract_json_from_text(raw_output)

        model_text = None
        if isinstance(wrapper_json, dict) and "response" in wrapper_json:
            model_text = wrapper_json["response"]
        elif isinstance(wrapper_json, dict):
            model_text = json.dumps(wrapper_json, ensure_ascii=False)
        else:
            model_text = raw_output

        result = extract_json_from_text(model_text)
        if result:
            verdict = result.get("일치성", result.get("consistency"))
            if verdict is not None:
                return bool(verdict), raw_output, False

        logging.warning(f"Could not extract consistency verdict on attempt {attempt+1} for {audio_path}")
        time.sleep(2)

    return None, raw_output if 'raw_output' in dir() else None, False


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

    # Append mode so a resumed run doesn't clobber prior progress.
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
                    continue  # already scored in a previous run

                instr = item[inst_type].get("instruction")
                audio_path = item[inst_type].get("gen_path")
                if not instr or not audio_path:
                    continue

                prompt_text = template.replace("<此处插入待评测的语音风格描述>", instr)
                print(f"Scoring id={rid} type={inst_type} audio={audio_path} ...")
                verdict, raw, quota_error = score_one(args.agy_bin, prompt_text, audio_path, args.max_retries)

                if quota_error:
                    print("\n!!! Quota-exceeded response detected. Stopping the batch cleanly.")
                    print("!!! Re-run this exact command later (or after upgrading tier) to resume.")
                    quota_hit = True
                    break

                row_result[inst_type] = {
                    "instruction": instr,
                    "gen_path": audio_path,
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
        sys.exit(2)  # distinct exit code so a wrapper script can detect "stopped due to quota"


if __name__ == "__main__":
    main()
