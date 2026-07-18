#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the InstructTTSEval-Qwen evaluation set as a Hugging Face dataset and push it to the Hub.

Flattens testdata/en_gen_30_score.jsonl (one record per sample, nested APS/DSD/RP)
into one row per (sample, instruction_type) with the generated audio embedded:

    id | instruction_type | text | instruction | audio | qwen_score

The repo id is `<your HF username>/instructtts-qwen-eval` — the username is
auto-detected from your `hf auth login` session. Also uploads the dataset card
(README.md) and a ready-to-use lighteval custom-task file (lighteval_task.py),
both with the final repo id substituted in.

Usage (after `hf auth login`):
  python hub/build_and_upload.py            # build + push
  python hub/build_and_upload.py --dry_run  # build only, print summary, no upload
"""
import os
import sys
import json
import argparse

from datasets import Dataset, Features, Value, Audio
from huggingface_hub import HfApi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO_NAME = "instructtts-qwen-eval"
REPO_SENTINEL = "{{REPO_ID}}"
INST_TYPES = ["APS", "DSD", "RP"]


def parse_args():
    p = argparse.ArgumentParser(description="Build and upload the eval set to the HF Hub")
    p.add_argument("--input_jsonl", default=os.path.join(ROOT, "testdata", "en_gen_30_score.jsonl"))
    p.add_argument("--repo_name", default=REPO_NAME)
    p.add_argument("--private", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="Build locally, skip upload")
    p.add_argument("--files_only", action="store_true",
                   help="Only re-upload README/judge.py/eval_prompt.txt/etc., skip the parquet push")
    return p.parse_args()


def load_rows(input_jsonl):
    rows = []
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for t in INST_TYPES:
                if t not in rec:
                    continue
                wav_path = os.path.join(ROOT, rec[t]["gen_path"])
                if not os.path.isfile(wav_path):
                    print(f"WARNING: missing audio, skipping row: {wav_path}")
                    continue
                with open(wav_path, "rb") as wf:
                    wav_bytes = wf.read()
                rows.append({
                    "id": rec["id"],
                    "instruction_type": t,
                    "text": rec["text"],
                    "instruction": rec[t]["instruction"],
                    "audio": wav_bytes,
                    "qwen_score": rec[t].get("qwen_score"),
                })
    return rows


def score_stats(rows):
    stats = {}
    for t in INST_TYPES:
        sub = [r["qwen_score"] for r in rows if r["instruction_type"] == t]
        valid = [s for s in sub if s is not None]
        stats[t] = {
            "total": len(sub),
            "valid": len(valid),
            "true": sum(1 for s in valid if s),
            "pct": (sum(1 for s in valid if s) / len(valid) * 100) if valid else 0.0,
        }
    pcts = [d["pct"] for d in stats.values() if d["valid"]]
    stats["AVG"] = sum(pcts) / len(pcts) if pcts else 0.0
    return stats


def render(template_path, repo_id, stats):
    with open(template_path, "r", encoding="utf-8") as f:
        content = f.read()
    content = content.replace(REPO_SENTINEL, repo_id)
    for t in INST_TYPES:
        d = stats[t]
        content = content.replace(
            "{{" + t + "_ROW}}",
            f"| {t} | {d['true']}/{d['valid']} | {d['pct']:.1f}% |",
        )
    content = content.replace("{{AVG_PCT}}", f"{stats['AVG']:.1f}")
    return content


def main():
    args = parse_args()

    rows = load_rows(args.input_jsonl)
    if not rows:
        sys.exit("No rows built — check --input_jsonl and gen_wav paths.")
    stats = score_stats(rows)
    print(f"Built {len(rows)} rows from {args.input_jsonl}")
    for t in INST_TYPES:
        d = stats[t]
        print(f"  {t}: {d['true']}/{d['valid']} true ({d['pct']:.1f}%)")

    # Build with raw wav bytes, then cast the column to Audio: this path is pure
    # pyarrow and avoids datasets>=4's torchcodec requirement for audio encoding.
    features = Features({
        "id": Value("string"),
        "instruction_type": Value("string"),
        "text": Value("string"),
        "instruction": Value("string"),
        "audio": Value("binary"),
        "qwen_score": Value("bool"),
    })
    ds = Dataset.from_list(rows, features=features)
    ds = ds.cast_column("audio", Audio(sampling_rate=24000))
    print(ds)

    if args.dry_run:
        print("Dry run: skipping upload.")
        return

    api = HfApi()
    username = api.whoami()["name"]
    repo_id = f"{username}/{args.repo_name}"

    if not args.files_only:
        print(f"Pushing to {repo_id} (private={args.private}) ...")
        ds.push_to_hub(repo_id, split="test", private=args.private)

    def upload_text(content, path_in_repo, message):
        api.upload_file(
            path_or_fileobj=content.encode("utf-8"),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=message,
        )
        print(f"Uploaded {path_in_repo}")

    upload_text(render(os.path.join(HERE, "dataset_card.md"), repo_id, stats),
                "README.md", "Update dataset card")

    # Self-contained judge script + its prompt template, so the dataset repo
    # alone is enough to evaluate any wav folder (no source repo needed).
    # Single source: the same module that ships in the pip package.
    with open(os.path.join(ROOT, "instructtts_eval", "judge.py"), "r", encoding="utf-8") as f:
        judge_code = f.read().replace("kosw/instructtts-qwen-eval", repo_id)
    upload_text(judge_code, "judge.py", "Update self-contained judge script")
    with open(os.path.join(ROOT, "eval", "eval_prompt.txt"), "r", encoding="utf-8") as f:
        upload_text(f.read(), "eval_prompt.txt", "Update judge prompt template")

    print(f"Done: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
