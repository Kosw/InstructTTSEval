#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reconstruct the local eval layout (testdata/*.jsonl + gen_wav/*.wav) from the
Hugging Face dataset, so gen/eval scripts run anywhere without the original
Documents folder.

Usage:
  python eval/fetch_from_hub.py --repo_id <username>/instructtts-qwen-eval \
      --out_jsonl testdata/en_gen_30_score.jsonl --wav_dir gen_wav
"""
import os
import json
import argparse

from datasets import load_dataset, Audio

INST_TYPES = ["APS", "DSD", "RP"]


def parse_args():
    p = argparse.ArgumentParser(description="Rebuild testdata/gen_wav from the HF Hub dataset")
    p.add_argument("--repo_id", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out_jsonl", default="testdata/en_gen_30_score.jsonl")
    p.add_argument("--wav_dir", default="gen_wav")
    return p.parse_args()


def main():
    args = parse_args()
    ds = load_dataset(args.repo_id, split=args.split)
    # Keep raw wav bytes: no decoding, so no torchcodec/ffmpeg needed
    ds = ds.cast_column("audio", Audio(decode=False))
    print(f"Loaded {len(ds)} rows from {args.repo_id}:{args.split}")

    os.makedirs(args.wav_dir, exist_ok=True)
    out_parent = os.path.dirname(args.out_jsonl)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)

    records = {}
    order = []
    for row in ds:
        rid = row["id"]
        if rid not in records:
            records[rid] = {"id": rid, "text": row["text"]}
            order.append(rid)
        t = row["instruction_type"]
        wav_path = os.path.join(args.wav_dir, f"{rid}_{t}.wav")
        if not os.path.isfile(wav_path):
            with open(wav_path, "wb") as wf:
                wf.write(row["audio"]["bytes"])
        records[rid][t] = {
            "instruction": row["instruction"],
            "gen_path": wav_path.replace(os.sep, "/"),
            "qwen_score": row["qwen_score"],
        }

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for rid in order:
            f.write(json.dumps(records[rid], ensure_ascii=False) + "\n")

    print(f"Wrote {len(order)} records -> {args.out_jsonl}, wavs -> {args.wav_dir}/")


if __name__ == "__main__":
    main()
