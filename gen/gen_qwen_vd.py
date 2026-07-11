#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate InstructTTSEval audio with Qwen3-TTS-12Hz-1.7B-VoiceDesign, then
emit a JSONL in the exact schema run_batch.py expects.

For each dataset row we synthesize one clip per instruction type
(APS / DSD / RP) using `generate_voice_design(text, language, instruct)`,
where `instruct` is that type's natural-language style description.

Output:
  <out_dir>/<split>_<id>_<TYPE>.wav              (generated audio)
  <jsonl>  with rows: {id, text, APS:{instruction,gen_path}, DSD:{...}, RP:{...}}

Resumable: an existing non-empty wav is not regenerated.

Usage:
  python gen/gen_qwen_vd.py --split en --limit 10 \
      --out_dir gen_wav --jsonl testdata/en_gen_pilot.jsonl
"""
import os
import json
import argparse

import torch
import soundfile as sf
from datasets import load_dataset
from qwen_tts import Qwen3TTSModel

TYPES = ["APS", "DSD", "RP"]
LANG = {"en": "English", "zh": "Chinese"}
MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["en", "zh"], required=True)
    p.add_argument("--limit", type=int, default=None, help="Only first N dataset rows")
    p.add_argument("--out_dir", default="gen_wav")
    p.add_argument("--jsonl", required=True, help="Output JSONL for run_batch.py")
    p.add_argument("--model_id", default=MODEL_ID)
    p.add_argument("--attn", default="sdpa", help="attn_implementation (sdpa/eager/flash_attention_2)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.jsonl) or ".", exist_ok=True)
    language = LANG[args.split]

    # Voice Design synthesizes from text + description alone; the dataset's
    # reference_audio is not an input here, so drop that column to avoid
    # decoding audio we never use.
    ds = load_dataset("CaasiHUANG/InstructTTSEval", split=args.split, streaming=True)
    ds = ds.remove_columns(["reference_audio"])

    print(f"Loading {args.model_id} ...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        args.model_id,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=args.attn,
    )
    print("Model loaded.", flush=True)

    n = 0
    with open(args.jsonl, "w", encoding="utf-8", buffering=1) as fout:
        for row in ds:
            if args.limit is not None and n >= args.limit:
                break
            rid = row["id"]
            text = row["text"]
            rec = {"id": rid, "text": text}
            for t in TYPES:
                instr = row[t]
                wav_path = os.path.join(args.out_dir, f"{args.split}_{rid}_{t}.wav")
                if not (os.path.isfile(wav_path) and os.path.getsize(wav_path) > 0):
                    wavs, sr = model.generate_voice_design(
                        text=text, language=language, instruct=instr
                    )
                    sf.write(wav_path, wavs[0], sr)
                    print(f"  gen {wav_path}", flush=True)
                rec[t] = {"instruction": instr, "gen_path": wav_path}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            print(f"[{n}] done id={rid}", flush=True)

    print(f"Generated audio for {n} rows -> {args.jsonl}", flush=True)


if __name__ == "__main__":
    main()
