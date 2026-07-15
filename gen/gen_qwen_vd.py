#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate TTS audio for InstructTTSEval samples with Qwen3-TTS-12Hz-1.7B-VoiceDesign.

- Streams the dataset (no full download), drops reference_audio (VD needs only text+instruct)
- Generates one clip per instruction type (APS/DSD/RP) into --out_dir
- Resumable: existing wav files are skipped
- Writes an eval-ready JSONL (same schema as eval/example_en.jsonl)

Usage:
  python gen/gen_qwen_vd.py --split en --num_samples 30 \
      --out_dir gen_wav --out_jsonl testdata/en_gen_30.jsonl
"""
import os
import json
import time
import argparse

import torch
import soundfile as sf
from datasets import load_dataset, Audio
from qwen_tts import Qwen3TTSModel

INST_TYPES = ["APS", "DSD", "RP"]


def parse_args():
    p = argparse.ArgumentParser(description="Generate InstructTTSEval audio with Qwen3-TTS VoiceDesign")
    p.add_argument("--split", default="en", choices=["en", "zh"])
    p.add_argument("--num_samples", type=int, default=30)
    p.add_argument("--model_name", default="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    p.add_argument("--out_dir", default="gen_wav")
    p.add_argument("--out_jsonl", default="testdata/en_gen_30.jsonl")
    return p.parse_args()


def main():
    args = parse_args()
    language = "English" if args.split == "en" else "Chinese"

    # Stream first N samples; disable reference_audio decoding (VD needs only text+instruct,
    # and decoding would require torchcodec/ffmpeg)
    ds = load_dataset("CaasiHUANG/InstructTTSEval", split=args.split, streaming=True)
    ds = ds.cast_column("reference_audio", Audio(decode=False))
    samples = []
    for ex in ds:
        samples.append(ex)
        if len(samples) >= args.num_samples:
            break
    print(f"Loaded {len(samples)} samples from split '{args.split}'", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    out_parent = os.path.dirname(args.out_jsonl)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)

    model = Qwen3TTSModel.from_pretrained(
        args.model_name,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    print("Model loaded", flush=True)

    records = []
    t0 = time.time()
    done = 0
    total = len(samples) * len(INST_TYPES)

    for ex in samples:
        rec = {"id": ex["id"], "text": ex["text"]}
        for inst_type in INST_TYPES:
            wav_path = f"{args.out_dir}/{ex['id']}_{inst_type}.wav"
            rec[inst_type] = {"instruction": ex[inst_type], "gen_path": wav_path}
            done += 1

            if os.path.isfile(wav_path):
                print(f"[{done}/{total}] skip (exists): {wav_path}", flush=True)
                continue

            out = model.generate_voice_design(
                text=ex["text"],
                language=language,
                instruct=ex[inst_type],
            )
            wavs, sr = out if isinstance(out, tuple) else (out, 24000)
            wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
            if hasattr(wav, "detach"):
                wav = wav.detach().float().cpu().numpy()
            wav = wav.squeeze()

            tmp_path = wav_path + ".tmp.wav"
            sf.write(tmp_path, wav, sr)
            os.replace(tmp_path, wav_path)
            elapsed = time.time() - t0
            print(f"[{done}/{total}] generated {wav_path} ({len(wav)/sr:.1f}s audio, {elapsed:.0f}s elapsed)", flush=True)
        records.append(rec)

    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Done: {len(records)} records -> {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
