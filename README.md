# 💬 InstructTTSEval
[![arXiv](https://img.shields.io/badge/arXiv-2506.16381-b31b1b.svg)](https://arxiv.org/abs/2506.16381)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-blue)](https://huggingface.co/datasets/CaasiHUANG/InstructTTSEval)

InstructTTSEval is a comprehensive benchmark designed to evaluate Text-to-Speech (TTS) systems' ability to follow complex natural-language style instructions. The dataset provides a hierarchical evaluation framework with three progressively challenging tasks that test both low-level acoustic control and high-level style generalization capabilities.

- Data available at [Huggingface](https://huggingface.co/datasets/CaasiHUANG/InstructTTSEval)
- Paper: [InstructTTSEval: Benchmarking Complex Natural-Language Instruction Following in Text-to-Speech Systems](https://arxiv.org/pdf/2506.16381)
- Evaluation script: [`InstructTTSEval/eval`](https://github.com/KexinHUANG19/InstructTTSEval/tree/main/eval)

## Hugging Face dataset + evaluation package

The 30-sample English eval slice — with Qwen3-TTS-VoiceDesign generations and Qwen2.5-Omni judge scores — lives on the Hub at [kosw/instructtts-qwen-eval](https://huggingface.co/datasets/kosw/instructtts-qwen-eval), so nothing depends on this local folder.

**Evaluate any TTS model** (wav files named `{id}_{APS|DSD|RP}.wav`; instructions + judge prompt auto-fetched from the Hub):

```bash
pip install git+https://github.com/Kosw/InstructTTSEval.git@qwen-omni-eval
instructtts-eval --wav_dir my_gen_wavs --resume
```

```python
import instructtts_eval
out = instructtts_eval.judge(wav_dir="my_gen_wavs", resume=True)
print(out["stats"]["macro_avg"])
```

**Faster judging with vLLM** (continuous batching; Linux GPU server):

```bash
vllm serve Qwen/Qwen2.5-Omni-3B --port 8000   # serve the judge once
instructtts-eval --wav_dir my_gen_wavs --base_url http://localhost:8000/v1 --num_workers 8
```

Without `--base_url` the judge runs locally via transformers (works on Windows, one clip at a time).

No-install alternative: `hf download kosw/instructtts-qwen-eval judge.py --repo-type dataset --local-dir .` then `python judge.py --wav_dir my_gen_wavs` (same code, published from `instructtts_eval/judge.py`).

Other entry points:

- **Load the dataset**: `load_dataset("kosw/instructtts-qwen-eval", split="test")`
- **Rebuild the local layout** (`testdata/` + `gen_wav/`): `python eval/fetch_from_hub.py --repo_id kosw/instructtts-qwen-eval`
- **Re-upload after changes** (data or scripts): `python hub/build_and_upload.py` (`--files_only` to skip the parquet push)

## Citation
Please cite our paper if you find this work useful:
```bibtex
@misc{huang2025instructttsevalbenchmarkingcomplexnaturallanguage,
      title={InstructTTSEval: Benchmarking Complex Natural-Language Instruction Following in Text-to-Speech Systems}, 
      author={Kexin Huang and Qian Tu and Liwei Fan and Chenchen Yang and Dong Zhang and Shimin Li and Zhaoye Fei and Qinyuan Cheng and Xipeng Qiu},
      year={2025},
      eprint={2506.16381},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2506.16381}, 
}
```
