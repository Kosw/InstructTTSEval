# -*- coding: utf-8 -*-
"""
InstructTTSEval Qwen evaluation as a package.

  import instructtts_eval
  out = instructtts_eval.judge(wav_dir="my_gen_wavs", resume=True)
  print(out["stats"]["macro_avg"])

Or from the command line:

  instructtts-eval --wav_dir my_gen_wavs --resume
"""
from .judge import (
    evaluate as judge,
    evaluate,
    load_judge_model,
    build_records,
    judge_audio,
    judge_audio_api,
    calculate_statistics,
    print_statistics,
    DEFAULT_REPO,
    INST_TYPES,
)

__version__ = "0.2.0"
__all__ = [
    "judge", "evaluate", "load_judge_model", "build_records", "judge_audio",
    "judge_audio_api", "calculate_statistics", "print_statistics",
    "DEFAULT_REPO", "INST_TYPES", "__version__",
]
