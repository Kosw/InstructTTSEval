---
name: instructtts-eval
description: Score TTS-generated audio files for style/instruction consistency using the InstructTTSEval rubric (APS/DSD/RP style-consistency judging). Use this whenever the user asks to "score TTS audio," "evaluate voice consistency," "run InstructTTSEval," "check if generated speech matches a style description," or wants a true/false consistency verdict for one or many audio+instruction pairs. Also use for small pilot test runs to check whether audio attachments and subscription quota behave as expected before a full batch run.
---

# InstructTTSEval-style Consistency Scoring (subscription-based, no API key)

This skill scores TTS-generated audio against a natural-language style
instruction (gender / pitch / speed / emotion / etc.) and returns a
`true`/`false` consistency verdict, following the same rubric and JSON
schema as the original InstructTTSEval `gemini_eval.py` script — but
using the Antigravity CLI's own authenticated session (Google AI
Pro/Ultra subscription) instead of a pay-per-token API key.

**Important constraint learned from prior testing**: Antigravity CLI's
subscription quota is shared across the whole account and can be
exhausted after a relatively small number of prompts. Because of this,
**always run the pilot before a full batch**, and always use the
resumable driver script rather than looping manually — never hand-loop
`agy -p` calls yourself for more than a handful of items.

**Verified against agy 1.1.1 (Windows, 2026-07)**:
- The real flags are `-p/--print`, `--model "<name>"` (see `agy models`),
  and `--print-timeout <Ns>`. There is **no** `--output-format`,
  `--headless`, or `--approve` flag — do not pass them.
- `agy -p` prints to stdout fine under a normal subprocess pipe; no
  `script`/pty wrapper is needed (and `script` doesn't exist on Windows).
- agy returns the model's reply as **plain text** (usually a ```json
  fenced block), not a JSON envelope.
- The consistency verdict field emitted by `eval_prompt.txt` is `一致性`
  (Chinese) — not `일치성` or `consistency`.
- Audio is attached with an inline `@<path>` in the prompt. The file
  **must actually exist**: given a missing path, the model hallucinates a
  plausible verdict from the filename instead of erroring, so the driver
  checks `os.path.isfile` first and scores a missing file as `null`.

## Files in this skill

- `references/eval_prompt.txt` — the exact scoring rubric/template used
  by the original InstructTTSEval benchmark (12 acoustic dimensions +
  true/false consistency verdict). Do not paraphrase or shorten this;
  insert the instruction text into the `<此处插入待评测的语音风格描述>`
  placeholder verbatim.
- `scripts/run_batch.py` — the driver. Handles: incremental/resumable
  writes (never lose progress), pacing between calls, detection of
  quota-exceeded responses (stops cleanly instead of burning through
  errors), retries for empty/malformed responses, and final
  APS/DSD/RP/macro-average statistics identical to the original script.
- `examples/example_en_sample.jsonl` — one real example record (same
  format as the official dataset: `id`, `text`, and per-task
  `instruction` + `gen_path` for APS/DSD/RP).

## Workflow

1. **Confirm inputs with the user** if not already given: path to the
   input `.jsonl` (same schema as `examples/example_en_sample.jsonl`),
   which instruction_type to run (`APS`, `DSD`, `RP`, or `ALL`), and
   whether this is a pilot or full run.

2. **Always run a pilot first** unless the user explicitly says they've
   already validated quota/audio support:
   ```bash
   python scripts/run_batch.py \
     --input_jsonl <path/to/data.jsonl> \
     --output_jsonl <path/to/data_score_pilot.jsonl> \
     --prompt_file references/eval_prompt.txt \
     --instruction_type ALL \
     --model "Gemini 3.5 Flash (Low)" \
     --audio_root <dir/that/gen_path/is/relative/to> \
     --limit 10 \
     --sleep 2
   ```
   Use a fast Gemini Flash tier for pilots to conserve quota; switch to a
   Gemini Pro tier (e.g. `--model "Gemini 3.1 Pro (High)"`) for the final
   scoring run, matching the original benchmark's `gemini-2.5-pro` judge.
   Report back to the user: how many of the 10 pilot items succeeded,
   how many hit quota errors, and how many had empty/dropped responses.
   **Do not proceed to a full run if more than ~20% of the pilot failed
   on quota errors** — tell the user their subscription tier likely
   can't sustain the full batch, and suggest either upgrading tier,
   spacing the run out over multiple quota-refresh windows, or falling
   back to an API-key-based run for the remainder.

3. **Full run**, once the pilot looks healthy:
   ```bash
   python scripts/run_batch.py \
     --input_jsonl <path/to/data.jsonl> \
     --output_jsonl <path/to/data_score.jsonl> \
     --prompt_file references/eval_prompt.txt \
     --instruction_type ALL \
     --model "Gemini 3.1 Pro (High)" \
     --audio_root <dir/that/gen_path/is/relative/to> \
     --sleep 2
   ```
   The script is resumable — if it stops partway (quota, crash,
   Ctrl-C), re-running the exact same command will skip items already
   present in `--output_jsonl` and continue from where it left off.

4. **Report statistics** at the end: APS/DSD/RP percentage-true and the
   macro-average, exactly as printed by the script, plus how many items
   were skipped due to unresolvable errors (`null` scores) so the user
   knows how much of the reported percentage to trust.

## Notes on the underlying mechanism

- Each scored item is a single `agy -p "<rubric prompt with the audio
  file referenced inline>" --model "<gemini model>" --print-timeout
  <Ns>` call. The audio file is referenced with an inline
  `@path/to/audio.wav` in the prompt text so Antigravity's multimodal
  input handles the actual listening — no separate upload/delete step is
  needed (unlike the original `client.files.upload`/`client.files.delete`
  pattern, which was specific to the pay-per-token `google-genai` SDK).
  Verified: agy correctly distinguishes real audio content (e.g. tone vs
  silence, and scores the InstructTTSEval reference clips as consistent).
- Never fall back to writing your own ad-hoc loop that shells out to
  `agy` without going through `scripts/run_batch.py` — the script is
  the only place that implements the resumability, empty-response
  retry, and quota-error detection that make a 6,000-item run safe to
  attempt on a subscription plan.
