# Speaker detection (phase 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Know who speaks each sentence line (an audio LLM listens, a text LLM is the fallback), use it in the translation, and optionally show `[Name] ` in the translated subtitles.

**Architecture:** A new step `speakers.detect_speakers` runs after the review pause and writes a `speakers` section into `output/log/story_context.json`. `chunk_context` turns that section into a "Who speaks" block of each translation chunk; `align_timestamp_main` turns it into name prefixes of the translated subtitles. `ask_gpt` learns to send audio, a model and a reasoning effort.

**Tech Stack:** Python 3.12, OpenAI client against OpenRouter, ffmpeg, pandas, Streamlit, pytest.

**Spec:** `docs/superpowers/specs/2026-10-11-speaker-detection-design.md`

## Global Constraints

- Settings and defaults: `speaker_detection: false`, `speaker_model: 'google/gemini-3.8-flash'`, `speaker_reasoning: 'low'`, `speaker_names: false`; read with `load_key_or` so older config.yaml files keep working.
- Pieces of 70 lines (`SPEAKER_PIECE_LINES`), 10 previous decided lines, audio from 1 s before the first line to 1 s after the last, mono MP3 16 kHz 32 kbps, from `output/audio/vocal.mp3` else `output/audio/raw.mp3`.
- `speakers` entries: `{"line": n, "speakers": [≤2 ids], "to": [ids]}` (`to` optional), 1-based lines of `split_by_meaning.txt`.
- Name prefix `[Name] ` only on a speaker change, `tgt_name` else `label`; never in `src.srt` or `output/audio/*.srt`.
- Never stage the user's local `config.yaml` changes or `cookies.txt`; config defaults are committed through the index only.
- New UI strings go into all 7 catalogs in `translations/`; `t()` takes string literals only.
- No `.py` helper files in the repo outside the code and tests.

## Review Focus

1. A stop (`StopTask`, a subclass of `Exception`) during an audio request must stop the task, not trigger the text fallback.
2. A bible edited at a later review that removes a character still named in `speakers` is rejected with a reason, not a crash.
3. A retry of the step keeps an existing `speakers` section (no second paid run); deleting it runs the step again.
4. Subtitle rows whose midpoint falls in a gap between sentence lines still get the nearest line's speaker.
5. A reply that leaves lines out, or repeats a line, still gives exactly one entry per line of the piece.

---

### Task 1: `ask_gpt` sends audio, a model and a reasoning effort

**Files:** Modify `core/utils/ask_gpt.py`; Test `tests/test_speakers.py`

**Interfaces — Produces:** `ask_gpt(prompt, resp_type=None, valid_def=None, log_title="default", *, model=None, audio=None, reasoning=None)` where `audio=(bytes, "mp3")`; cache entries with audio carry `"audio": sha1`.

- [ ] Write failing tests with a fake `OpenAI` client recording `create(**params)`:
  - with `audio=(b"abc", "mp3")` the user content is `[{"type": "text", "text": prompt}, {"type": "input_audio", "input_audio": {"data": base64("abc"), "format": "mp3"}}]`;
  - `model="m"` replaces `api.model`; `reasoning="low"` sends `extra_body={"reasoning": {"effort": "low"}}`; without them the params are unchanged;
  - a second call with the same prompt, model and audio comes from the cache; another audio or another model is asked again;
  - a text call keeps its old cache behaviour.
- [ ] Run, see them fail; implement; run, see them pass; commit.

### Task 2: the `speakers` section of the bible

**Files:** Modify `core/story_context.py`; Test `tests/test_speakers.py`

**Interfaces — Produces:** `validate_bible` normalizes `data["speakers"]` when present (sorted by line, first entry of a repeated line kept, `to` dropped when empty); raises `BibleError` for unknown ids, more than two speakers, lines outside `first..last`, malformed entries. `merge` keeps the base's speakers.

- [ ] Failing tests: valid section normalized; each malformed case rejected; a bible without the section has no `speakers` key; `merge` ignores the update's speakers.
- [ ] Implement `_speakers(entries, first, last, ids)`; pass; commit.

### Task 3: the speaker prompt and the voice-over rule

**Files:** Modify `core/prompts.py`; Test `tests/test_speakers.py`

**Interfaces — Produces:** `get_speaker_prompt(characters, scenes, previous, piece, audio)`:
`characters` = bible characters, `scenes` = list of summaries, `previous` = list of `(line, text, names_text)`,
`piece` = list of `(line, text, start)` with `start` seconds from the clip start or `None`, `audio` = bool.

- [ ] Failing tests: the prompt holds each character's id, label, gender and role; the scene summaries; the previous lines with their speakers; the piece lines with `[12.3s]` times when audio and without times when not; the reply format and the rules (≤2 speakers, `[]` when unsure, voice-over is the character). The story context prompt has the voice-over rule.
- [ ] Implement; pass; commit.

### Task 4: the step `core/speakers.py` and its place in the pipeline

**Files:** Create `core/speakers.py`; Modify `core/pipeline.py`; Test `tests/test_speakers.py`

**Interfaces — Consumes:** Tasks 1–3. **Produces:** `detect_speakers()`, `pieces(count, size)`, `audio_window(times, first, last)`, `valid_reply(first, last, ids)`, `read_reply(resp, first, last)`, `cut_audio(path, start, end)`, `line_times(lines)`.

- [ ] Failing tests:
  - `pieces(150, 70) == [(1, 70), (71, 140), (141, 150)]`;
  - `audio_window` pads 1 s and never starts below 0;
  - `valid_reply` rejects lines outside the piece, unknown ids, three speakers, a non-list; `read_reply` gives one entry per line, `[]` for lines left out, first entry of a repeated line;
  - `detect_speakers` does nothing when off, without story context, or when the bible has speakers;
  - with audio: each piece is asked with `model`, `audio=(bytes, "mp3")` and `reasoning`; the second piece's prompt has the 10 previous lines with names; the bible gets one entry per line;
  - an audio request that raises → that piece is asked again without audio and without `model`; a `StopTask` is not caught;
  - `speaker_model` empty, or no audio file, or `line_times` raising → every piece text only;
  - `pipeline.SUBTITLE_STEPS` has `speakers.detect_speakers` between `pipeline.review_terminology` and `_4_2_translate.translate_all`.
- [ ] Implement; pass; commit.

### Task 5: "Who speaks" in each translation chunk

**Files:** Modify `core/story_context.py` (`chunk_context`); Test `tests/test_speakers.py`

- [ ] Failing tests: chunk lines 3–5 with speakers on 3 (c1 → c2), 4 (none), 5 (c2, c1) give `1: Marie Dubois → The landlord` and `3: The landlord, then Marie Dubois`, no line 2; a speaker not in the chunk's scenes is added to "Characters"; the speaker rule follows; a bible without speakers gives the old context unchanged.
- [ ] Implement; pass; commit.

### Task 6: speaker names in the subtitles

**Files:** Modify `core/_6_gen_sub.py`; Test `tests/test_speakers.py`

**Interfaces — Produces:** `speaker_prefixes(row_times, line_times, line_speakers, names) -> list[str]`; `align_timestamp_main` adds them to `Translation` before writing `SUBTITLE_OUTPUT_CONFIGS` when `speaker_names` is on and the bible has speakers.

- [ ] Failing tests: prefix on change only; none for unknown or two speakers and the next single speaker named again; a midpoint in a gap takes the nearest line; `align_timestamp_main` on a small fixture writes `[Marie] ` into `trans.srt`, `src_trans.srt`, `trans_src.srt` and not into `src.srt` or `output/audio/trans_subs_for_audio.srt`; with `speaker_names` off nothing changes.
- [ ] Implement; pass; commit.

### Task 7: settings, sidebar and strings

**Files:** Modify `config.yaml` (committed copy only, through `git hash-object`/`update-index`; working copy gets the same lines), `core/st_utils/sidebar_setting.py`, `translations/*.json`; Test `tests/test_speakers.py`

- [ ] Failing AppTest test on a copy of config.yaml: toggling "Speaker detection" saves `speaker_detection: true`; "Speaker names in subtitles" is disabled while detection is off and saves `speaker_names` when on.
- [ ] Implement the toggles below "Story context"; add the strings to all 7 catalogs; add the four keys to config.yaml; pass; full suite (826 + new pass, the 9 known failures only); commit.

### Task 8: check on real data, final review, merge

- [ ] Run the step on a copy of Lupin E01 (`series/Lupin/episodes/E01/output`) in a temporary folder, score against the hand-labelled speaker keys (kept outside the repo) (c19 ≡ c1); expect ≈ 89% hard / 99% easy at ≈ $0.11. Confirms MP3 works with Gemini through OpenRouter.
- [ ] Fresh opus reviewer over the whole branch; fix Critical/Important findings with failing tests first.
- [ ] Merge `--ff-only` into local main; do not push.
