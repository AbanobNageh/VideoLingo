# Speaker detection (phase 3) — design

Status: approved in conversation on 2026-10-11, written for review.
Builds on: `docs/superpowers/specs/2026-10-10-story-context-and-series-design.md` (story bible, series mode).

## Goal

Know who speaks each sentence line of a video, so that

1. the translation can use it (priority 1): the speaker's pronouns, gender
   agreement, register and way of speaking, and in languages that drop the
   subject (Japanese, Korean) who "I" is;
2. the subtitles can show it (priority 2): `[Assane] I don't have it!`;
3. dubbing can use it later (priority 3, not in this phase).

Most use is translation into English from other languages; nothing in the
design is specific to a language pair.

## Decision: an audio LLM listens, the text LLM is the fallback

Measured on Lupin S01E01 (French), against two answer keys: 167 lines labelled
by hand from the dialogue ("easy") and the 45 lines where Netflix's SDH track
names the speaker, mostly off-screen voices ("hard").

| Method | Hard | Easy | Cost per 47-min episode |
|---|---|---|---|
| Gemini 3.8 Flash via OpenRouter, reasoning low, hears audio + reads lines | 89% | 99% | $0.11 |
| Same, normal reasoning | 87% | 98% | ~$0.38 |
| Text LLM + local DiariZen voice labels as hints | 82% | 94% | ~$0.05 + GPU |
| Text LLM only | 73% | 95% | ~$0.05 |
| Cheaper audio models (Gemini Flash-Lite 2.5/3.1/3.5, GPT Audio Mini) | 47–76% | 69–90% | $0.03–0.06 |

Local diarization alone (pyannote Community-1, DiariZen) merges similar voices
in loud scenes, and its labels misled the text LLM there. Local models are not
part of this phase; voice prints come back as a question for phase 4.

## 1. Where it runs and what it stores

### Pipeline

Inside the existing step "Summarization and multi-step translation":

`_4_1_summarize.get_summary` → `pipeline.review_terminology` (the review pause)
→ **`speakers.detect_speakers`** (new module `core/speakers.py`) →
`_4_2_translate.translate_all` → …

`core/speakers.py` holds the step: line times, pieces, audio clips, the calls
and the fallback. Validation of the `speakers` section, the "who speaks" block
and the voice-over rule live with the bible in `core/story_context.py` and
`core/prompts.py`; the subtitle names in `core/_6_gen_sub.py`.

The step runs after the pause so that it uses the characters as corrected by
the user (merged duplicates, fixed names). It does nothing when:

- `speaker_detection` is off, or
- the video has no story context (`output/log/story_context.json` is missing),
  or
- the bible already has a `speakers` section (a retry keeps it; deleting the
  section makes the step run again).

### Storage

A `speakers` section in `output/log/story_context.json`:

```json
"speakers": [
  {"line": 214, "speakers": ["c5"], "to": ["c1"]},
  {"line": 215, "speakers": ["c1", "c5"]},
  {"line": 216, "speakers": []}
]
```

- `line`: 1-based index into `split_by_meaning.txt`, as for scenes.
- `speakers`: character ids in speaking order, at most 2; `[]` when unknown.
- `to`: optional ids of who is addressed.
- Validation (in `validate_bible`): every id must be a character of the bible
  and every line must exist, else the bible is rejected; entries are sorted by
  line and a repeated line keeps its first entry. A bible without the section
  stays valid.
- `merge` does not touch `speakers`; `finish_episode` of series mode does not
  copy them into the series bible (they are per episode and are archived with
  the episode's `output/`).

### Settings (`config.yaml`)

| Key | Default | Meaning |
|---|---|---|
| `speaker_detection` | `false` | Turn the step on. Needs story context. |
| `speaker_model` | `google/gemini-3.8-flash` | Audio-capable model, called through `api.base_url` with `api.key`. Empty = text only. |
| `speaker_reasoning` | `low` | Reasoning effort sent to the model; empty = the model's default. |
| `speaker_names` | `false` | Speaker names in the subtitles (section 3). Needs speaker detection. |

Sidebar: two toggles below "Story context": "Speaker detection" and "Speaker
names in subtitles". The model and reasoning stay in `config.yaml`.

## 2. Deciding the speakers

### Line times and pieces

- Each sentence line gets its start and end time from the word timings
  (`output/log/cleaned_chunks.xlsx`) with `_6_gen_sub.get_sentence_timestamps`,
  the same matcher the subtitle step uses.
- Lines are read in pieces of 70 lines (`SPEAKER_PIECE_LINES`).
- The audio of a piece runs from 1 s before its first line to 1 s after its
  last line, cut from `output/audio/vocal.mp3` when Demucs made it, else
  `output/audio/raw.mp3`, and encoded as mono MP3 (16 kHz, 32 kbps) for the
  request.

### Prompt (`core/prompts.py`, `get_speaker_prompt`)

- the characters: id, label, gender, role;
- the summaries of the scenes the piece overlaps;
- the 10 lines before the piece with the speakers already decided;
- the piece's lines, numbered with their bible line numbers, each with its
  start time in seconds from the start of the clip;
- rules: decide from the voices heard together with the dialogue (names
  spoken, who answers whom, what each person would say); at most two speakers
  per line, in order; `[]` when not sure; a known character's voice-over (for
  example reading aloud off screen) is that character; `to` only when clear;
- reply: `{"lines": [{"line": n, "speakers": [...], "to": [...]}]}`.

### Calling the model

`ask_gpt` gets keyword-only `model`, `audio` and `reasoning` arguments:

- `audio=(bytes, "mp3")` adds an `input_audio` part to the user message;
- `reasoning="low"` sends OpenRouter's `reasoning: {"effort": "low"}`;
- `model` overrides `api.model` for this call;
- with audio, the cache entry also records the model and the audio's SHA-1,
  and a lookup matches them too, so a changed model or clip is not answered
  from the cache.

The reply is validated: lines outside the piece, unknown ids or more than two
speakers make `ask_gpt` ask again. Lines the reply leaves out get `[]`.

### Fallback

- `speaker_model` empty: every piece is asked without audio, with `api.model`.
- An audio request that fails after `ask_gpt`'s retries (for example the
  provider refuses the audio): that piece is asked again without audio, with
  `api.model`, and the console says so.
- Only a failure of the text request too stops the step; it can be retried
  like any LLM step.

### Use in the translation

`chunk_context(bible, first, last, text)` adds, when the bible has speakers
for the chunk:

```
Who speaks (line numbers as in the subtitles):
1: Vincent → Assane
2: Assane
3: Vincent, then Assane
```

- numbers are relative to the chunk (line `first` is 1), matching the
  numbering of the translation prompt;
- names are the characters' target names, else their labels;
- lines without speakers are left out;
- the speakers of the chunk are added to its "Characters" list;
- a rule follows the existing character rule: use who speaks each line for the
  speaker's pronouns, gender agreement, register and way of speaking.

### Bible prompt fix

`get_story_context_prompt` gets one more rule: a voice-over by a known
character (reading aloud, narrating off screen) belongs to that character; do
not create a separate narrator for it.

## 3. Speaker names in the subtitles

With `speaker_names` on and speakers in the bible:

- a subtitle starts with `[Name] ` when its speaker differs from the previous
  subtitle's; following subtitles of the same speaker have no prefix;
- Name = the character's `tgt_name`, else its `label`;
- no prefix on a subtitle whose line has no speaker or two speakers; the next
  subtitle with a single known speaker gets its name again;
- applies to `trans.srt` and the translated half of `src_trans.srt` and
  `trans_src.srt` (so also to the burned-in video); never to `src.srt` or the
  dubbing subtitles in `output/audio/`;
- the subtitles come from `translation_results_for_subtitles.xlsx`, whose rows
  are parts of the sentence lines: each row takes the speaker of the sentence
  line whose time span contains the row's midpoint.

Dubbing is not part of this phase.

## 4. Errors and testing

### Errors

- Missing audio file or word timings: the step prints a warning and asks every
  piece without audio.
- A line that cannot be timed (`get_sentence_timestamps` raises): the step
  prints the error and asks every piece without audio.
- Invalid edits to `speakers` at a later review: the bible is rejected with the
  reason, like other invalid edits.

### Tests (TDD, LLM and ffmpeg faked)

- line pieces and their audio windows;
- the prompt: characters, scenes, previous lines with speakers, times relative
  to the clip;
- the audio part, model and reasoning sent by `ask_gpt`, and the cache keyed on
  model and audio;
- validation of the `speakers` section and of a reply;
- fallback to text when the audio request fails, and when `speaker_model` is
  empty;
- the step skipped when off, without story context, or when speakers exist;
- the "who speaks" block per chunk;
- name prefixes in subtitles (change only, unknown and two-speaker lines,
  never in `src.srt` or dubbing subtitles);
- the bible prompt rule for voice-overs;
- the settings and sidebar toggles, with their strings in all 7 catalogs.

### Check on real data

Run the finished step on Lupin S01E01 and score it on both answer keys; it
should be close to the measured 89% (hard) / 99% (easy) at about $0.11. Then
the user runs one episode end to end with speaker names on.

## Out of scope

- Local diarization and voice prints (phase 4: same voice across episodes).
- Dubbing with a voice per character.
- Editing speakers in the app (the JSON file is edited by hand).
- Netflix-style dashes for two speakers in one subtitle.
