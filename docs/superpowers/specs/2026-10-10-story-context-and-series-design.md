# Story context and series mode — design

Date: 2026-10-10
Status: approved in discussion, awaiting spec review

## Goal

Translate a video with knowledge of its story: what happens, who the characters
are, how they relate and speak. Carry that knowledge across the episodes of a
series, so that names, terms and the way characters address each other stay
consistent from one episode to the next.

Success looks like this: a French episode translated to English with story
context reads closer to its official English subtitles than the same episode
translated without it. Names stay the same in every episode, and pronouns and
register match the characters.

## Today

- `core/_4_1_summarize.py:get_summary` asks the LLM for a two-sentence `theme`
  and up to 15 terms, from only the first `summary_length` (8000) characters of
  `split_by_meaning.txt`. It merges `custom_terms.xlsx` and writes
  `output/log/terminology.json`.
- `core/_4_2_translate.py` splits the same sentence lines into chunks (600
  chars / 10 lines) and translates them in parallel. Each chunk gets the
  theme, the last 3 lines before it, the first 2 lines after it, and the terms
  whose `src` appears in the chunk (`generate_shared_prompt`,
  `core/prompts.py`).
- `pause_before_translate` lets the user edit `terminology.json`, which
  `pipeline.review_terminology` validates on resume.
- There is no notion of characters, scenes or speakers, and nothing persists
  between videos. `output/` holds one video at a time.

## Scope

Phase 1 (story bible for a single video) and phase 2 (series mode) are in this
spec. They share one bible format and one merge function.

Out of scope, each a later spec: speaker detection (phase 3), voice matching
across episodes (phase 4), an in-app bible editor, series endpoints in the API,
dubbing in series mode, and comparing local ASR models.

## 1. The bible format

### Per video: `output/log/story_context.json`

```json
{
  "version": 1,
  "synopsis": "A few sentences on what the video is about and what happens.",
  "characters": [
    {
      "id": "c1",
      "label": "Marie Dubois",
      "name": "Marie Dubois",
      "tgt_name": "Marie Dubois",
      "aliases": [{"src": "Marie", "tgt": "Marie"}, {"src": "Mme Dubois", "tgt": "Mrs. Dubois"}, {"src": "Maman", "tgt": null}],
      "gender": "female",
      "role": "Owner of the bakery, Lucas's mother",
      "relationships": "Mother of Lucas (c2); in conflict with her landlord (c3)",
      "speech": "Formal (vous) with customers, warm and casual with Lucas"
    },
    {
      "id": "c3",
      "label": "The landlord",
      "name": null,
      "tgt_name": null,
      "aliases": [],
      "gender": "male",
      "role": "Owns the building of the bakery",
      "relationships": "Pressures Marie (c1) about the rent",
      "speech": "Curt and formal"
    }
  ],
  "scenes": [
    {"lines": [1, 38], "summary": "Marie opens the bakery; Lucas arrives late.", "characters": ["c1", "c2"]}
  ],
  "glossary": [
    {"src": "la Boulangerie du Coin", "tgt": "the Corner Bakery", "note": "Marie's shop"}
  ]
}
```

### Character fields

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Stable id (`c1`, `c2`, …), never reused. Scenes refer to it. |
| `label` | yes | How the bible refers to the character: the name, or a description such as "The landlord". |
| `name` | no, `null` when never named | The name as spoken in the source language. |
| `tgt_name` | yes when `name` is set, else `null` | The target-language rendering of the name. Locked once set. |
| `aliases` | no, default `[]` | Other ways the character is referred to, one entry per spelling in the transcript, as `{"src", "tgt"}`. `tgt` is the fixed spelling in subtitles (locked once set), or `null` for words translated as words ("Maman"). A plain text is read as `{"src": text, "tgt": null}`, so older bibles stay valid. Family words and titles that several people are called are not aliases. |
| `gender` | no, default `"unknown"` | `male`, `female` or `unknown`. |
| `role`, `relationships`, `speech` | no, default `""` | Free text. |

Phase 3 will add an optional `voice` field. Phase 1 neither writes nor
requires it, and validation keeps unknown fields.

### Other parts

- `synopsis`: required string.
- `scenes`: list of `{lines: [first, last], summary, characters: [ids]}`.
  Line numbers are 1-based indexes into `split_by_meaning.txt`. Validation
  sorts scenes, clips them to the valid lines and trims overlaps (a scene
  starting inside the previous one starts after it; an empty scene is
  dropped), so a near miss by the LLM does not cost a retry. Gaps are
  allowed. Every id in `characters` must exist, otherwise the bible is
  rejected.
- `glossary`: list of `{src, tgt, note}` for terms that are not characters
  (places, organisations, objects, recurring phrases).

### Unnamed characters

- The bible prompt tells the LLM never to invent a name. A character who is
  never named gets a descriptive `label` and `name: null`.
- Only named characters become terms. Labels and the aliases of unnamed
  characters never become terms, because generic words such as "monsieur"
  would match unrelated lines. Unnamed characters still appear in the context
  of their scenes.
- When a later window or episode reveals a name, the update sets `name` and
  `tgt_name` on the same `id`. This is the only change to a name the merge
  accepts. The `label` stays as a description.
- An unnamed character is matched to an existing one only when the context
  makes it clearly the same person. When in doubt the LLM creates a new
  character: merging two entries by hand is safer than two people silently
  sharing one.

### Derived `terminology.json`

`terminology.json` keeps its current format, so that `search_things_to_note_in_prompt`
and the rest of the pipeline work unchanged. With story context on it is
derived from the bible, never edited by hand:

- `theme` is the `synopsis`.
- For each named character: one term with `src` = `name`, `tgt` =
  `tgt_name` and `note` = `role` (or `label` when `role` is empty).
- For each named character, every alias with a `tgt` is a term (`note`:
  "Another name of <label>"). Aliases with `tgt: null` never become terms: "Maman"
  must be translated as "Mom", not replaced by the character's name. They reach the translator
  through the chunk's character context instead (section 2).
- Each `glossary` entry is a term.
- The `custom_terms.xlsx` terms are added, as today.

## 2. Phase 1: building and using the bible

### Settings

- New `config.yaml` key `story_context: false`, shown as a "Story context"
  toggle in the sidebar next to the pause toggles. Off by default.
- New key `story_context_window` (default 30000): the maximum number of
  characters of numbered transcript sent in one bible call.
- The toggle is read once, by the bible step. After that, story context is
  active for the video in `output/` exactly when
  `output/log/story_context.json` exists: the review and the translation
  look at the file, not the setting. Switching the toggle in the middle of a
  video therefore cannot mix the two modes.
- The existing `pause_before_translate` toggle is the review switch. With
  story context on, its pause asks the user to review `story_context.json`
  instead of `terminology.json`. With it off, the pipeline runs without
  stopping.

### Code layout

- New module `core/story_context.py`: build, validate, merge, derive
  terminology, and select the context of a chunk.
- Prompts in `core/prompts.py`, next to the existing ones.
- New path constant `_4_1_STORY_CONTEXT = "output/log/story_context.json"`
  in `core/utils/models.py`.
- `core/pipeline.py` keeps its step list and labels. `get_summary` calls the
  bible builder when `story_context` is on. `review_terminology` validates
  the bible and regenerates `terminology.json` when it is on.
- New UI strings get entries in every `translations/*.json`, as
  `tests/test_ui_translations.py` requires.

### Building

1. Input: the lines of `split_by_meaning.txt`, numbered from 1, plus the
   `custom_terms.xlsx` terms as existing terms.
2. When the numbered transcript fits in `story_context_window`, one LLM call
   returns the complete bible.
3. Otherwise the transcript is cut into consecutive windows at line
   boundaries, processed in order. Each call receives the bible so far
   (synopsis, characters, glossary) and returns the scenes of its lines and
   new or updated characters and glossary entries. The result is combined
   with the merge function of section 3. A last call rewrites the synopsis
   from the per-window synopses.
4. Each response goes through `ask_gpt(resp_type='json', valid_def=...)`,
   so an invalid reply is retried as other steps do.
5. The file is written once and, like `terminology.json` today
   (`@check_file_exists`), not rebuilt on a retry, so the user's edits stay.

### Review

When the user resumes, the bible is validated. If it is invalid, the task
pauses again with the validator's message (the existing
`review_terminology` loop). If it is valid, `terminology.json` is
regenerated from it, then translation starts. Without the pause,
`terminology.json` is derived right after the build.

### Using it in translation

- `split_chunks_by_chars` also returns the line range of each chunk.
- For each chunk, the context is: the synopsis, the summaries of the scenes
  that overlap its lines, and the characters of those scenes plus every named
  character whose name or an alias appears in the chunk text. Each character
  is given as label, name → `tgt_name`, gender, role and speech.
- The chunk's story context takes the place of the two-sentence theme in the
  "Content Summary" slot of `generate_shared_prompt`, so neither that
  function nor `translate_lines` changes signature. The context ends with
  one rule: use the character information for pronouns, gender agreement
  and register, and write names as given.
- "Points to Note" keeps coming from `terminology.json`.
- With `story_context` off, every prompt is byte-for-byte the prompt of
  today. This keeps behaviour unchanged and keeps the `ask_gpt` response
  cache, which is keyed on the prompt, valid.

## 3. Merge

One function, `merge(base, update)`, used between windows of one video and
between episodes of a series:

- Characters are matched by `id`. Unknown ids are added as new characters.
- For an existing character: `aliases` are unioned by `src`; an alias `tgt` is locked once set, and only a `null` one can be filled; `role`,
  `relationships`, `speech` and a `gender` other than `unknown` take the new
  value when it is not empty.
- `name` and `tgt_name` are locked once `name` is set. An update that
  changes them is ignored, and the ignored proposal is logged. An update that
  sets them on a character whose `name` is `null` is accepted.
- Glossary entries are matched by `src`. An existing `tgt` is locked in the
  same way; a new `note` replaces an empty one.
- `synopsis` and `scenes` are not merged. Within a video, the scenes of all
  windows are concatenated. Between episodes, scenes stay with their
  episode.
- The user can change anything, locked values included, by editing the file.

## 4. Phase 2: series mode

### Storage

```
series/<name>/
  series.json         # name, source and target language, episodes and their status
  bible.json          # characters, glossary, episodes, first_episode per character
  snapshots/E01.json  # bible.json after each finished episode
  episodes/E01/       # source media, then the archived output of the episode
```

- `bible.json` has the `characters` and `glossary` of section 1, plus
  `episodes: [{number, title, summary}]`, `first_episode` on each character,
  and a series-level `synopsis`.
- An empty bible is created with the series. The user can fill it before
  episode 1, which serves as hand-written notes.
- Source and target language are fixed when the series is created.

### UI

- A mode switch at the top of the main page: Single video | Series. Series
  mode hides the single-video sections.
- Series mode shows:
  - a series picker and a "New series" form (name, source language, target
    language);
  - the episode table (number, file, status: pending, running, done,
    failed) and an add-episode control (upload or URL). Numbers are assigned
    in sequence and editable while the episode is pending;
  - Run next and Run all pending, with the existing progress, pause and stop
    panel (`_task_control_panel`) on its own runner;
  - a read-only view of the bible: characters (label, name → target name,
    role), episode summaries, and the path of `bible.json`.
- `output/` is shared. A series run does not start while `output/` holds a
  single video: the UI offers to archive it first. A single-video run does
  not start while a series runs.

### One episode

One `TaskRunner` plan per episode, built from the existing steps. Run all
pending concatenates the plans of the pending episodes.

1. Copy the media into `output/`, write the input manifest, and set
   `whisper.language` and `target_language` from the series, as the API's
   `/run` does with `update_key`.
2. Run the subtitle steps. With series mode the bible step always runs, its
   starting state is the snapshot before this episode, and its prompt adds
   the summaries of earlier episodes. It writes
   `output/log/story_context.json`: series characters and glossary, this
   episode's additions, its scenes and its synopsis.
3. Review pause when `pause_before_translate` is on. The user edits only
   that file.
4. After the subtitles are finished: merge the episode's characters and
   glossary into `bible.json`, set `first_episode` on new characters, add the
   episode summary, write `snapshots/E0N.json`, archive `output/` into
   `episodes/E0N/` (`cleanup()` with a destination parameter), and mark the
   episode done.

Step labels stay translation keys. The episode number is shown next to the
translated label, never inside the key.

### Ordering

- Episodes run strictly in number order. An episode runs only when every
  lower-numbered episode is done.
- Run all pending stops at the first failure and marks that episode failed.
  Running it again resumes from the intermediate files already in `output/`.
- Re-running the latest done episode starts from the snapshot before it and
  replaces its contribution to `bible.json`. Re-running an earlier episode
  re-translates it with the snapshot before it and leaves `bible.json` as it
  is.

## 5. Errors

- An invalid bible from the LLM is retried by `ask_gpt`. An invalid bible
  after an edit re-pauses with the validator's message.
- When the bible build still fails, the step fails, like the summary step
  today. The pipeline never continues without context when it is on.
- A locked-value conflict in a merge keeps the existing value and logs the
  proposal.
- An unreadable `series.json` or `bible.json` stops the series run with the
  path and the parse error, before anything is copied into `output/`.

## 6. Testing

pytest, following `tests/`:

- Without an LLM: validator (required fields, defaults, `name` without
  `tgt_name`, scene ranges, unknown ids), merge (locks, naming an unnamed
  character, new characters, alias union, glossary locks), derived
  `terminology.json` (unnamed characters excluded), chunk line ranges and
  context selection, windowing at line boundaries, and identical prompts with
  the toggle off.
- Series storage and ordering on a temporary folder: creation, episode
  numbering, order enforcement, snapshot and bible after a finished episode,
  re-running the latest and an earlier episode.
- One pipeline test with `ask_gpt` stubbed, in the style of
  `tests/test_pipeline_integration.py`, covering the story-context path.

Manual acceptance: a French episode with official English subtitles,
translated with and without story context, compared against those
subtitles; then two episodes of one series, checking names and the bible
after each.
