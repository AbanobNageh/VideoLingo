# Story Context (Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Behind a new "Story context" toggle, replace the two-sentence summary with a story bible of the whole video (synopsis, characters, scenes, glossary) and give every translation chunk the part of the bible that covers its lines.

**Architecture:** A new module `core/story_context.py` holds the bible: validation, merge, terminology derivation, chunk context and the LLM build (one call, or ordered windows merged together). `get_summary` calls it when the toggle is on and still writes `terminology.json`, derived from the bible, so the rest of the pipeline is unchanged. After the bible step, `output/log/story_context.json` existing is what switches the review pause and the translation to story context.

**Tech Stack:** Python 3.12, pytest, Streamlit, the existing `ask_gpt` wrapper (OpenAI-compatible API).

**Spec:** `docs/superpowers/specs/2026-10-10-story-context-and-series-design.md` (sections 1, 2, 3, 5 and 6; section 4, series mode, is a later plan).

## Global Constraints

- Never `git push`. Commit locally on the branch `feature/story-context` only.
- Never stage the user's local changes to `config.yaml` (it holds their API keys) or `cookies.txt`. Never run `git add -A`, `git add .`, `git add config.yaml` or `git commit -a`. Task 5 stages the new `config.yaml` keys through the index only.
- With `story_context` off, every LLM prompt is byte-for-byte the prompt of today.
- After the bible step, story context is active exactly when `output/log/story_context.json` exists. Only `get_summary` reads the `story_context` setting.
- Every new UI string exists in all 7 catalogs: `translations/{en,es,fr,ja,ru,zh-CN,zh-HK}.json`.
- Aliases never become terms in `terminology.json`; unnamed characters never become terms.
- Run tests with `.venv/Scripts/python -m pytest` from the repo root.
- Commit messages end with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

- The LLM returns a scene that overlaps the previous one or runs past its window: the scene is clipped, not a failed step (Task 1, `test_scenes_are_sorted_clipped_and_do_not_overlap`).
- The user breaks `story_context.json` during the review pause (missing field, invalid JSON): the task pauses again and `terminology.json` is left as it was (Task 6).
- A video with one line longer than `story_context_window`: that line gets a window of its own, no empty window, no endless loop (Task 4, `test_windows_fit_the_limit_and_give_a_long_line_its_own_window`).
- The toggle is switched on after the summary step already ran for this video (`terminology.json` exists, no bible): translation keeps the theme and does not fail (Task 7, `test_without_a_story_context_every_chunk_gets_the_theme`).
- A name or alias written in another case in the transcript ("MAMAN"): the character is still found; a generic alias of an unnamed character ("monsieur") never selects it (Task 3).

---

## File Structure

- Create `core/story_context.py`: the bible (validate, read and write, merge, terminology, chunk context, windows, build, the bible step).
- Modify `core/prompts.py`: add `get_story_context_prompt` and `get_story_synopsis_prompt`.
- Modify `core/utils/models.py`: add `_4_1_STORY_CONTEXT`.
- Modify `core/_4_1_summarize.py`: extract `load_custom_terms()`, branch to the bible step.
- Modify `core/pipeline.py`: review the bible at the pause.
- Modify `core/_4_2_translate.py`: per-chunk "Content Summary".
- Modify `core/st_utils/sidebar_setting.py`: the toggle.
- Modify `config.yaml` (index only for the commit): `story_context`, `story_context_window`.
- Modify `translations/*.json`, `tests/test_ui_translations.py`.
- Create `tests/test_story_context.py`: all new tests.

---

### Task 0: Test environment

**Files:** none in the repo.

- [ ] **Step 1: Install pytest into the project venv**

The venv has no pytest. Run:

```bash
uv pip install --python .venv/Scripts/python.exe pytest
```

Expected: `Installed 1 package` (or more, with its dependencies).

- [ ] **Step 2: Record the baseline**

Run: `.venv/Scripts/python -m pytest -q tests/test_backlog_fixes.py tests/test_ui_translations.py`
Expected: all pass. If any fail, write the failing test names down; they are not yours to fix, and later tasks must not add failures beyond them.

---

### Task 1: Bible validation and files

**Files:**
- Create: `core/story_context.py`
- Test: `tests/test_story_context.py`

**Interfaces:**
- Produces:
  - `class BibleError(ValueError)`
  - `GENDERS = ("male", "female", "unknown")`, `TEXT_FIELDS = ("role", "relationships", "speech")`
  - `normalize_character(character: dict) -> dict`
  - `validate_bible(data, first: int, last: int, known_ids=()) -> dict`: normalized copy; raises `BibleError`
  - `read_lines(path) -> list[str]`
  - `read_bible(path, line_count: int) -> dict`
  - `write_bible(path, bible: dict) -> None`
  - `bible_error(path, line_count: int) -> str | None`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_story_context.py`:

```python
"""Story context: the story bible of a video.

Spec: docs/superpowers/specs/2026-10-10-story-context-and-series-design.md
"""
import json
import os
from pathlib import Path

import pytest

from core import story_context as sc


def character(id, label, name=None, tgt_name=None, **fields):
    return {"id": id, "label": label, "name": name, "tgt_name": tgt_name, **fields}


def make_bible(**overrides):
    data = {
        "synopsis": "Marie runs a bakery.",
        "characters": [
            character("c1", "Marie Dubois", "Marie Dubois", "Marie Dubois",
                      aliases=["Maman"], gender="female", role="Baker"),
            character("c2", "The landlord", aliases=["monsieur"], gender="male"),
        ],
        "scenes": [
            {"lines": [1, 2], "summary": "Marie opens the shop.", "characters": ["c1"]},
            {"lines": [3, 4], "summary": "The landlord asks for rent.", "characters": ["c1", "c2"]},
        ],
        "glossary": [{"src": "la Boulangerie", "tgt": "the Bakery", "note": "Marie's shop"}],
    }
    data.update(overrides)
    return sc.validate_bible(data, 1, 4)


# ------------------------------------------------------------------
# Validation and files
# ------------------------------------------------------------------

def test_a_sparse_character_gets_its_defaults():
    result = sc.validate_bible({"synopsis": "s", "characters": [{"id": "c1", "label": "The waiter"}]}, 1, 1)
    assert result["characters"] == [{
        "id": "c1", "label": "The waiter", "name": None, "tgt_name": None, "aliases": [],
        "gender": "unknown", "role": "", "relationships": "", "speech": ""}]
    assert result["scenes"] == [] and result["glossary"] == [] and result["version"] == 1


@pytest.mark.parametrize("bad", [
    {"label": "No id"},
    {"id": "c1"},
    {"id": "c1", "label": "  "},
    {"id": "c1", "label": "Marie", "name": "Marie"},
    {"id": "c1", "label": "Marie", "aliases": "Maman"},
    "Marie",
])
def test_a_character_without_its_required_fields_is_rejected(bad):
    with pytest.raises(sc.BibleError):
        sc.validate_bible({"synopsis": "s", "characters": [bad]}, 1, 1)


def test_character_fields_are_normalized():
    result = sc.validate_bible({"synopsis": " s ", "characters": [
        {"id": "c1", "label": "Marie", "name": "Marie", "tgt_name": "Marie", "gender": "Female",
         "aliases": ["Maman", " Maman ", ""], "voice": [0.1]},
        {"id": "c2", "label": "Robot", "tgt_name": "R2", "gender": "robot"},
    ]}, 1, 1)
    marie, robot = result["characters"]
    assert result["synopsis"] == "s"
    assert marie["gender"] == "female" and marie["aliases"] == ["Maman"] and marie["voice"] == [0.1]
    assert robot["gender"] == "unknown" and robot["tgt_name"] is None


def test_character_ids_must_be_unique():
    with pytest.raises(sc.BibleError, match="c1"):
        sc.validate_bible({"synopsis": "s", "characters": [
            {"id": "c1", "label": "A"}, {"id": "c1", "label": "B"}]}, 1, 1)


@pytest.mark.parametrize("bad", [
    {},
    {"synopsis": 3},
    [],
    {"synopsis": "s", "characters": {}},
    {"synopsis": "s", "glossary": [{"src": "a", "note": "n"}]},
    {"synopsis": "s", "scenes": [{"lines": [1], "summary": "x"}]},
    {"synopsis": "s", "scenes": [{"lines": ["1", "2"], "summary": "x"}]},
])
def test_a_malformed_bible_is_rejected(bad):
    with pytest.raises(sc.BibleError):
        sc.validate_bible(bad, 1, 10)


def test_a_scene_naming_an_unknown_character_is_rejected():
    with pytest.raises(sc.BibleError, match="c9"):
        sc.validate_bible({"synopsis": "s", "scenes": [
            {"lines": [1, 2], "summary": "x", "characters": ["c9"]}]}, 1, 10)


def test_scenes_may_name_characters_known_from_earlier():
    result = sc.validate_bible({"synopsis": "s", "scenes": [
        {"lines": [1, 2], "summary": "x", "characters": ["c9"]}]}, 1, 10, known_ids=["c9"])
    assert result["scenes"][0]["characters"] == ["c9"]


def test_scenes_are_sorted_clipped_and_do_not_overlap():
    scenes = [{"lines": [5, 12], "summary": "b"}, {"lines": [1, 6], "summary": "a"},
              {"lines": [11, 30], "summary": "c"}, {"lines": [14, 15], "summary": "inside c"},
              {"lines": [25, 30], "summary": "after the end"}]
    result = sc.validate_bible({"synopsis": "s", "scenes": scenes}, 1, 20)
    assert [(s["lines"], s["summary"]) for s in result["scenes"]] == [
        ([1, 6], "a"), ([7, 12], "b"), ([13, 20], "c")]
    assert all(s["characters"] == [] for s in result["scenes"])


def test_bible_files_round_trip_and_report_errors(tmp_path):
    path = tmp_path / "story_context.json"
    sc.write_bible(path, make_bible())
    assert sc.read_bible(path, 4) == make_bible()
    assert sc.bible_error(path, 4) is None
    path.write_text('{"synopsis": "s", "characters": [{"id": "c1"}]}', encoding="utf-8")
    assert "label" in sc.bible_error(path, 4)
    path.write_text('{"synopsis": "s",}', encoding="utf-8")
    assert sc.bible_error(path, 4)
    assert sc.bible_error(tmp_path / "missing.json", 4)


def test_lines_are_read_as_the_translation_reads_them(tmp_path):
    path = tmp_path / "split.txt"
    path.write_text("Bonjour.\nÇa va ?\n", encoding="utf-8")
    assert sc.read_lines(path) == ["Bonjour.", "Ça va ?"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py`
Expected: collection error, `ModuleNotFoundError: No module named 'core.story_context'` (or `ImportError`).

- [ ] **Step 3: Write the implementation**

Create `core/story_context.py`:

```python
"""Story context: the story bible of a video (synopsis, characters, scenes, glossary).

The bible is built from the numbered lines of split_by_meaning.txt, reviewed by
the user like terminology.json, and gives each translation chunk the part of
the story it needs. Spec: docs/superpowers/specs/2026-10-10-story-context-and-series-design.md
"""
import json
from pathlib import Path

GENDERS = ("male", "female", "unknown")
TEXT_FIELDS = ("role", "relationships", "speech")


class BibleError(ValueError):
    """A bible the pipeline can not use; the message says what to fix."""


def _list(data, key):
    value = data.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise BibleError(f"`{key}` must be a list")
    return value


def normalize_character(character):
    """A character with the defaults of its optional fields; raises BibleError."""
    if not isinstance(character, dict):
        raise BibleError(f"Each character must be an object: {character!r}")
    result = dict(character)  # keeps fields of later phases, such as `voice`
    for key in ("id", "label"):
        if not isinstance(result.get(key), str) or not result[key].strip():
            raise BibleError(f"Each character needs a `{key}`: {character!r}")
        result[key] = result[key].strip()
    for key in ("name", "tgt_name"):
        value = result.get(key)
        if value is not None and not isinstance(value, str):
            raise BibleError(f"`{key}` of {result['id']} must be a text or null")
        result[key] = value.strip() if value and value.strip() else None
    if result["name"] and not result["tgt_name"]:
        raise BibleError(f"{result['id']} has a `name` but no `tgt_name`")
    if not result["name"]:
        result["tgt_name"] = None
    aliases = result.get("aliases") or []
    if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
        raise BibleError(f"`aliases` of {result['id']} must be a list of texts")
    result["aliases"] = list(dict.fromkeys(alias.strip() for alias in aliases if alias.strip()))
    gender = str(result.get("gender") or "unknown").strip().lower()
    result["gender"] = gender if gender in GENDERS else "unknown"
    for key in TEXT_FIELDS:
        value = result.get(key) or ""
        if not isinstance(value, str):
            raise BibleError(f"`{key}` of {result['id']} must be a text")
        result[key] = value.strip()
    return result


def _glossary_entry(entry):
    if not isinstance(entry, dict):
        raise BibleError(f"Each glossary entry must be an object: {entry!r}")
    result = dict(entry)
    for key in ("src", "tgt"):
        if not isinstance(result.get(key), str) or not result[key].strip():
            raise BibleError(f"Each glossary entry needs a `{key}`: {entry!r}")
        result[key] = result[key].strip()
    note = result.get("note") or ""
    if not isinstance(note, str):
        raise BibleError(f"`note` of {result['src']} must be a text")
    result["note"] = note.strip()
    return result


def _scenes(scenes, first, last, ids):
    """Scenes sorted, clipped to `first`..`last` and without overlaps; empty ones are dropped."""
    parsed = []
    for scene in scenes:
        if not isinstance(scene, dict):
            raise BibleError(f"Each scene must be an object: {scene!r}")
        lines = scene.get("lines")
        if not (isinstance(lines, list) and len(lines) == 2
                and all(isinstance(n, int) and not isinstance(n, bool) for n in lines)):
            raise BibleError(f"`lines` of a scene must be [first, last]: {scene!r}")
        summary = scene.get("summary") or ""
        if not isinstance(summary, str):
            raise BibleError(f"`summary` of scene {lines} must be a text")
        present = scene.get("characters") or []
        if not isinstance(present, list) or not all(isinstance(i, str) for i in present):
            raise BibleError(f"`characters` of scene {lines} must be a list of ids")
        unknown = [i for i in present if i not in ids]
        if unknown:
            raise BibleError(f"Scene {lines} names unknown characters: {', '.join(unknown)}")
        parsed.append({**scene, "lines": [max(lines[0], first), min(lines[1], last)],
                       "summary": summary.strip(), "characters": present})
    parsed.sort(key=lambda scene: scene["lines"][0])
    result, end = [], first - 1
    for scene in parsed:
        start = max(scene["lines"][0], end + 1)
        if start > scene["lines"][1]:
            continue
        scene["lines"] = [start, scene["lines"][1]]
        result.append(scene)
        end = scene["lines"][1]
    return result


def validate_bible(data, first, last, known_ids=()):
    """A normalized copy of `data` for lines `first`..`last`; raises BibleError with what to fix.

    `known_ids` are characters of earlier parts that scenes may name.
    """
    if not isinstance(data, dict):
        raise BibleError("The story context must be a JSON object")
    synopsis = data.get("synopsis")
    if not isinstance(synopsis, str):
        raise BibleError("`synopsis` must be a text")
    characters = [normalize_character(c) for c in _list(data, "characters")]
    ids = [c["id"] for c in characters]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise BibleError(f"Character ids are used twice: {', '.join(duplicates)}")
    glossary = [_glossary_entry(entry) for entry in _list(data, "glossary")]
    scenes = _scenes(_list(data, "scenes"), first, last, set(ids) | set(known_ids))
    return {**data, "version": data.get("version", 1), "synopsis": synopsis.strip(),
            "characters": characters, "scenes": scenes, "glossary": glossary}


def read_lines(path):
    """The sentence lines of split_by_meaning.txt, read as the translation reads them."""
    return Path(path).read_text(encoding="utf-8").strip().split("\n")


def read_bible(path, line_count):
    return validate_bible(json.loads(Path(path).read_text(encoding="utf-8")), 1, line_count)


def write_bible(path, bible):
    Path(path).write_text(json.dumps(bible, ensure_ascii=False, indent=2), encoding="utf-8")


def bible_error(path, line_count):
    """What is wrong with the bible file, or None when the pipeline can use it."""
    try:
        read_bible(path, line_count)
    except (OSError, ValueError) as e:
        return str(e)
    return None
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/story_context.py tests/test_story_context.py
git commit -m "feat(story-context): validate and store the story bible" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Merge with locked names

**Files:**
- Modify: `core/story_context.py`
- Test: `tests/test_story_context.py`

**Interfaces:**
- Consumes: `validate_bible`, `TEXT_FIELDS` (Task 1).
- Produces: `merge(base: dict, update: dict) -> tuple[dict, list[str]]`. Both arguments are validated bibles. Returns the merged bible (a new object; `base` is unchanged) and the refused proposals as messages. Synopsis and scenes of `base` are kept as they are.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_story_context.py`:

```python
# ------------------------------------------------------------------
# Merge
# ------------------------------------------------------------------

def update_with(**data):
    return sc.validate_bible({"synopsis": "", **data}, 1, 4)


def test_merge_adds_new_characters_and_keeps_the_base_unchanged():
    base = make_bible()
    merged, conflicts = sc.merge(base, update_with(characters=[character("c3", "Lucas", "Lucas", "Lucas")]))
    assert [c["id"] for c in merged["characters"]] == ["c1", "c2", "c3"]
    assert conflicts == [] and len(base["characters"]) == 2


def test_a_named_character_keeps_its_name():
    update = update_with(characters=[character("c1", "Marie", "Marie D.", "Mary Dubois", role="Owner")])
    merged, conflicts = sc.merge(make_bible(), update)
    marie = merged["characters"][0]
    assert (marie["name"], marie["tgt_name"], marie["label"]) == ("Marie Dubois", "Marie Dubois", "Marie Dubois")
    assert marie["role"] == "Owner"
    assert len(conflicts) == 1 and "c1" in conflicts[0] and "Mary Dubois" in conflicts[0]


@pytest.mark.parametrize("name,tgt_name", [("Marie Dubois", "Marie Dubois"), (None, None)])
def test_repeating_the_same_name_or_none_is_no_conflict(name, tgt_name):
    update = update_with(characters=[character("c1", "Marie", name, tgt_name)])
    assert sc.merge(make_bible(), update)[1] == []


def test_an_unnamed_character_can_be_named_later():
    update = update_with(characters=[character("c2", "Bernard", "Bernard", "Bernard", aliases=["patron"])])
    merged, conflicts = sc.merge(make_bible(), update)
    landlord = merged["characters"][1]
    assert (landlord["name"], landlord["tgt_name"], landlord["label"]) == ("Bernard", "Bernard", "The landlord")
    assert landlord["aliases"] == ["monsieur", "patron"] and conflicts == []


def test_empty_values_do_not_erase_known_facts():
    update = update_with(characters=[character("c1", "Marie", gender="unknown", role="", voice=[0.2])])
    marie = sc.merge(make_bible(), update)[0]["characters"][0]
    assert marie["gender"] == "female" and marie["role"] == "Baker" and marie["voice"] == [0.2]


def test_glossary_translations_are_locked():
    base = make_bible(glossary=[{"src": "la Boulangerie", "tgt": "the Bakery", "note": ""}])
    update = update_with(glossary=[
        {"src": "la Boulangerie", "tgt": "the Bread Shop", "note": "Marie's shop"},
        {"src": "le Marché", "tgt": "the Market", "note": ""}])
    merged, conflicts = sc.merge(base, update)
    assert merged["glossary"] == [
        {"src": "la Boulangerie", "tgt": "the Bakery", "note": "Marie's shop"},
        {"src": "le Marché", "tgt": "the Market", "note": ""}]
    assert len(conflicts) == 1 and "the Bread Shop" in conflicts[0]


def test_merge_leaves_synopsis_and_scenes_of_the_base():
    base = make_bible()
    merged, _ = sc.merge(base, update_with(synopsis="other", scenes=[{"lines": [1, 1], "summary": "x"}]))
    assert merged["synopsis"] == base["synopsis"] and merged["scenes"] == base["scenes"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py -k "merge or name or glossary or erase"`
Expected: FAIL with `AttributeError: module 'core.story_context' has no attribute 'merge'`.

- [ ] **Step 3: Write the implementation**

In `core/story_context.py`, add `import copy` to the imports (above `import json`), and append:

```python
def merge(base, update):
    """`base` with the characters and glossary of `update`, and the proposals it refused.

    Both are validated bibles. Names and glossary translations are locked once
    set: only a character without a name can get one. Synopsis and scenes of
    `base` stay as they are.
    """
    merged = copy.deepcopy(base)
    conflicts = []
    characters = {c["id"]: c for c in merged["characters"]}
    for new in update["characters"]:
        old = characters.get(new["id"])
        if old is None:
            old = characters[new["id"]] = copy.deepcopy(new)
            merged["characters"].append(old)
            continue
        if old["name"] is None:
            old["name"], old["tgt_name"] = new["name"], new["tgt_name"]
        elif new["name"] is not None and (new["name"], new["tgt_name"]) != (old["name"], old["tgt_name"]):
            conflicts.append(f'{old["id"]} ({old["label"]}): kept "{old["name"]}" → "{old["tgt_name"]}", '
                             f'ignored "{new["name"]}" → "{new["tgt_name"]}"')
        old["aliases"] += [alias for alias in new["aliases"] if alias not in old["aliases"]]
        if new["gender"] != "unknown":
            old["gender"] = new["gender"]
        for key in TEXT_FIELDS:
            if new[key]:
                old[key] = new[key]
        for key, value in new.items():
            old.setdefault(key, copy.deepcopy(value))
    glossary = {entry["src"]: entry for entry in merged["glossary"]}
    for entry in update["glossary"]:
        old = glossary.get(entry["src"])
        if old is None:
            old = glossary[entry["src"]] = dict(entry)
            merged["glossary"].append(old)
        elif entry["tgt"] != old["tgt"]:
            conflicts.append(f'"{old["src"]}": kept "{old["tgt"]}", ignored "{entry["tgt"]}"')
        if not old["note"] and entry["note"]:
            old["note"] = entry["note"]
    return merged, conflicts
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/story_context.py tests/test_story_context.py
git commit -m "feat(story-context): merge bibles with locked names" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Terminology and chunk context

**Files:**
- Modify: `core/story_context.py`
- Test: `tests/test_story_context.py`

**Interfaces:**
- Consumes: validated bibles (Task 1).
- Produces:
  - `derive_terminology(bible: dict, custom_terms: list[dict]) -> dict`, in the `terminology.json` format `{"theme": str, "terms": [{"src", "tgt", "note"}]}`
  - `chunk_context(bible: dict, first: int, last: int, text: str) -> str`: the "Content Summary" of a chunk of lines `first`..`last` whose text is `text`
  - `CHARACTER_RULE: str`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_story_context.py`:

```python
# ------------------------------------------------------------------
# Terminology and chunk context
# ------------------------------------------------------------------

def test_terminology_comes_from_named_characters_glossary_and_custom_terms():
    custom = [{"src": "baguette", "tgt": "baguette", "note": "bread"}]
    assert sc.derive_terminology(make_bible(), custom) == {"theme": "Marie runs a bakery.", "terms": [
        {"src": "Marie Dubois", "tgt": "Marie Dubois", "note": "Baker"},
        {"src": "la Boulangerie", "tgt": "the Bakery", "note": "Marie's shop"},
        {"src": "baguette", "tgt": "baguette", "note": "bread"}]}


def test_a_character_without_a_role_is_noted_by_its_label():
    bible = make_bible(characters=[character("c1", "Lucas", "Lucas", "Lucas")], scenes=[])
    assert sc.derive_terminology(bible, [])["terms"][0]["note"] == "Lucas"


def test_chunk_context_has_its_scenes_and_their_characters():
    context = sc.chunk_context(make_bible(), 1, 2, "Bonjour !")
    assert context.startswith("Synopsis: Marie runs a bakery.")
    assert "Marie opens the shop." in context and "asks for rent" not in context
    assert '- Marie Dubois (c1): name "Marie Dubois" → "Marie Dubois"; also called Maman; female; role: Baker' in context
    assert "The landlord" not in context
    assert context.endswith(sc.CHARACTER_RULE)


def test_chunk_context_spanning_two_scenes_has_both():
    context = sc.chunk_context(make_bible(), 2, 3, "...")
    assert "Marie opens the shop. / The landlord asks for rent." in context
    assert "- The landlord (c2): never named; also called monsieur; male" in context


def test_named_characters_are_found_by_name_or_alias_in_any_case():
    bible = make_bible(scenes=[])
    assert "(c1)" in sc.chunk_context(bible, 1, 1, "MAMAN, viens !")
    assert "(c1)" not in sc.chunk_context(bible, 1, 1, "Il pleut.")


def test_aliases_of_unnamed_characters_do_not_select_them():
    assert "(c2)" not in sc.chunk_context(make_bible(scenes=[]), 1, 1, "Oui, monsieur.")


def test_a_video_without_characters_or_scenes_has_only_its_synopsis():
    bible = make_bible(characters=[], scenes=[])
    assert sc.chunk_context(bible, 1, 4, "text") == "Synopsis: Marie runs a bakery."
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py -k "terminology or chunk or found or aliases or without"`
Expected: FAIL with `AttributeError: module 'core.story_context' has no attribute 'derive_terminology'` (and `chunk_context`).

- [ ] **Step 3: Write the implementation**

Append to `core/story_context.py`:

```python
CHARACTER_RULE = ("Use the gender, relationships and speech of these characters to choose pronouns, "
                  "gender agreement and the level of formality, and write their names as given after →.")


def derive_terminology(bible, custom_terms):
    """terminology.json of a video with story context: the names, the glossary and the custom terms.

    Aliases are left out: "Maman" is translated as "Mom", not as the name of the
    character. The chunk context tells the translator who an alias is.
    """
    terms = [{"src": c["name"], "tgt": c["tgt_name"], "note": c["role"] or c["label"]}
             for c in bible["characters"] if c["name"]]
    terms += [{"src": g["src"], "tgt": g["tgt"], "note": g["note"]} for g in bible["glossary"]]
    return {"theme": bible["synopsis"], "terms": terms + list(custom_terms)}


def _describe(character):
    details = [f'name "{character["name"]}" → "{character["tgt_name"]}"' if character["name"] else "never named"]
    if character["aliases"]:
        details.append("also called " + ", ".join(character["aliases"]))
    if character["gender"] != "unknown":
        details.append(character["gender"])
    details += [f"{key}: {character[key]}" for key in TEXT_FIELDS if character[key]]
    return f"- {character['label']} ({character['id']}): " + "; ".join(details)


def chunk_context(bible, first, last, text):
    """The "Content Summary" of the chunk of lines `first`..`last`, whose text is `text`.

    The characters are those of the scenes the chunk overlaps, and the named
    characters whose name or alias the chunk contains.
    """
    scenes = [s for s in bible["scenes"] if s["lines"][0] <= last and s["lines"][1] >= first]
    present = {i for scene in scenes for i in scene["characters"]}
    lowered = text.lower()
    characters = [c for c in bible["characters"] if c["id"] in present or (
        c["name"] and any(n.lower() in lowered for n in (c["name"], *c["aliases"])))]
    parts = [f"Synopsis: {bible['synopsis']}"]
    if scenes:
        parts.append("Current scene: " + " / ".join(scene["summary"] for scene in scenes))
    if characters:
        parts.append("Characters:\n" + "\n".join(_describe(c) for c in characters))
        parts.append(CHARACTER_RULE)
    return "\n".join(parts)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/story_context.py tests/test_story_context.py
git commit -m "feat(story-context): derive terminology and the context of a chunk" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Prompts, windows and the build

**Files:**
- Modify: `core/prompts.py` (append at the end of the file)
- Modify: `core/story_context.py`
- Test: `tests/test_story_context.py`

**Interfaces:**
- Consumes: `validate_bible`, `merge` (Tasks 1-2); `ask_gpt(prompt, resp_type, valid_def, log_title)` from `core.utils`, whose `valid_def(resp)` returns `{"status": "success"|"error", "message": str}`.
- Produces:
  - `core.prompts.get_story_context_prompt(numbered_lines: str, first: int, last: int, bible: dict, custom_terms: list[dict], next_id: str) -> str`
  - `core.prompts.get_story_synopsis_prompt(synopses: list[str]) -> str`
  - `story_context.DEFAULT_WINDOW = 30000`
  - `story_context.empty_bible() -> dict`
  - `story_context.windows(lines: list[str], limit: int) -> list[tuple[int, int]]`: 1-based inclusive ranges
  - `story_context.numbered(lines, first, last) -> str`
  - `story_context.next_id(bible) -> str`
  - `story_context.build_story_context(lines: list[str], custom_terms: list[dict], limit: int) -> dict`: a validated bible for lines `1..len(lines)`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_story_context.py`:

```python
# ------------------------------------------------------------------
# Prompts, windows and the build
# ------------------------------------------------------------------

@pytest.fixture
def languages(monkeypatch):
    import core.prompts as prompts
    monkeypatch.setattr(prompts, "load_key", lambda key: {"target_language": "English"}[key])
    monkeypatch.setattr(prompts, "get_source_language", lambda: "French")


def fake_gpt(monkeypatch, replies):
    """ask_gpt of story_context answering `replies` in order; each reply must pass its valid_def."""
    calls = []

    def ask(prompt, resp_type=None, valid_def=None, log_title="default"):
        reply = replies[len(calls)]
        calls.append({"prompt": prompt, "log_title": log_title})
        if valid_def:
            assert valid_def(reply)["status"] == "success", valid_def(reply)
        return reply

    monkeypatch.setattr(sc, "ask_gpt", ask)
    return calls


def test_windows_fit_the_limit_and_give_a_long_line_its_own_window():
    lines = ["a" * 10, "b" * 100, "c", "d"]
    assert sc.windows(lines, 50) == [(1, 1), (2, 2), (3, 4)]
    assert sc.windows(lines, 10_000) == [(1, 4)]


def test_numbered_lines():
    assert sc.numbered(["x", "y", "z"], 2, 3) == "2: y\n3: z"


def test_next_id_counts_on_from_the_highest():
    assert sc.next_id(make_bible()) == "c3"
    assert sc.next_id(sc.empty_bible()) == "c1"


def test_the_prompt_carries_the_known_characters_and_the_rules(languages):
    from core.prompts import get_story_context_prompt
    prompt = get_story_context_prompt("3: Bonjour.", 3, 3, make_bible(),
                                      [{"src": "baguette", "tgt": "baguette", "note": ""}], "c3")
    assert "lines 3 to 3" in prompt and "3: Bonjour." in prompt
    assert '"role": "Baker"' in prompt and 'starting at "c3"' in prompt
    assert "NEVER invent a name" in prompt and "- baguette: baguette" in prompt
    assert "Marie opens the shop." not in prompt  # scenes of earlier parts are not sent


def test_a_short_video_is_read_in_one_call(monkeypatch, languages):
    reply = {"synopsis": "Marie opens.", "characters": [character("c1", "Marie", "Marie", "Marie")],
             "scenes": [{"lines": [1, 2], "summary": "Opening.", "characters": ["c1"]}], "glossary": []}
    calls = fake_gpt(monkeypatch, [reply])
    bible = sc.build_story_context(["Bonjour.", "Salut Marie."], [], 30000)
    assert len(calls) == 1 and calls[0]["log_title"] == "story_context"
    assert "1: Bonjour.\n2: Salut Marie." in calls[0]["prompt"]
    assert bible["synopsis"] == "Marie opens." and bible["scenes"][0]["lines"] == [1, 2]


def test_a_long_video_is_read_in_parts_that_build_on_each_other(monkeypatch, languages):
    lines = ["Bonjour Marie.", "Le loyer, madame.", "Je suis Bernard."]
    replies = [
        {"synopsis": "Part one.",
         "characters": [character("c1", "Marie", "Marie", "Marie"), character("c2", "The landlord")],
         "scenes": [{"lines": [1, 2], "summary": "Rent.", "characters": ["c1", "c2"]}], "glossary": []},
        {"synopsis": "Part two.", "characters": [character("c2", "The landlord", "Bernard", "Bernard")],
         "scenes": [{"lines": [3, 3], "summary": "Bernard.", "characters": ["c2"]}], "glossary": []},
        {"synopsis": "The whole video."},
    ]
    calls = fake_gpt(monkeypatch, replies)
    bible = sc.build_story_context(lines, [], 40)
    assert [c["log_title"] for c in calls] == ["story_context", "story_context", "story_context_synopsis"]
    assert '"The landlord"' in calls[1]["prompt"] and 'starting at "c3"' in calls[1]["prompt"]
    assert "Part one." in calls[2]["prompt"] and "Part two." in calls[2]["prompt"]
    assert bible["synopsis"] == "The whole video."
    assert [s["lines"] for s in bible["scenes"]] == [[1, 2], [3, 3]]
    assert bible["characters"][1]["name"] == "Bernard"


def test_a_reply_with_a_name_but_no_target_name_is_sent_back(monkeypatch, languages):
    seen = {}

    def ask(prompt, resp_type=None, valid_def=None, log_title="default"):
        seen["valid"] = valid_def
        return {"synopsis": "s", "characters": [], "scenes": [], "glossary": []}

    monkeypatch.setattr(sc, "ask_gpt", ask)
    sc.build_story_context(["Bonjour."], [], 30000)
    verdict = seen["valid"]({"synopsis": "s", "characters": [{"id": "c1", "label": "Marie", "name": "Marie"}]})
    assert verdict["status"] == "error" and "tgt_name" in verdict["message"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py -k "windows or numbered or next_id or prompt or video or reply"`
Expected: FAIL with `AttributeError` for `windows` / `numbered` / `next_id` / `empty_bible` / `build_story_context`, and `ImportError` for `get_story_context_prompt`.

- [ ] **Step 3: Write the prompts**

Append to `core/prompts.py` (it already has `import json` and `from core.utils import *`):

```python
## ================================================================
# @ story_context.py
STORY_CONTEXT_EXAMPLE = {
    "synopsis": "What these lines are about and what happens, in 2 to 4 sentences.",
    "characters": [
        {"id": "c1", "label": "Marie Dubois", "name": "Marie Dubois", "tgt_name": "Marie Dubois",
         "aliases": ["Marie", "Maman"], "gender": "female", "role": "Owner of the bakery",
         "relationships": "Neighbour of c2", "speech": "Formal with customers, casual with her son"},
        {"id": "c2", "label": "The neighbour", "name": None, "tgt_name": None, "aliases": [],
         "gender": "male", "role": "Lives above the bakery", "relationships": "Complains to c1 about the noise",
         "speech": "Curt and formal"},
    ],
    "scenes": [{"lines": [1, 38], "summary": "Marie opens the bakery; the neighbour complains.",
                "characters": ["c1", "c2"]}],
    "glossary": [{"src": "la Boulangerie du Coin", "tgt": "the Corner Bakery", "note": "Marie's shop"}],
}


def get_story_context_prompt(numbered_lines, first, last, bible, custom_terms, next_id):
    src_lang = get_source_language()
    tgt_lang = load_key("target_language")
    known = json.dumps({"characters": bible["characters"], "glossary": bible["glossary"]},
                       ensure_ascii=False, indent=2)
    terms = "\n".join(f"- {term['src']}: {term['tgt']}" for term in custom_terms) or "(none)"
    example = json.dumps(STORY_CONTEXT_EXAMPLE, ensure_ascii=False, indent=2)
    return f"""
## Role
You are a script supervisor preparing a {src_lang} video for translation into {tgt_lang}. You record its story, characters and terms so that every subtitle can be translated with the right context.

## Task
Read lines {first} to {last} of the transcript below and return:
1. synopsis: what these lines are about and what happens, in 2 to 4 sentences, in {tgt_lang}
2. characters: the people or characters who speak or are talked about in these lines and are new, or of whom these lines tell something new
3. scenes: consecutive stretches of these lines that belong together (same place, time or conversation), each with a one-sentence summary in {tgt_lang} and the ids of the characters present
4. glossary: names of places, organisations, objects and recurring phrases that must be translated the same way every time (at most 15; no characters, none of the existing terms below)

## Characters and glossary known from earlier lines
Reuse their `id` when they appear again. Return a known character only when you add information. Never change a known `name`, `tgt_name` or glossary `tgt`.
<known>
{known}
</known>

## Rules for characters
- `id`: a known id, or for a new character the next free id, starting at "{next_id}" and counting up
- `label`: the name, or when the character is never named a short description in {tgt_lang} such as "The landlord"
- `name`: the name exactly as written in the transcript, or null when the character is never named. NEVER invent a name
- `tgt_name`: how to write the name in {tgt_lang} subtitles; null when `name` is null
- `aliases`: other ways the character is called in the transcript (first name, nickname, title, family word such as "Mom")
- `gender`: "male", "female", or "unknown" when the transcript does not show it
- `role`, `relationships` (refer to other characters by id) and `speech` (formal or casual, and how they address whom), in {tgt_lang}
- An unnamed character is the same as a known one only when it is clearly the same person; when in doubt, create a new character
- When a known character with `name` null is named in these lines, return that id with its `name` and `tgt_name`

## Rules for scenes
- `lines` is [first, last], between {first} and {last}, in order, without overlaps
- Put every line in a scene when you can

## Existing terms
Do not repeat these in the glossary:
{terms}

## INPUT
<transcript>
{numbered_lines}
</transcript>

## Output in only JSON format and no other text
```json
{example}
```

Note: Start your answer with ```json and end with ```, do not add any other text.
""".strip()


def get_story_synopsis_prompt(synopses):
    tgt_lang = load_key("target_language")
    parts = "\n".join(f"{i}. {synopsis}" for i, synopsis in enumerate(synopses, 1))
    return f"""
## Task
These are the synopses of the consecutive parts of one video, in order. Write one synopsis of the whole video in 3 to 5 sentences, in {tgt_lang}: what it is about and what happens.

<parts>
{parts}
</parts>

## Output in only JSON format and no other text
```json
{{"synopsis": "The synopsis of the whole video"}}
```

Note: Start your answer with ```json and end with ```, do not add any other text.
""".strip()
```

- [ ] **Step 4: Write the build**

In `core/story_context.py`, extend the imports to:

```python
import copy
import json
import re
from pathlib import Path

from core.prompts import get_story_context_prompt, get_story_synopsis_prompt
from core.utils import ask_gpt, check_cancel, rprint
```

and append:

```python
DEFAULT_WINDOW = 30000


def empty_bible():
    return {"version": 1, "synopsis": "", "characters": [], "scenes": [], "glossary": []}


def numbered(lines, first, last):
    return "\n".join(f"{n}: {lines[n - 1]}" for n in range(first, last + 1))


def windows(lines, limit):
    """1-based ranges of lines whose numbered text fits in `limit` characters.

    A line longer than `limit` gets a range of its own.
    """
    ranges, first, size = [], 1, 0
    for number, line in enumerate(lines, 1):
        length = len(f"{number}: {line}\n")
        if size and size + length > limit:
            ranges.append((first, number - 1))
            first, size = number, 0
        size += length
    ranges.append((first, len(lines)))
    return ranges


def next_id(bible):
    numbers = [int(c["id"][1:]) for c in bible["characters"] if re.fullmatch(r"c\d+", c["id"])]
    return f"c{max(numbers, default=0) + 1}"


def _valid_part(first, last, known_ids):
    def valid(resp):
        try:
            validate_bible(resp, first, last, known_ids)
        except BibleError as e:
            return {"status": "error", "message": str(e)}
        return {"status": "success", "message": "Story context completed"}
    return valid


def _valid_synopsis(resp):
    if isinstance(resp, dict) and isinstance(resp.get("synopsis"), str) and resp["synopsis"].strip():
        return {"status": "success", "message": "Synopsis completed"}
    return {"status": "error", "message": "`synopsis` must be a text"}


def build_story_context(lines, custom_terms, limit):
    """The bible of the sentence `lines`, read by the LLM in windows of at most `limit` characters.

    Each window gets the characters and glossary found so far and its reply is
    merged into them; a last call writes the synopsis of the whole video when
    there was more than one window.
    """
    if not lines:
        raise ValueError("There are no sentences to build the story context from")
    bible, synopses = empty_bible(), []
    parts = windows(lines, limit)
    for index, (first, last) in enumerate(parts, 1):
        check_cancel()
        rprint(f"📖 Reading the story: lines {first}-{last} ({index}/{len(parts)})")
        known = [c["id"] for c in bible["characters"]]
        prompt = get_story_context_prompt(numbered(lines, first, last), first, last, bible, custom_terms, next_id(bible))
        reply = ask_gpt(prompt, resp_type="json", valid_def=_valid_part(first, last, known), log_title="story_context")
        part = validate_bible(reply, first, last, known)
        bible, conflicts = merge(bible, part)
        for conflict in conflicts:
            rprint(f"[yellow]⚠️ Story context: {conflict}[/yellow]")
        bible["scenes"] += part["scenes"]
        synopses.append(part["synopsis"])
    if len(synopses) == 1:
        bible["synopsis"] = synopses[0]
    else:
        reply = ask_gpt(get_story_synopsis_prompt(synopses), resp_type="json",
                        valid_def=_valid_synopsis, log_title="story_context_synopsis")
        bible["synopsis"] = reply["synopsis"].strip()
    return validate_bible(bible, 1, len(lines))
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add core/prompts.py core/story_context.py tests/test_story_context.py
git commit -m "feat(story-context): build the bible with the LLM, in windows for long videos" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: The bible step in the summary

**Files:**
- Modify: `core/utils/models.py` (constant and `__all__`)
- Modify: `core/story_context.py`
- Modify: `core/_4_1_summarize.py`
- Modify: `config.yaml` (working copy and index, never the user's other changes)
- Test: `tests/test_story_context.py`

**Interfaces:**
- Consumes: `build_story_context`, `read_lines`, `read_bible`, `write_bible`, `derive_terminology`, `DEFAULT_WINDOW`.
- Produces:
  - `core.utils.models._4_1_STORY_CONTEXT = "output/log/story_context.json"` (exported)
  - `story_context.save_terminology(bible: dict, custom_terms: list[dict]) -> None`: writes `output/log/terminology.json`
  - `story_context.summarize(custom_terms: list[dict]) -> None`: the bible step
  - `core._4_1_summarize.load_custom_terms() -> dict` (`{"terms": [...]}`)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_story_context.py`:

```python
# ------------------------------------------------------------------
# The bible step in the summary
# ------------------------------------------------------------------

def _summary_workdir(monkeypatch, tmp_path, config, lines):
    import core._4_1_summarize as module
    monkeypatch.chdir(tmp_path)
    os.makedirs("output/log")
    Path("config.yaml").write_text(config, encoding="utf-8")
    Path("output/log/split_by_meaning.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return module


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_summary_without_story_context_is_unchanged(monkeypatch, tmp_path):
    module = _summary_workdir(monkeypatch, tmp_path, "story_context: false\nsummary_length: 8000\n", ["Bonjour."])
    monkeypatch.setattr(module, "load_custom_terms", lambda: {"terms": []})
    monkeypatch.setattr(module, "get_summary_prompt", lambda content, terms: f"summary of {content}")
    monkeypatch.setattr(module, "ask_gpt", lambda prompt, **kwargs: {"theme": prompt, "terms": []})
    module.get_summary()
    assert _read("output/log/terminology.json") == {"theme": "summary of Bonjour.", "terms": []}
    assert not Path("output/log/story_context.json").exists()


def test_summary_with_story_context_writes_the_bible_and_its_terminology(monkeypatch, tmp_path, languages):
    module = _summary_workdir(monkeypatch, tmp_path, "story_context: true\n", ["Bonjour Marie."])
    custom = {"src": "baguette", "tgt": "baguette", "note": "bread"}
    monkeypatch.setattr(module, "load_custom_terms", lambda: {"terms": [custom]})
    fake_gpt(monkeypatch, [{"synopsis": "Hello.", "characters": [character("c1", "Marie", "Marie", "Marie")],
                            "scenes": [], "glossary": []}])
    module.get_summary()
    assert _read("output/log/story_context.json")["characters"][0]["name"] == "Marie"
    assert _read("output/log/terminology.json") == {
        "theme": "Hello.", "terms": [{"src": "Marie", "tgt": "Marie", "note": "Marie"}, custom]}


def test_an_existing_story_context_is_kept_on_a_retry(monkeypatch, tmp_path):
    module = _summary_workdir(monkeypatch, tmp_path, "story_context: true\n", ["a", "b", "c", "d"])
    sc.write_bible("output/log/story_context.json", make_bible())
    monkeypatch.setattr(module, "load_custom_terms", lambda: {"terms": []})
    monkeypatch.setattr(sc, "ask_gpt", lambda *args, **kwargs: pytest.fail("built again"))
    module.get_summary()
    assert _read("output/log/terminology.json")["theme"] == "Marie runs a bakery."
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py -k "summary or retry"`
Expected: FAIL: `AttributeError: ... has no attribute 'load_custom_terms'`.

- [ ] **Step 3: Add the path constant**

In `core/utils/models.py`, after the line `_4_1_TERMINOLOGY = "output/log/terminology.json"` add:

```python
_4_1_STORY_CONTEXT = "output/log/story_context.json"
```

and in `__all__`, after `"_4_1_TERMINOLOGY",` add:

```python
    "_4_1_STORY_CONTEXT",
```

- [ ] **Step 4: Add the bible step**

In `core/story_context.py`, extend the imports:

```python
import os
```

(next to `import json`), and

```python
from core.utils import ask_gpt, check_cancel, load_key_or, rprint
from core.utils.models import _3_2_SPLIT_BY_MEANING, _4_1_STORY_CONTEXT, _4_1_TERMINOLOGY
```

Then append:

```python
def save_terminology(bible, custom_terms):
    with open(_4_1_TERMINOLOGY, "w", encoding="utf-8") as f:
        json.dump(derive_terminology(bible, custom_terms), f, ensure_ascii=False, indent=4)


def summarize(custom_terms):
    """The summary step with story context: the bible, then terminology.json derived from it.

    An existing bible is kept, so the edits of a review survive a retry.
    """
    lines = read_lines(_3_2_SPLIT_BY_MEANING)
    if os.path.exists(_4_1_STORY_CONTEXT):
        bible = read_bible(_4_1_STORY_CONTEXT, len(lines))
    else:
        limit = int(load_key_or("story_context_window", DEFAULT_WINDOW))
        bible = build_story_context(lines, custom_terms, limit)
        write_bible(_4_1_STORY_CONTEXT, bible)
    save_terminology(bible, custom_terms)
    rprint(f"💾 Story context saved to → `{_4_1_STORY_CONTEXT}`")
```

- [ ] **Step 5: Branch the summary**

Replace `core/_4_1_summarize.py` lines 1-56 (imports through `rprint("📝 Summarizing and extracting terminology ...")`) so the file starts like this; everything from `def valid_summary(response_data):` down stays as it is:

```python
import json
from core.prompts import get_summary_prompt
import pandas as pd
from core.story_context import summarize as summarize_story_context
from core.utils import *
from core.utils.models import _3_2_SPLIT_BY_MEANING, _4_1_TERMINOLOGY

CUSTOM_TERMS_PATH = 'custom_terms.xlsx'

def combine_chunks():
    """Combine the text chunks identified by whisper into a single long text"""
    with open(_3_2_SPLIT_BY_MEANING, 'r', encoding='utf-8') as file:
        sentences = file.readlines()
    cleaned_sentences = [line.strip() for line in sentences]
    combined_text = ' '.join(cleaned_sentences)
    return combined_text[:load_key('summary_length')]  #! Return only the first x characters

def search_things_to_note_in_prompt(sentence):
    """Search for terms to note in the given sentence"""
    with open(_4_1_TERMINOLOGY, 'r', encoding='utf-8') as file:
        things_to_note = json.load(file)
    things_to_note_list = [term['src'] for term in things_to_note['terms'] if term['src'].lower() in sentence.lower()]
    if things_to_note_list:
        prompt = '\n'.join(
            f'{i+1}. "{term["src"]}": "{term["tgt"]}",'
            f' meaning: {term["note"]}'
            for i, term in enumerate(things_to_note['terms'])
            if term['src'] in things_to_note_list
        )
        return prompt
    else:
        return None

def load_custom_terms():
    """The terms of custom_terms.xlsx, in the format of terminology.json"""
    custom_terms = pd.read_excel(CUSTOM_TERMS_PATH)
    custom_terms_json = {
        "terms": 
            [
                {
                    "src": str(row.iloc[0]),
                    "tgt": str(row.iloc[1]), 
                    "note": str(row.iloc[2])
                }
                for _, row in custom_terms.iterrows()
            ]
    }
    if len(custom_terms) > 0:
        rprint(f"📖 Custom Terms Loaded: {len(custom_terms)} terms")
        rprint("📝 Terms Content:", json.dumps(custom_terms_json, indent=2, ensure_ascii=False))
    return custom_terms_json

# Kept on a retry, so that the edits of `pause_before_translate` are not overwritten
@check_file_exists(_4_1_TERMINOLOGY)
def get_summary():
    custom_terms_json = load_custom_terms()
    if load_key_or("story_context", False):
        summarize_story_context(custom_terms_json["terms"])
        return
    src_content = combine_chunks()
    summary_prompt = get_summary_prompt(src_content, custom_terms_json)
    rprint("📝 Summarizing and extracting terminology ...")
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py tests/test_backlog_fixes.py`
Expected: all pass (including `test_edited_terminology_is_kept_on_a_retry`).

- [ ] **Step 7: Add the config keys without staging the user's config changes**

Write this script to the session scratchpad as `add_story_config.py` (not into the repo):

```python
"""Add the story-context keys to config.yaml: the working copy, and the index from HEAD.

The index gets HEAD's config.yaml plus the new keys only, so the user's local
changes (API keys) are never staged.
"""
import subprocess

BLOCK = """
# *Build a story context of the whole video (synopsis, characters, scenes, glossary) and give each translated chunk its part of it
story_context: false

# *Maximum characters of numbered transcript sent to the LLM in one story-context call; longer videos are read in parts
story_context_window: 30000
"""
ANCHOR = "pause_after_translate: false\n"


def add(text):
    if "story_context:" in text:
        return text
    newline = "\r\n" if "\r\n" in text else "\n"
    anchor = ANCHOR.replace("\n", newline)
    assert anchor in text, "pause_after_translate not found"
    return text.replace(anchor, anchor + BLOCK.replace("\n", newline), 1)


with open("config.yaml", encoding="utf-8", newline="") as f:
    working = f.read()
with open("config.yaml", "w", encoding="utf-8", newline="") as f:
    f.write(add(working))

head = subprocess.run(["git", "show", "HEAD:config.yaml"], capture_output=True, check=True).stdout.decode("utf-8")
blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], input=add(head).encode("utf-8"),
                      capture_output=True, check=True).stdout.decode().strip()
subprocess.run(["git", "update-index", "--cacheinfo", f"100644,{blob},config.yaml"], check=True)
print("staged", blob)
```

Run it from the repo root: `.venv/Scripts/python C:/Users/TUF/AppData/Local/Temp/claude/D--Projects-VideoLingo/3f783b77-e332-41ac-803b-4d8e73491e75/scratchpad/add_story_config.py`

Then verify:

Run: `git diff --cached config.yaml`
Expected: only the 6 added lines (two comments, two keys, two blank lines), no `api` or `key` lines.

Run: `git diff config.yaml`
Expected: the user's own changes (API keys, languages) still unstaged, and no story-context lines (they are in both).

- [ ] **Step 8: Commit**

```bash
git add core/utils/models.py core/story_context.py core/_4_1_summarize.py tests/test_story_context.py
git commit -m "feat(story-context): build the bible in the summary step when enabled" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git show --stat HEAD
```

Expected: the commit lists `config.yaml` with `6 +` and the four files; `git status --short` still shows ` M config.yaml` (the user's unstaged changes) and `?? cookies.txt`.

---

### Task 6: Review the bible at the pause

**Files:**
- Modify: `core/pipeline.py:9-10` (imports), `:43-47` (messages), `:62-75` (`review_terminology`)
- Modify: `translations/*.json` (2 keys)
- Modify: `tests/test_ui_translations.py:14-20`, `:120-121`
- Test: `tests/test_story_context.py`

**Interfaces:**
- Consumes: `story_context.read_lines`, `read_bible`, `save_terminology`; `_4_1_summarize.load_custom_terms`.
- Produces: `pipeline.REVIEW_STORY_CONTEXT`, `pipeline.INVALID_STORY_CONTEXT` (translation keys), `pipeline.story_context_error() -> str | None`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_story_context.py`:

```python
# ------------------------------------------------------------------
# Review at the pause
# ------------------------------------------------------------------

def _wait_for(condition, timeout=3):
    import time
    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_the_pause_reviews_the_story_context_and_derives_terminology_from_the_edit(monkeypatch, tmp_path):
    from core import pipeline
    from core.task_runner import TaskRunner
    import core._4_1_summarize as summarize
    monkeypatch.chdir(tmp_path)
    os.makedirs("output/log")
    Path("output/log/split_by_meaning.txt").write_text("a\nb\nc\nd\n", encoding="utf-8")
    bible_path = Path("output/log/story_context.json")
    sc.write_bible(bible_path, make_bible())
    sc.save_terminology(make_bible(), [])
    monkeypatch.setattr(pipeline, "load_key", lambda key: {"pause_before_translate": True}[key])
    monkeypatch.setattr(summarize, "load_custom_terms", lambda: {"terms": []})
    calls = []
    runner = TaskRunner()
    runner.start([("Summarization and multi-step translation", pipeline.review_terminology),
                  ("after", lambda: calls.append("translated"))])
    try:
        assert _wait_for(lambda: runner.state == "paused")
        assert runner.pause_message == pipeline.REVIEW_STORY_CONTEXT
        before = Path("output/log/terminology.json").read_text(encoding="utf-8")
        bible_path.write_text('{"synopsis": "s", "characters": [{"id": "c1"}]}', encoding="utf-8")
        runner.resume()
        assert _wait_for(lambda: runner.pause_message == pipeline.INVALID_STORY_CONTEXT)
        assert runner.state == "paused" and calls == []
        assert Path("output/log/terminology.json").read_text(encoding="utf-8") == before
        edited = make_bible()
        edited["characters"][1].update(name="Bernard", tgt_name="Bernard")
        sc.write_bible(bible_path, edited)
        runner.resume()
    finally:
        runner.resume()
        runner._thread.join(3)
    assert runner.state == "completed" and calls == ["translated"]
    assert {"src": "Bernard", "tgt": "Bernard", "note": "The landlord"} in _read("output/log/terminology.json")["terms"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py -k pause`
Expected: FAIL with `AttributeError: module 'core.pipeline' has no attribute 'REVIEW_STORY_CONTEXT'`.

- [ ] **Step 3: Implement the review**

In `core/pipeline.py`, change the models import to:

```python
from core.utils.models import (_3_2_SPLIT_BY_MEANING, _4_1_STORY_CONTEXT, _4_1_TERMINOLOGY, _4_2_TRANSLATION,
                               _5_SPLIT_SUB, _10_DUB_TRUNCATED, _TEXT_DONE_MARKER, _AUDIO_DONE_MARKER)
```

After the line `INVALID_TERMINOLOGY = ...` add:

```python
REVIEW_STORY_CONTEXT = "The story context is ready for review. Edit `output/log/story_context.json` if needed, then press Resume to start translating."
INVALID_STORY_CONTEXT = "`output/log/story_context.json` can not be used after your edit. The reason is in the console. Fix it, then press Resume."
```

After `def terminology_error():` (and its body) add:

```python
def story_context_error():
    """What is wrong with the edited story context, or None once terminology.json is derived from it again."""
    from core import story_context
    from core._4_1_summarize import load_custom_terms
    try:
        lines = story_context.read_lines(_3_2_SPLIT_BY_MEANING)
        bible = story_context.read_bible(_4_1_STORY_CONTEXT, len(lines))
    except (OSError, ValueError) as e:
        return str(e)
    story_context.save_terminology(bible, load_custom_terms()["terms"])
    return None
```

Replace `review_terminology` with:

```python
def review_terminology():
    """Optional checkpoint `pause_before_translate`: the task waits until the user resumes it.

    A video with story context is reviewed through its story_context.json instead of terminology.json.
    """
    runner = TaskRunner._current
    if runner is None or not load_key("pause_before_translate") or Path(_4_2_TRANSLATION).exists():
        return
    if Path(_4_1_STORY_CONTEXT).exists():
        path, check, message, invalid = _4_1_STORY_CONTEXT, story_context_error, REVIEW_STORY_CONTEXT, INVALID_STORY_CONTEXT
    else:
        path, check, message, invalid = _4_1_TERMINOLOGY, terminology_error, REVIEW_TERMINOLOGY, INVALID_TERMINOLOGY
    while True:
        runner.pause(message)
        TaskRunner.check_cancel()
        error = check()
        if error is None:
            return
        print(f"⚠️ {path}: {error}")
        message = invalid
```

- [ ] **Step 4: Add the translations**

Write this script to the scratchpad as `add_ui_keys.py`:

```python
"""Add UI keys to every catalog in translations/; argv[1] is a JSON file {key: {locale: text}}."""
import json
import sys

entries = json.load(open(sys.argv[1], encoding="utf-8"))
for locale in ("en", "es", "fr", "ja", "ru", "zh-CN", "zh-HK"):
    path = f"translations/{locale}.json"
    with open(path, encoding="utf-8") as f:
        catalog = json.load(f)
    for key, texts in entries.items():
        catalog[key] = key if locale == "en" else texts[locale]
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(catalog, ensure_ascii=False, indent=4) + "\n")
```

Write the scratchpad file `review_keys.json`:

```json
{
  "The story context is ready for review. Edit `output/log/story_context.json` if needed, then press Resume to start translating.": {
    "es": "El contexto de la historia está listo para revisar. Edite `output/log/story_context.json` si es necesario y pulse Reanudar para empezar a traducir.",
    "fr": "Le contexte de l'histoire est prêt à être relu. Modifiez `output/log/story_context.json` si nécessaire, puis appuyez sur Reprendre pour lancer la traduction.",
    "ja": "ストーリーの文脈の確認ができます。必要に応じて `output/log/story_context.json` を編集し、「再開」を押して翻訳を開始してください。",
    "ru": "Контекст сюжета готов к проверке. При необходимости отредактируйте `output/log/story_context.json`, затем нажмите «Продолжить», чтобы начать перевод.",
    "zh-CN": "故事背景已生成，可以校对。如需修改请编辑 `output/log/story_context.json`，然后点击“继续”开始翻译。",
    "zh-HK": "故事背景已生成，可以校對。如需修改請編輯 `output/log/story_context.json`，然後點擊「繼續」開始翻譯。"
  },
  "`output/log/story_context.json` can not be used after your edit. The reason is in the console. Fix it, then press Resume.": {
    "es": "No se puede usar `output/log/story_context.json` después de su edición. El motivo aparece en la consola. Corríjalo y pulse Reanudar.",
    "fr": "`output/log/story_context.json` est inutilisable après votre modification. La raison est affichée dans la console. Corrigez-le, puis appuyez sur Reprendre.",
    "ja": "編集後の `output/log/story_context.json` を使用できません。理由はコンソールに表示されています。修正してから「再開」を押してください。",
    "ru": "Не удаётся использовать `output/log/story_context.json` после правки. Причина выведена в консоль. Исправьте файл и нажмите «Продолжить».",
    "zh-CN": "修改后的 `output/log/story_context.json` 无法使用，原因见控制台。请修正后再点击“继续”。",
    "zh-HK": "修改後的 `output/log/story_context.json` 無法使用，原因見控制台。請修正後再點擊「繼續」。"
  }
}
```

Run: `.venv/Scripts/python C:/Users/TUF/AppData/Local/Temp/claude/D--Projects-VideoLingo/3f783b77-e332-41ac-803b-4d8e73491e75/scratchpad/add_ui_keys.py C:/Users/TUF/AppData/Local/Temp/claude/D--Projects-VideoLingo/3f783b77-e332-41ac-803b-4d8e73491e75/scratchpad/review_keys.json`
Then `git diff --stat translations/`: expected 7 files, `2 +` each.

- [ ] **Step 5: Cover the new messages in the UI translation test**

In `tests/test_ui_translations.py`, change the `core.pipeline` import to:

```python
from core.pipeline import (
    INVALID_STORY_CONTEXT,
    INVALID_TERMINOLOGY,
    INVALID_TRANSLATION,
    REVIEW_STORY_CONTEXT,
    REVIEW_TERMINOLOGY,
    REVIEW_TRANSLATION,
    get_steps,
)
```

and the first line of `_pipeline_labels` to:

```python
    labels = {REVIEW_TERMINOLOGY, INVALID_TERMINOLOGY, REVIEW_TRANSLATION, INVALID_TRANSLATION,
              REVIEW_STORY_CONTEXT, INVALID_STORY_CONTEXT}
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py tests/test_backlog_fixes.py tests/test_ui_translations.py`
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add core/pipeline.py translations/ tests/test_ui_translations.py tests/test_story_context.py
git commit -m "feat(story-context): review the story context at the pause before translation" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Story context in each translation chunk

**Files:**
- Modify: `core/_4_2_translate.py` (imports, new function, `translate_all`)
- Test: `tests/test_story_context.py`

**Interfaces:**
- Consumes: `story_context.read_bible`, `chunk_context`; `_4_1_STORY_CONTEXT`.
- Produces: `_4_2_translate.chunk_summary_prompts(chunks: list[str], theme_prompt) -> list`: one "Content Summary" per chunk.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_story_context.py`:

```python
# ------------------------------------------------------------------
# Story context in each translation chunk
# ------------------------------------------------------------------

def test_without_a_story_context_every_chunk_gets_the_theme(monkeypatch, tmp_path):
    import core._4_2_translate as translate
    monkeypatch.chdir(tmp_path)
    assert translate.chunk_summary_prompts(["a\nb", "c"], "theme") == ["theme", "theme"]


def test_each_chunk_gets_the_story_context_of_its_lines(monkeypatch, tmp_path):
    import core._4_2_translate as translate
    monkeypatch.chdir(tmp_path)
    os.makedirs("output/log")
    sc.write_bible("output/log/story_context.json", make_bible())
    first, second = translate.chunk_summary_prompts(["Bonjour.\nOui.", "Le loyer.\nNon."], "theme")
    assert "Marie opens the shop." in first and "asks for rent" not in first
    assert "asks for rent" in second and "Marie opens the shop." not in second
    assert "The landlord (c2)" in second
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py -k chunk_gets`
Expected: FAIL with `AttributeError: module 'core._4_2_translate' has no attribute 'chunk_summary_prompts'`.

- [ ] **Step 3: Implement**

In `core/_4_2_translate.py`, add to the imports (after `import json`):

```python
import os
```

and after `from core._6_gen_sub import align_timestamp`:

```python
from core.story_context import chunk_context, read_bible
```

After `get_after_content` add:

```python
# The "Content Summary" of each chunk: its story context when the video has one, else the theme
def chunk_summary_prompts(chunks, theme_prompt):
    if not os.path.exists(_4_1_STORY_CONTEXT):
        return [theme_prompt] * len(chunks)
    bible = read_bible(_4_1_STORY_CONTEXT, sum(len(chunk.split('\n')) for chunk in chunks))
    prompts, first = [], 1
    for chunk in chunks:
        last = first + len(chunk.split('\n')) - 1
        prompts.append(chunk_context(bible, first, last, chunk))
        first = last + 1
    return prompts
```

In `translate_all`, after the `with open(_4_1_TERMINOLOGY ...)` block that sets `theme_prompt`, add:

```python
    summary_prompts = chunk_summary_prompts(chunks, theme_prompt)
```

and change the submit line to:

```python
                future = executor.submit(translate_chunk, chunk, chunks, summary_prompts[i], i)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py tests/test_backlog_fixes.py`
Expected: all pass (including `test_split_chunks_has_no_empty_chunk` and the prompt-style tests, which prove the prompts without story context are unchanged).

- [ ] **Step 5: Commit**

```bash
git add core/_4_2_translate.py tests/test_story_context.py
git commit -m "feat(story-context): give each translation chunk the story context of its lines" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: The sidebar toggle

**Files:**
- Modify: `core/st_utils/sidebar_setting.py` (before `pause_before_translate = st.toggle(`, around line 372)
- Modify: `translations/*.json` (2 keys)

**Interfaces:**
- Consumes: `load_key_or`, `update_key(key, value, add_missing=True)` (already imported in `sidebar_setting.py`).
- Produces: the `story_context` setting, read by `get_summary` (Task 5).

- [ ] **Step 1: Write the failing check**

Add the toggle first, so that `tests/test_ui_translations.py::test_literal_ui_keys_exist_in_every_locale` fails on its keys. In `core/st_utils/sidebar_setting.py`, immediately before `        pause_before_translate = st.toggle(`, insert:

```python
        story_context = st.toggle(
            t("Story context"),
            value=bool(load_key_or("story_context", False)),
            help=t("Build a story context of the whole video (synopsis, characters, scenes, glossary) before translating, and give each part of the translation the context it needs. With Pause before translation on, you can edit `output/log/story_context.json` first"),
        )
        if story_context != bool(load_key_or("story_context", False)):
            update_key("story_context", story_context, add_missing=True)
            st.rerun()

```

- [ ] **Step 2: Run the test to verify it fails**

Run: `.venv/Scripts/python -m pytest -q tests/test_ui_translations.py -k literal`
Expected: FAIL listing `Story context` and the help text as missing in every locale.

- [ ] **Step 3: Add the translations**

Write the scratchpad file `toggle_keys.json`:

```json
{
  "Story context": {
    "es": "Contexto de la historia",
    "fr": "Contexte de l'histoire",
    "ja": "ストーリーの文脈",
    "ru": "Контекст сюжета",
    "zh-CN": "故事背景",
    "zh-HK": "故事背景"
  },
  "Build a story context of the whole video (synopsis, characters, scenes, glossary) before translating, and give each part of the translation the context it needs. With Pause before translation on, you can edit `output/log/story_context.json` first": {
    "es": "Crea un contexto de la historia de todo el vídeo (sinopsis, personajes, escenas, glosario) antes de traducir y da a cada parte de la traducción el contexto que necesita. Con Pausar antes de traducir activado, puede editar antes `output/log/story_context.json`",
    "fr": "Construit un contexte de l'histoire de toute la vidéo (synopsis, personnages, scènes, glossaire) avant la traduction, et donne à chaque partie de la traduction le contexte dont elle a besoin. Avec Pause avant la traduction activée, vous pouvez d'abord modifier `output/log/story_context.json`",
    "ja": "翻訳の前に動画全体のストーリーの文脈（あらすじ、登場人物、シーン、用語集）を作成し、翻訳の各部分に必要な文脈を渡します。「翻訳前に一時停止」をオンにすると、先に `output/log/story_context.json` を編集できます",
    "ru": "Перед переводом составляет контекст сюжета всего видео (синопсис, персонажи, сцены, глоссарий) и передаёт каждой части перевода нужный ей контекст. Если включена «Пауза перед переводом», можно сначала отредактировать `output/log/story_context.json`",
    "zh-CN": "翻译前先为整个视频生成故事背景（梗概、人物、场景、术语表），并为每段翻译提供所需的背景。开启“翻译前暂停”后，可以先编辑 `output/log/story_context.json`",
    "zh-HK": "翻譯前先為整個影片生成故事背景（梗概、人物、場景、術語表），並為每段翻譯提供所需的背景。開啟「翻譯前暫停」後，可以先編輯 `output/log/story_context.json`"
  }
}
```

Run: `.venv/Scripts/python C:/Users/TUF/AppData/Local/Temp/claude/D--Projects-VideoLingo/3f783b77-e332-41ac-803b-4d8e73491e75/scratchpad/add_ui_keys.py C:/Users/TUF/AppData/Local/Temp/claude/D--Projects-VideoLingo/3f783b77-e332-41ac-803b-4d8e73491e75/scratchpad/toggle_keys.json` (the script from Task 6, Step 4).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_ui_translations.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/st_utils/sidebar_setting.py translations/
git commit -m "feat(story-context): add the Story context toggle to the sidebar" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Full check and hand-over for the manual test

**Files:** none.

- [ ] **Step 1: Run the whole suite**

Run: `.venv/Scripts/python -m pytest -q tests`
Expected: everything passes except the failures recorded in Task 0 (and tests skipped for missing GPU or credentials). Compare with the Task 0 list; any new failure is a bug in this branch.

- [ ] **Step 2: Check the branch**

Run: `git log --oneline main..HEAD` and `git status --short`
Expected: the spec, plan and eight feature commits; status shows only ` M config.yaml` (the user's own changes) and `?? cookies.txt`. Nothing pushed: `git status -sb` shows no upstream for `feature/story-context`.

- [ ] **Step 3: Start the app for the user**

Run (background): `.venv/Scripts/python -m streamlit run st.py`
Confirm the sidebar shows "Story context" above "Pause before translation", and that switching it on writes `story_context: true` into `config.yaml`.

- [ ] **Step 4: Hand over the manual acceptance test**

Tell the user, for a French episode that has official English subtitles:
1. Story context off: process the episode, keep `output/trans.srt`, archive.
2. Story context on and Pause before translation on: process the same episode; at the pause, read `output/log/story_context.json` (characters, unnamed ones, scenes), optionally fix a name, press Resume.
3. Compare both `trans.srt` files with the official subtitles: names, pronouns, who is "you", and consistency of terms.
