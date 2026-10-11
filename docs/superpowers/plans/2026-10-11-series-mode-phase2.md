# Series Mode (Phase 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Translate the episodes of a series in order with one shared story bible, so names, terms and characters carry from episode to episode.

**Architecture:** A new module `core/series.py` keeps each series in `series/<name>/` (episode list, `bible.json`, snapshots, the episodes' media and archived output) and builds one `TaskRunner` plan per episode: prepare (media into `output/`, series languages, bible snapshot) → the existing subtitle steps → finish (episode joins the bible, `output/` archived into the episode folder). While an episode is in `output/`, the marker `output/series_episode.json` makes the bible step start from the series bible. A new Streamlit page `core/st_utils/series_section.py` is reached through a Single video | Series switch.

**Tech Stack:** Python 3.12, pytest, Streamlit 1.65 (`streamlit.testing.v1.AppTest`), the phase 1 story context module.

**Spec:** `docs/superpowers/specs/2026-10-10-story-context-and-series-design.md`, section 4 (phase 1 is merged).

## Global Constraints

- Never `git push`. Work on the branch `feature/series-mode`; merge into local `main` only when the user asks.
- Never stage the user's local `config.yaml` changes (API keys) or `cookies.txt`. Never run `git add -A`, `git add .`, `git add config.yaml` or `git commit -a`.
- Tests never touch the real `output/`, `history/` or `series/` of the repository: they `monkeypatch.chdir(tmp_path)` or patch `series.SERIES_ROOT`, `series.OUTPUT` and `series.EPISODE_MARKER` to `tmp_path`.
- Every new UI string exists in all 7 catalogs `translations/{en,es,fr,ja,ru,zh-CN,zh-HK}.json`; `t()` is only called with string literals (`tests/test_ui_translations.py`).
- Step labels stay translation keys; the episode number is shown next to the translated label, never inside it.
- Series data (media, archives) is never committed: `/series/` goes into `.gitignore`.
- With no series episode in `output/`, single-video behaviour and its prompts stay unchanged.
- Run tests with `.venv/Scripts/python -m pytest` from the repo root. The 9 failures listed in the phase 1 baseline (`test_backlog_fixes` ×2, `test_dependencies` ×2, `test_language_support` ×4, `test_runtime_compatibility` ×1) are pre-existing.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

- "Run next" while `output/` holds another series' episode or a single video: refused with a clear message, nothing in `output/` overwritten (Task 3, `test_an_episode_does_not_replace_another_video_in_output`).
- The user edits `bible.json` between episodes: the next new episode starts from the edited bible (Task 3, `test_edits_to_the_series_bible_reach_the_next_episode`).
- Episode numbers with gaps after renumbering (1, 3, 9): order and the "earlier episodes done" rule use the numbers, not list positions (Task 1, `test_pending_episodes_are_those_not_done_in_number_order`; Task 3, `test_an_episode_waits_for_the_episodes_before_it`).
- A failed or stopped episode run again: it resumes from the files already in `output/` instead of refusing or re-copying (Task 3, `test_a_failed_episode_resumes_with_its_files_in_output`; Task 4, `test_stopping_an_episode_marks_it_failed`).
- A character met in episode 1 still carries `first_episode: 1` after episode 2, and a new one gets 2 (Task 3, `test_a_later_episode_keeps_first_episode_and_adds_new_characters`).

---

## File Structure

- Create `core/series.py`: series storage, episode lifecycle, episode plans.
- Create `core/st_utils/series_section.py`: the Series page.
- Modify `core/story_context.py`, `core/prompts.py`: the bible step can start from a series bible and see earlier episodes.
- Modify `core/_4_1_summarize.py`: an episode in `output/` always gets a bible built on the series.
- Modify `core/utils/onekeycleanup.py`: `cleanup(video_dir=...)` archives into a given folder.
- Modify `st.py`: the mode switch; single-video mode points at an episode in `output/`.
- Modify `.gitignore`, `translations/*.json`, `tests/test_ui_translations.py`.
- Create `tests/test_series.py`; extend `tests/test_story_context.py`.

---

### Task 1: Series storage

**Files:**
- Create: `core/series.py`
- Modify: `.gitignore` (after the line `/history/`)
- Test: `tests/test_series.py`

**Interfaces:**
- Produces (in `core.series`):
  - `SERIES_ROOT = "series"`, `STATUSES = ("pending", "running", "done", "failed")`
  - `class SeriesError(ValueError)`
  - `series_dir(name: str) -> Path`, `episode_dir(path, number: int) -> Path` (`<path>/episodes/E01`)
  - `list_series() -> list[str]` (folder names)
  - `create_series(name: str, source_language: str, target_language: str) -> Path`
  - `load_series(path) -> dict` / `save_series(path, data) -> None`; `data = {"name", "source_language", "target_language", "episodes": [{"number": int, "file": str, "status": str}]}`
  - `empty_series_bible() -> dict` (`story_context.empty_bible()` plus `"episodes": []`)
  - `read_series_bible(path) -> dict` (raises `story_context.BibleError`), `write_series_bible(path, bible) -> None`
  - `add_episode(path, filename: str, content: bytes) -> int`, `add_episode_from_url(path, url: str) -> int`
  - `renumber_episode(path, old: int, new: int) -> None`, `set_status(path, number: int, status: str) -> None`
  - `pending_episodes(data: dict) -> list[int]` (not done, by number)

- [ ] **Step 1: Write the failing tests**

Create `tests/test_series.py`:

```python
"""Series mode: the episodes of one series share a story bible.

Spec: docs/superpowers/specs/2026-10-10-story-context-and-series-design.md, section 4
"""
import json
import os
from pathlib import Path

import pytest

from core import series
from core import story_context as sc

CONFIG = """target_language: 'English'
whisper:
  language: 'auto'
allowed_video_formats: ['mp4', 'mkv']
allowed_audio_formats: ['mp3', 'wav']
ytb_resolution: '1080'
"""


@pytest.fixture
def workdir(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    Path("config.yaml").write_text(CONFIG, encoding="utf-8")
    return tmp_path


def _series_with_episodes(*names):
    path = series.create_series("Lupin", "fr", "English")
    for name in names:
        series.add_episode(path, name, b"media " + name.encode())
    return path


# ------------------------------------------------------------------
# Storage
# ------------------------------------------------------------------

def test_a_new_series_has_its_languages_no_episodes_and_an_empty_bible(workdir):
    path = series.create_series("Lupin: Part 1", "fr", "English")
    assert path == Path("series/Lupin Part 1")
    assert series.load_series(path) == {"name": "Lupin: Part 1", "source_language": "fr",
                                        "target_language": "English", "episodes": []}
    assert series.read_series_bible(path / "bible.json") == {**sc.empty_bible(), "episodes": []}
    assert series.list_series() == ["Lupin Part 1"]


@pytest.mark.parametrize("name,target", [("", "English"), ("  ", "English"), ("Lupin", " ")])
def test_a_series_needs_a_name_and_a_target_language(workdir, name, target):
    with pytest.raises(series.SeriesError):
        series.create_series(name, "fr", target)


def test_a_series_name_is_used_once(workdir):
    series.create_series("Lupin", "fr", "English")
    with pytest.raises(series.SeriesError, match="exists"):
        series.create_series("Lupin", "fr", "English")


def test_episodes_are_numbered_in_order_and_stored_with_the_series(workdir):
    path = series.create_series("Lupin", "fr", "English")
    assert series.add_episode(path, "E01 pilot.mkv", b"one") == 1
    assert series.add_episode(path, "E02.mkv", b"two") == 2
    assert (path / "episodes/E01/source/E01 pilot.mkv").read_bytes() == b"one"
    assert series.load_series(path)["episodes"] == [
        {"number": 1, "file": "E01 pilot.mkv", "status": "pending"},
        {"number": 2, "file": "E02.mkv", "status": "pending"}]


def test_a_pending_episode_can_be_renumbered(workdir):
    path = _series_with_episodes("a.mkv", "b.mkv")
    series.renumber_episode(path, 2, 5)
    assert [(e["number"], e["file"]) for e in series.load_series(path)["episodes"]] == [(1, "a.mkv"), (5, "b.mkv")]
    assert (path / "episodes/E05/source/b.mkv").exists() and not (path / "episodes/E02").exists()
    assert series.add_episode(path, "c.mkv", b"c") == 6


@pytest.mark.parametrize("old,new", [(1, 2), (2, 0), (3, 4)])
def test_renumbering_refuses_taken_invalid_or_unknown_numbers(workdir, old, new):
    path = _series_with_episodes("a.mkv", "b.mkv")
    with pytest.raises(series.SeriesError):
        series.renumber_episode(path, old, new)


def test_a_done_episode_keeps_its_number(workdir):
    path = _series_with_episodes("a.mkv")
    series.set_status(path, 1, "done")
    with pytest.raises(series.SeriesError, match="pending"):
        series.renumber_episode(path, 1, 3)


def test_pending_episodes_are_those_not_done_in_number_order(workdir):
    path = _series_with_episodes("a.mkv", "b.mkv", "c.mkv")
    series.renumber_episode(path, 1, 9)
    series.set_status(path, 2, "done")
    series.set_status(path, 3, "failed")
    assert series.pending_episodes(series.load_series(path)) == [3, 9]


def test_an_episode_can_come_from_a_url(workdir, monkeypatch):
    path = series.create_series("Lupin", "fr", "English")

    def download(url, save_path, resolution):
        Path(save_path, "Episode One.mp4").write_bytes(b"video")
        Path(save_path, "Episode One.jpg").write_bytes(b"thumbnail")

    monkeypatch.setattr(series, "download_video_ytdlp", download)
    assert series.add_episode_from_url(path, "https://example.com/e1") == 1
    assert series.load_series(path)["episodes"][0]["file"] == "Episode One.mp4"


def test_a_failed_download_leaves_no_episode(workdir, monkeypatch):
    path = series.create_series("Lupin", "fr", "English")
    monkeypatch.setattr(series, "download_video_ytdlp", lambda url, save_path, resolution: None)
    with pytest.raises(series.SeriesError, match="No video"):
        series.add_episode_from_url(path, "https://example.com/e1")
    assert series.load_series(path)["episodes"] == [] and not (path / "episodes/E01").exists()


def test_the_series_bible_keeps_episodes_and_first_episode(workdir):
    path = series.create_series("Lupin", "fr", "English")
    bible = {**sc.empty_bible(),
             "characters": [{"id": "c1", "label": "Assane", "name": "Hassan", "tgt_name": "Assane", "first_episode": 1}],
             "episodes": [{"number": 1, "title": "E01", "summary": "The heist."}]}
    series.write_series_bible(path / "bible.json", bible)
    read = series.read_series_bible(path / "bible.json")
    assert read["characters"][0]["first_episode"] == 1 and read["episodes"] == bible["episodes"]


@pytest.mark.parametrize("episodes", [{}, [{"number": "1", "summary": "s"}], [{"number": 1}]])
def test_a_malformed_episode_list_is_rejected(workdir, episodes):
    path = series.create_series("Lupin", "fr", "English")
    (path / "bible.json").write_text(json.dumps({**sc.empty_bible(), "episodes": episodes}), encoding="utf-8")
    with pytest.raises(sc.BibleError):
        series.read_series_bible(path / "bible.json")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_series.py`
Expected: collection error, `ImportError: cannot import name 'series' from 'core'`.

- [ ] **Step 3: Write the implementation**

Create `core/series.py`:

```python
"""Series mode: the episodes of one series are translated with a shared story bible.

A series lives in series/<name>/: series.json (languages, episodes and their
status), bible.json (characters, glossary and episode summaries), snapshots/
and episodes/E01/ (source/ with the media, output/ with the archived run).
Spec: docs/superpowers/specs/2026-10-10-story-context-and-series-design.md, section 4
"""
import json
import shutil
from pathlib import Path

from core import story_context as sc
from core._1_ytdlp import download_video_ytdlp, sanitize_filename
from core.utils import load_key

SERIES_ROOT = "series"
STATUSES = ("pending", "running", "done", "failed")


class SeriesError(ValueError):
    """A series action that can not be done; the message says why."""


def series_dir(name):
    return Path(SERIES_ROOT) / sanitize_filename(name.strip())


def episode_dir(path, number):
    return Path(path) / "episodes" / f"E{number:02d}"


def list_series():
    root = Path(SERIES_ROOT)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "series.json").is_file())


def load_series(path):
    return json.loads((Path(path) / "series.json").read_text(encoding="utf-8"))


def save_series(path, data):
    data["episodes"].sort(key=lambda episode: episode["number"])
    (Path(path) / "series.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def empty_series_bible():
    return {**sc.empty_bible(), "episodes": []}


def read_series_bible(path):
    """bible.json of a series, or one of its snapshots; raises BibleError."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    bible = sc.validate_bible(data, 1, 1)
    episodes = data.get("episodes") or []
    if not isinstance(episodes, list):
        raise sc.BibleError("`episodes` must be a list")
    for episode in episodes:
        if not (isinstance(episode, dict) and isinstance(episode.get("number"), int)
                and isinstance(episode.get("summary"), str)):
            raise sc.BibleError(f"Each episode needs a `number` and a `summary`: {episode!r}")
    return {**bible, "scenes": [], "episodes": [{"title": "", **episode} for episode in episodes]}


def write_series_bible(path, bible):
    sc.write_bible(path, bible)


def create_series(name, source_language, target_language):
    if not name or not name.strip():
        raise SeriesError("A series needs a name")
    if not target_language or not target_language.strip():
        raise SeriesError("A series needs a target language")
    path = series_dir(name)
    if path.exists():
        raise SeriesError(f"A series named {path.name!r} already exists")
    (path / "episodes").mkdir(parents=True)
    (path / "snapshots").mkdir()
    save_series(path, {"name": name.strip(), "source_language": source_language,
                       "target_language": target_language.strip(), "episodes": []})
    write_series_bible(path / "bible.json", empty_series_bible())
    return path


def _episode(data, number):
    for episode in data["episodes"]:
        if episode["number"] == number:
            return episode
    raise SeriesError(f"There is no episode {number}")


def _next_number(data):
    return max((episode["number"] for episode in data["episodes"]), default=0) + 1


def add_episode(path, filename, content):
    """Add the media `content` named `filename` as the next episode; returns its number."""
    data = load_series(path)
    number = _next_number(data)
    name = Path(filename).name
    name = sanitize_filename(Path(name).stem) + Path(name).suffix.lower()
    source = episode_dir(path, number) / "source"
    source.mkdir(parents=True)
    (source / name).write_bytes(content)
    data["episodes"].append({"number": number, "file": name, "status": "pending"})
    save_series(path, data)
    return number


def add_episode_from_url(path, url):
    """Download the video at `url` as the next episode; returns its number."""
    data = load_series(path)
    number = _next_number(data)
    source = episode_dir(path, number) / "source"
    source.mkdir(parents=True)
    try:
        download_video_ytdlp(url, save_path=str(source), resolution=load_key("ytb_resolution"))
        formats = {*load_key("allowed_video_formats"), *load_key("allowed_audio_formats")}
        media = sorted(p.name for p in source.iterdir() if p.suffix[1:].lower() in formats)
        if not media:
            raise SeriesError(f"No video was downloaded from {url}")
    except BaseException:
        shutil.rmtree(episode_dir(path, number), ignore_errors=True)
        raise
    data["episodes"].append({"number": number, "file": media[0], "status": "pending"})
    save_series(path, data)
    return number


def renumber_episode(path, old, new):
    data = load_series(path)
    episode = _episode(data, old)
    if episode["status"] != "pending":
        raise SeriesError(f"Only a pending episode can get another number; episode {old} is {episode['status']}")
    if new < 1:
        raise SeriesError("Episode numbers start at 1")
    if any(other["number"] == new for other in data["episodes"]):
        raise SeriesError(f"Episode {new} already exists")
    episode_dir(path, old).rename(episode_dir(path, new))
    episode["number"] = new
    save_series(path, data)


def set_status(path, number, status):
    if status not in STATUSES:
        raise ValueError(f"Unknown episode status: {status}")
    data = load_series(path)
    _episode(data, number)["status"] = status
    save_series(path, data)


def pending_episodes(data):
    """The numbers of the episodes that are not done, in order."""
    return [e["number"] for e in sorted(data["episodes"], key=lambda e: e["number"]) if e["status"] != "done"]
```

In `.gitignore`, after the line `/history/` add:

```
/series/
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_series.py`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/series.py tests/test_series.py .gitignore
git commit -m "feat(series): store series, their episodes and their bible" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: The bible step can start from a series

**Files:**
- Modify: `core/story_context.py` (`build_story_context`, `summarize`)
- Modify: `core/prompts.py` (`get_story_context_prompt`)
- Test: `tests/test_story_context.py`

**Interfaces:**
- Consumes: phase 1 `build_story_context(lines, custom_terms, limit)`, `summarize(custom_terms)`, `get_story_context_prompt(numbered_lines, first, last, bible, custom_terms, next_id)`.
- Produces:
  - `build_story_context(lines, custom_terms, limit, base=None, previously=()) -> dict`: `base` is a (series) bible whose characters and glossary the build starts from; `previously` lists one text per earlier episode.
  - `summarize(custom_terms, base=None, previously=()) -> None`
  - `get_story_context_prompt(numbered_lines, first, last, bible, custom_terms, next_id, previously=()) -> str`: with `previously` empty the prompt is byte-identical to phase 1.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_story_context.py`:

```python
# ------------------------------------------------------------------
# Phase 2: a bible built on a series
# ------------------------------------------------------------------

def test_an_episode_builds_on_the_bible_of_the_series(monkeypatch, languages):
    base = {**make_bible(scenes=[]), "episodes": [{"number": 1, "title": "E01", "summary": "Old."}]}
    calls = fake_gpt(monkeypatch, [{"synopsis": "Episode two.", "characters": [character("c3", "Lucas", "Lucas", "Lucas")],
                                    "scenes": [{"lines": [1, 1], "summary": "Lucas.", "characters": ["c1", "c3"]}],
                                    "glossary": []}])
    bible = sc.build_story_context(["Salut Lucas."], [], 30000, base=base,
                                   previously=["Episode 1 (E01): Marie opens a bakery."])
    assert [c["id"] for c in bible["characters"]] == ["c1", "c2", "c3"]
    assert bible["glossary"] == base["glossary"] and bible["synopsis"] == "Episode two."
    assert "episodes" not in bible and bible["scenes"][0]["characters"] == ["c1", "c3"]
    assert 'starting at "c3"' in calls[0]["prompt"]
    assert "## Earlier episodes" in calls[0]["prompt"] and "Marie opens a bakery." in calls[0]["prompt"]


def test_a_single_video_prompt_has_no_earlier_episodes(languages):
    from core.prompts import get_story_context_prompt
    plain = get_story_context_prompt("1: a", 1, 1, sc.empty_bible(), [], "c1")
    assert "Earlier episodes" not in plain
    assert get_story_context_prompt("1: a", 1, 1, sc.empty_bible(), [], "c1", previously=()) == plain


def test_summarize_passes_the_series_base_on(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    os.makedirs("output/log")
    Path("config.yaml").write_text("story_context: false\n", encoding="utf-8")
    Path("output/log/split_by_meaning.txt").write_text("Salut.\n", encoding="utf-8")
    seen = {}

    def build(lines, custom_terms, limit, base=None, previously=()):
        seen.update(base=base, previously=previously)
        return sc.validate_bible({"synopsis": "s"}, 1, 1)

    monkeypatch.setattr(sc, "build_story_context", build)
    sc.summarize([], base=make_bible(), previously=["x"])
    assert seen["base"]["synopsis"] == "Marie runs a bakery." and seen["previously"] == ["x"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py -k "series or earlier or base_on"`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'base'` and `... 'previously'`.

- [ ] **Step 3: Implement**

In `core/prompts.py`, change the signature line of `get_story_context_prompt` to:

```python
def get_story_context_prompt(numbered_lines, first, last, bible, custom_terms, next_id, previously=()):
```

directly after the line `    example = json.dumps(dict(STORY_CONTEXT_EXAMPLE, scenes=scenes), ensure_ascii=False, indent=2)` add:

```python
    earlier = ""
    if previously:
        earlier = ("## Earlier episodes\nThese lines are an episode of a series. What happened before:\n"
                   + "\n".join(f"- {text}" for text in previously) + "\n\n")
```

and in the f-string replace the line

```
## Characters and glossary known from earlier lines
```

with

```
{earlier}## Characters and glossary known from earlier lines
```

In `core/story_context.py`, change the start of `build_story_context` to:

```python
def build_story_context(lines, custom_terms, limit, base=None, previously=()):
    """The bible of the sentence `lines`, read by the LLM in windows of at most `limit` characters.

    Each window gets the characters and glossary found so far and its reply is
    merged into them; a last call writes the synopsis of the whole video when
    there was more than one window. `base` is the bible of a series whose
    characters and glossary the build starts from; `previously` tells the LLM
    what happened in earlier episodes.
    """
    if not lines:
        raise ValueError("There are no sentences to build the story context from")
    bible, synopses = empty_bible(), []
    if base:
        bible.update(characters=copy.deepcopy(base["characters"]), glossary=copy.deepcopy(base["glossary"]))
```

(the lines after it stay), change its prompt line to:

```python
        prompt = get_story_context_prompt(numbered(lines, first, last), first, last, bible, custom_terms,
                                          next_id(bible), previously)
```

and change `summarize` to:

```python
def summarize(custom_terms, base=None, previously=()):
    """The summary step with story context: the bible, then terminology.json derived from it.

    An existing bible is kept, so the edits of a review survive a retry. `base`
    and `previously` come from the series of an episode (see build_story_context).
    """
    lines = read_lines(_3_2_SPLIT_BY_MEANING)
    if os.path.exists(_4_1_STORY_CONTEXT):
        bible = read_bible(_4_1_STORY_CONTEXT, len(lines))
    else:
        limit = int(load_key_or("story_context_window", DEFAULT_WINDOW))
        bible = build_story_context(lines, custom_terms, limit, base, previously)
        write_bible(_4_1_STORY_CONTEXT, bible)
    save_terminology(bible, custom_terms)
    rprint(f"💾 Story context saved to → `{_4_1_STORY_CONTEXT}`")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_story_context.py`
Expected: all pass (phase 1 tests included, which prove single videos are unchanged).

- [ ] **Step 5: Commit**

```bash
git add core/story_context.py core/prompts.py tests/test_story_context.py
git commit -m "feat(series): build an episode's bible on the series bible" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: An episode's way through `output/`

**Files:**
- Modify: `core/series.py`
- Modify: `core/utils/onekeycleanup.py` (`cleanup`)
- Modify: `core/_4_1_summarize.py` (imports, `get_summary`)
- Test: `tests/test_series.py`

**Interfaces:**
- Consumes: Task 1 storage; Task 2 `summarize(custom_terms, base, previously)`; `story_context.read_lines`, `read_bible`; `core._1_ytdlp.write_input_manifest(media_file, media_type)`, `GENERATED_AUDIO_NAMES`, `GENERATED_VIDEO_NAMES`; `core.utils.update_key`.
- Produces (in `core.series`):
  - `OUTPUT = "output"`, `EPISODE_MARKER = "output/series_episode.json"`
  - `active_episode() -> dict | None` (`{"series": str(resolved path), "episode": int}`)
  - `output_holds_single_video() -> bool`
  - `prepare_episode(path, number) -> None`, `finish_episode(path, number) -> None`
  - `episode_context(marker: dict) -> {"base": dict, "previously": list[str]}`
  - `core.utils.onekeycleanup.cleanup(history_dir="history", video_dir=None)`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_series.py`:

```python
# ------------------------------------------------------------------
# An episode's way through output/
# ------------------------------------------------------------------

def _finish_episode_files(characters, synopsis="Episode summary."):
    """What the subtitle steps leave in output/ for one episode."""
    Path("output/log").mkdir(parents=True, exist_ok=True)
    Path("output/gpt_log").mkdir(exist_ok=True)
    Path("output/log/split_by_meaning.txt").write_text("a\nb\n", encoding="utf-8")
    Path("output/trans.srt").write_text("1\n", encoding="utf-8")
    sc.write_bible("output/log/story_context.json", sc.validate_bible(
        {"synopsis": synopsis, "characters": characters, "scenes": [{"lines": [1, 2], "summary": "x"}]}, 1, 2))


def test_cleanup_can_archive_into_a_given_folder(workdir):
    from core.utils.onekeycleanup import cleanup
    os.makedirs("output/log")
    os.makedirs("output/gpt_log")
    Path("output/a.mp4").write_bytes(b"v")
    Path("output/log/x.txt").write_text("l", encoding="utf-8")
    cleanup(video_dir="archive/E01")
    assert Path("archive/E01/a.mp4").exists() and Path("archive/E01/log/x.txt").exists()
    assert not Path("output").exists()


def test_preparing_an_episode_puts_it_in_output(workdir):
    from core.utils import load_key
    path = _series_with_episodes("E01.mkv")
    series.prepare_episode(path, 1)
    assert Path("output/E01.mkv").read_bytes() == b"media E01.mkv"
    assert json.loads(Path("output/input_manifest.json").read_text(encoding="utf-8")) == {
        "path": "output/E01.mkv", "type": "video"}
    assert series.active_episode() == {"series": str(path.resolve()), "episode": 1}
    assert load_key("whisper.language") == "fr" and load_key("target_language") == "English"
    assert series.load_series(path)["episodes"][0]["status"] == "running"
    assert series.read_series_bible(path / "snapshots/E01_before.json") == series.empty_series_bible()


def test_an_episode_waits_for_the_episodes_before_it(workdir):
    path = _series_with_episodes("a.mkv", "b.mkv")
    with pytest.raises(series.SeriesError, match="1"):
        series.prepare_episode(path, 2)
    assert not Path("output").exists()


def test_an_episode_does_not_replace_another_video_in_output(workdir):
    path = _series_with_episodes("a.mkv")
    os.makedirs("output")
    Path("output/other.mp4").write_bytes(b"x")
    with pytest.raises(series.SeriesError, match="output"):
        series.prepare_episode(path, 1)
    assert series.output_holds_single_video() and Path("output/other.mp4").read_bytes() == b"x"
    assert series.load_series(path)["episodes"][0]["status"] == "pending"


def test_a_failed_episode_resumes_with_its_files_in_output(workdir):
    path = _series_with_episodes("a.mkv")
    series.prepare_episode(path, 1)
    Path("output/log").mkdir()
    Path("output/log/split_by_meaning.txt").write_text("kept", encoding="utf-8")
    series.set_status(path, 1, "failed")
    series.prepare_episode(path, 1)
    assert Path("output/log/split_by_meaning.txt").read_text(encoding="utf-8") == "kept"
    assert not series.output_holds_single_video()


def test_edits_to_the_series_bible_reach_the_next_episode(workdir):
    path = _series_with_episodes("a.mkv")
    edited = {**series.empty_series_bible(),
              "characters": [{"id": "c1", "label": "Assane", "name": "Hassan", "tgt_name": "Assane"}]}
    series.write_series_bible(path / "bible.json", edited)
    series.prepare_episode(path, 1)
    context = series.episode_context(series.active_episode())
    assert context["base"]["characters"][0]["tgt_name"] == "Assane" and context["previously"] == []


def test_a_finished_episode_joins_the_bible_and_is_archived(workdir):
    path = _series_with_episodes("E01.mkv")
    series.prepare_episode(path, 1)
    _finish_episode_files([{"id": "c1", "label": "Assane", "name": "Hassan", "tgt_name": "Assane"}], "The heist.")
    series.finish_episode(path, 1)
    bible = series.read_series_bible(path / "bible.json")
    assert bible["characters"][0]["first_episode"] == 1 and bible["scenes"] == []
    assert bible["episodes"] == [{"number": 1, "title": "E01", "summary": "The heist."}]
    assert series.read_series_bible(path / "snapshots/E01.json") == bible
    assert (path / "episodes/E01/output/trans.srt").exists()
    assert (path / "episodes/E01/output/log/story_context.json").exists()
    assert not Path("output").exists() and series.active_episode() is None
    assert series.load_series(path)["episodes"][0]["status"] == "done"


def test_a_later_episode_keeps_first_episode_and_adds_new_characters(workdir):
    path = _series_with_episodes("E01.mkv", "E02.mkv")
    series.prepare_episode(path, 1)
    _finish_episode_files([{"id": "c1", "label": "Assane", "name": "Hassan", "tgt_name": "Assane"}], "One.")
    series.finish_episode(path, 1)
    series.prepare_episode(path, 2)
    context = series.episode_context(series.active_episode())
    assert context["previously"] == ["Episode 1 (E01): One."]
    _finish_episode_files([context["base"]["characters"][0],
                           {"id": "c2", "label": "Guédira", "name": "Guédira", "tgt_name": "Guédira"}], "Two.")
    series.finish_episode(path, 2)
    bible = series.read_series_bible(path / "bible.json")
    assert [(c["id"], c["first_episode"]) for c in bible["characters"]] == [("c1", 1), ("c2", 2)]
    assert [e["number"] for e in bible["episodes"]] == [1, 2]


def test_rerunning_the_latest_episode_replaces_its_contribution(workdir):
    path = _series_with_episodes("E01.mkv")
    series.prepare_episode(path, 1)
    _finish_episode_files([{"id": "c1", "label": "A", "name": "A", "tgt_name": "A"}], "First try.")
    series.finish_episode(path, 1)
    series.prepare_episode(path, 1)
    assert series.episode_context(series.active_episode())["base"] == series.empty_series_bible()
    _finish_episode_files([{"id": "c1", "label": "B", "name": "B", "tgt_name": "B"}], "Second try.")
    series.finish_episode(path, 1)
    bible = series.read_series_bible(path / "bible.json")
    assert [c["name"] for c in bible["characters"]] == ["B"] and bible["episodes"][0]["summary"] == "Second try."


def test_rerunning_an_earlier_episode_leaves_the_bible(workdir):
    path = _series_with_episodes("E01.mkv", "E02.mkv")
    for n in (1, 2):
        series.prepare_episode(path, n)
        _finish_episode_files([{"id": f"c{n}", "label": f"P{n}", "name": f"P{n}", "tgt_name": f"P{n}"}], f"Ep {n}.")
        series.finish_episode(path, n)
    before = (path / "bible.json").read_text(encoding="utf-8")
    series.prepare_episode(path, 1)
    assert series.episode_context(series.active_episode())["base"]["characters"] == []
    _finish_episode_files([{"id": "c9", "label": "X", "name": "X", "tgt_name": "X"}], "Again.")
    series.finish_episode(path, 1)
    assert (path / "bible.json").read_text(encoding="utf-8") == before
    assert series.load_series(path)["episodes"][0]["status"] == "done"


def test_an_episode_always_gets_a_bible_built_on_the_series(workdir, monkeypatch):
    import core._4_1_summarize as summarize
    path = _series_with_episodes("E01.mkv")
    series.prepare_episode(path, 1)
    Path("output/log").mkdir()
    monkeypatch.setattr(summarize, "load_custom_terms", lambda: {"terms": []})
    seen = {}
    monkeypatch.setattr(summarize, "summarize_story_context",
                        lambda terms, base=None, previously=(): seen.update(base=base, previously=previously))
    summarize.get_summary()  # story_context is not in config.yaml: off for single videos
    assert seen == {"base": series.empty_series_bible(), "previously": []}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_series.py`
Expected: the new tests FAIL with `TypeError: cleanup() got an unexpected keyword argument 'video_dir'` and `AttributeError: module 'core.series' has no attribute 'prepare_episode'` (and `active_episode`, `episode_context`); Task 1 tests still pass.

- [ ] **Step 3: Archive into a given folder**

In `core/utils/onekeycleanup.py`, replace everything from the line `def cleanup(history_dir="history"):` down to and including the line `    video_history_dir = os.path.join(history_dir, video_name)` (today: the `def` line, the media-name lines, a blank line, `# Create required folders`, `os.makedirs(history_dir, exist_ok=True)` and that line) with:

```python
def cleanup(history_dir="history", video_dir=None):
    """Move output/ into history_dir/<name of the input>, or into video_dir when it is given."""
    if video_dir is None:
        # Get input media file name
        media_file, _ = find_media_file()
        video_name = os.path.splitext(os.path.basename(media_file))[0]
        video_name = sanitize_filename(video_name)
        os.makedirs(history_dir, exist_ok=True)
        video_dir = os.path.join(history_dir, video_name)
    video_history_dir = video_dir
```

The rest of the function, from `log_dir = os.path.join(video_history_dir, "log")` on, stays.

- [ ] **Step 4: Prepare and finish episodes**

In `core/series.py`, extend the imports to:

```python
import json
import shutil
from pathlib import Path

from core import story_context as sc
from core._1_ytdlp import (GENERATED_AUDIO_NAMES, GENERATED_VIDEO_NAMES, download_video_ytdlp,
                           sanitize_filename, write_input_manifest)
from core.utils import load_key, update_key
from core.utils.models import _3_2_SPLIT_BY_MEANING, _4_1_STORY_CONTEXT
from core.utils.onekeycleanup import cleanup
```

below `STATUSES` add:

```python
OUTPUT = "output"
EPISODE_MARKER = "output/series_episode.json"  # which series episode output/ holds
```

and append:

```python
def active_episode():
    """{"series": path, "episode": number} of the series episode in output/, or None."""
    try:
        marker = json.loads(Path(EPISODE_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return marker if isinstance(marker, dict) and {"series", "episode"} <= marker.keys() else None


def output_holds_single_video():
    output = Path(OUTPUT)
    return output.is_dir() and any(output.iterdir()) and active_episode() is None


def _before(path, number):
    """The bible an episode starts from, saved when it runs for the first time."""
    return Path(path) / "snapshots" / f"E{number:02d}_before.json"


def prepare_episode(path, number):
    """First step of an episode: its media in output/, the series languages, the bible it starts from.

    An episode already in output/ (a failed or stopped run) is resumed from the
    files there.
    """
    path = Path(path)
    data = load_series(path)
    episode = _episode(data, number)
    waiting = [e["number"] for e in data["episodes"] if e["number"] < number and e["status"] != "done"]
    if waiting:
        raise SeriesError(f"Episode {number} runs after episodes {', '.join(map(str, waiting))} are done")
    marker = {"series": str(path.resolve()), "episode": number}
    if active_episode() != marker:
        output = Path(OUTPUT)
        if output.is_dir() and any(output.iterdir()):
            raise SeriesError("output/ holds another video or episode; archive it before running this episode")
        output.mkdir(exist_ok=True)
        name = episode["file"]
        if name.lower() in GENERATED_AUDIO_NAMES | GENERATED_VIDEO_NAMES:
            name = "input_" + name
        target = output / name
        shutil.copy2(episode_dir(path, number) / "source" / episode["file"], target)
        kind = "video" if target.suffix[1:].lower() in load_key("allowed_video_formats") else "audio"
        write_input_manifest(str(target), kind)
        Path(EPISODE_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    update_key("whisper.language", data["source_language"])
    update_key("target_language", data["target_language"])
    before = _before(path, number)
    if not before.exists():
        shutil.copyfile(path / "bible.json", before)
    set_status(path, number, "running")


def episode_context(marker):
    """What the bible step of the episode in output/ starts from: the bible before it, earlier episodes."""
    path, number = Path(marker["series"]), marker["episode"]
    base = read_series_bible(_before(path, number))
    previously = [f"Episode {e['number']} ({e['title']}): {e['summary']}"
                  for e in base["episodes"] if e["number"] < number]
    return {"base": base, "previously": previously}


def finish_episode(path, number):
    """Last step of an episode: it joins the bible, and output/ goes into its folder.

    Only the latest episode changes bible.json: re-running an earlier one leaves
    the bible of the later episodes as it is.
    """
    path = Path(path)
    data = load_series(path)
    episode = _episode(data, number)
    lines = sc.read_lines(_3_2_SPLIT_BY_MEANING)
    context = sc.read_bible(_4_1_STORY_CONTEXT, len(lines))
    if not any(e["status"] == "done" and e["number"] > number for e in data["episodes"]):
        before = read_series_bible(_before(path, number))
        known = {c["id"] for c in before["characters"]}
        characters = [c if c["id"] in known else {**c, "first_episode": number} for c in context["characters"]]
        summary = {"number": number, "title": Path(episode["file"]).stem, "summary": context["synopsis"]}
        episodes = sorted([e for e in before["episodes"] if e["number"] != number] + [summary],
                          key=lambda e: e["number"])
        bible = {**before, "characters": characters, "glossary": context["glossary"], "episodes": episodes}
        write_series_bible(path / "bible.json", bible)
        write_series_bible(path / "snapshots" / f"E{number:02d}.json", bible)
    cleanup(video_dir=str(episode_dir(path, number) / "output"))
    set_status(path, number, "done")
```

- [ ] **Step 5: The bible step of an episode**

In `core/_4_1_summarize.py`, after `from core.story_context import summarize as summarize_story_context` add:

```python
from core.series import active_episode, episode_context
```

and in `get_summary` replace

```python
    if load_key_or("story_context", False):
        summarize_story_context(custom_terms_json["terms"])
        return
```

with

```python
    episode = active_episode()  # a series episode always gets a bible built on its series
    if episode or load_key_or("story_context", False):
        summarize_story_context(custom_terms_json["terms"], **(episode_context(episode) if episode else {}))
        return
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_series.py tests/test_story_context.py tests/test_backlog_fixes.py`
Expected: all pass except the 2 pre-existing `test_backlog_fixes` failures.

- [ ] **Step 7: Commit**

```bash
git add core/series.py core/utils/onekeycleanup.py core/_4_1_summarize.py tests/test_series.py
git commit -m "feat(series): prepare and finish an episode around the subtitle steps" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Episode plans

**Files:**
- Modify: `core/series.py`
- Modify: `translations/*.json` (2 keys), `tests/test_ui_translations.py`
- Test: `tests/test_series.py`

**Interfaces:**
- Consumes: `core.pipeline.get_steps(stage)`; `prepare_episode`, `finish_episode`, `set_status` (Tasks 1, 3).
- Produces: `series.PREPARE_LABEL`, `series.FINISH_LABEL` (translation keys); `series.episode_steps(path, numbers: list[int]) -> list[tuple[str, Callable]]`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_series.py`:

```python
# ------------------------------------------------------------------
# Episode plans
# ------------------------------------------------------------------

def _run(steps):
    from core.task_runner import TaskRunner
    runner = TaskRunner()
    runner.start(steps)
    runner._thread.join(5)
    return runner


def test_all_pending_episodes_run_in_order_with_the_subtitle_steps(workdir, monkeypatch):
    import core.pipeline as pipeline
    path = _series_with_episodes("a.mkv", "b.mkv")
    calls = []
    monkeypatch.setattr(pipeline, "get_steps", lambda stage: [("Translate", lambda: calls.append("translate"))])
    monkeypatch.setattr(series, "prepare_episode", lambda p, n: calls.append(f"prepare {n}"))
    monkeypatch.setattr(series, "finish_episode", lambda p, n: calls.append(f"finish {n}"))
    steps = series.episode_steps(path, [1, 2])
    assert [label for label, _ in steps] == [series.PREPARE_LABEL, "Translate", series.FINISH_LABEL] * 2
    assert _run(steps).state == "completed"
    assert calls == ["prepare 1", "translate", "finish 1", "prepare 2", "translate", "finish 2"]


def test_a_failing_episode_is_marked_failed_and_stops_the_run(workdir, monkeypatch):
    import core.pipeline as pipeline
    path = _series_with_episodes("a.mkv", "b.mkv")

    def translate():
        raise RuntimeError("API down")

    monkeypatch.setattr(pipeline, "get_steps", lambda stage: [("Translate", translate)])
    monkeypatch.setattr(series, "prepare_episode", lambda p, n: series.set_status(p, n, "running"))
    finished = []
    monkeypatch.setattr(series, "finish_episode", lambda p, n: finished.append(n))
    runner = _run(series.episode_steps(path, [1, 2]))
    assert runner.state == "error" and "API down" in runner.error_msg and finished == []
    assert [e["status"] for e in series.load_series(path)["episodes"]] == ["failed", "pending"]


def test_stopping_an_episode_marks_it_failed(workdir, monkeypatch):
    import core.pipeline as pipeline
    from core.task_runner import StopTask
    path = _series_with_episodes("a.mkv")

    def translate():
        raise StopTask()

    monkeypatch.setattr(pipeline, "get_steps", lambda stage: [("Translate", translate)])
    monkeypatch.setattr(series, "prepare_episode", lambda p, n: series.set_status(p, n, "running"))
    monkeypatch.setattr(series, "finish_episode", lambda p, n: None)
    assert _run(series.episode_steps(path, [1])).state == "stopped"
    assert series.load_series(path)["episodes"][0]["status"] == "failed"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_series.py -k "pending_episodes_run or failing or stopping"`
Expected: FAIL with `AttributeError: module 'core.series' has no attribute 'episode_steps'`.

- [ ] **Step 3: Implement**

In `core/series.py`, add `from functools import partial` to the imports (after `import json`), below `EPISODE_MARKER` add:

```python
# Step labels of an episode plan; they are translation keys
PREPARE_LABEL = "Prepare the episode"
FINISH_LABEL = "Add the episode to the series"
```

and append:

```python
def _guarded(path, number, step):
    """Run one step of an episode; a failed or stopped step marks the episode failed."""
    try:
        step()
    except BaseException:
        set_status(path, number, "failed")
        raise


def episode_steps(path, numbers):
    """One TaskRunner plan for the episodes `numbers`, in that order: prepare, subtitles, finish."""
    from core.pipeline import get_steps
    steps = []
    for number in numbers:
        plan = [(PREPARE_LABEL, partial(prepare_episode, path, number)), *get_steps("subtitles"),
                (FINISH_LABEL, partial(finish_episode, path, number))]
        steps += [(label, partial(_guarded, path, number, step)) for label, step in plan]
    return steps
```

- [ ] **Step 4: Translations of the two labels**

Write the scratchpad script `add_ui_keys_new.py` (it never overwrites a key that already exists):

```python
"""Add UI keys to every catalog in translations/ unless they exist; argv[1] is a JSON file {key: {locale: text}}."""
import json
import sys

entries = json.load(open(sys.argv[1], encoding="utf-8"))
for locale in ("en", "es", "fr", "ja", "ru", "zh-CN", "zh-HK"):
    path = f"translations/{locale}.json"
    with open(path, encoding="utf-8") as f:
        catalog = json.load(f)
    for key, texts in entries.items():
        catalog.setdefault(key, key if locale == "en" else texts[locale])
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(catalog, ensure_ascii=False, indent=4) + "\n")
```

and the scratchpad file `series_step_keys.json`:

```json
{
  "Prepare the episode": {"es": "Preparar el episodio", "fr": "Préparer l'épisode", "ja": "エピソードを準備", "ru": "Подготовка серии", "zh-CN": "准备分集", "zh-HK": "準備分集"},
  "Add the episode to the series": {"es": "Añadir el episodio a la serie", "fr": "Ajouter l'épisode à la série", "ja": "エピソードをシリーズに追加", "ru": "Добавление серии в сериал", "zh-CN": "将分集加入剧集", "zh-HK": "將分集加入劇集"}
}
```

Run: `.venv/Scripts/python C:/Users/TUF/AppData/Local/Temp/claude/D--Projects-VideoLingo/3f783b77-e332-41ac-803b-4d8e73491e75/scratchpad/add_ui_keys_new.py C:/Users/TUF/AppData/Local/Temp/claude/D--Projects-VideoLingo/3f783b77-e332-41ac-803b-4d8e73491e75/scratchpad/series_step_keys.json`

In `tests/test_ui_translations.py`, add the import `from core.series import FINISH_LABEL, PREPARE_LABEL` below the `core.pipeline` import, and in `_pipeline_labels` after the `labels = {...}` statement add:

```python
    labels |= {PREPARE_LABEL, FINISH_LABEL}
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_series.py tests/test_ui_translations.py`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add core/series.py translations/ tests/test_series.py tests/test_ui_translations.py
git commit -m "feat(series): run episodes in order as one task" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: The Series page

**Files:**
- Create: `core/st_utils/series_section.py`
- Modify: `st.py` (imports, `main`)
- Modify: `translations/*.json` (36 keys)
- Test: `tests/test_series.py`

**Interfaces:**
- Consumes: everything in `core.series`; `st.py` `_get_runner(key)` and `_task_control_panel(runner_key)`; `core.st_utils.sidebar_setting.recognition_languages(configured)`; `core.utils.onekeycleanup.cleanup()`.
- Produces: `series_section.series_page(runner, control_panel) -> None`; in `st.py` the radio with key `"mode"` (values `"single"`, `"series"`); widget keys `"series_name"`, `"series_run_next"`, `"series_run_all"`, `"series_rerun"`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_series.py`:

```python
# ------------------------------------------------------------------
# The Series page
# ------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def series_in_tmp(monkeypatch, tmp_path):
    monkeypatch.setattr(series, "SERIES_ROOT", str(tmp_path / "series"))
    monkeypatch.setattr(series, "OUTPUT", str(tmp_path / "output"))
    monkeypatch.setattr(series, "EPISODE_MARKER", str(tmp_path / "output" / "series_episode.json"))
    return tmp_path


def test_the_series_page_shows_a_series_and_its_run_buttons(series_in_tmp):
    from streamlit.testing.v1 import AppTest
    path = series.create_series("Lupin", "fr", "English")
    series.add_episode(path, "E01.mkv", b"x")
    app = AppTest.from_file(ROOT / "st.py", default_timeout=60).run()
    app = app.radio(key="mode").set_value("series").run()
    assert not app.exception
    assert app.selectbox(key="series_name").value == "Lupin"
    assert not app.button(key="series_run_next").disabled


def test_a_finished_episode_can_be_run_again_from_the_page(series_in_tmp):
    from streamlit.testing.v1 import AppTest
    path = series.create_series("Lupin", "fr", "English")
    series.add_episode(path, "E01.mkv", b"x")
    series.set_status(path, 1, "done")
    app = AppTest.from_file(ROOT / "st.py", default_timeout=60).run()
    app = app.radio(key="mode").set_value("series").run()
    assert not app.exception
    assert app.button(key="series_run_next").disabled
    assert app.selectbox(key="rerun_number").value == 1


def test_the_series_page_without_series_offers_to_create_one(series_in_tmp):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(ROOT / "st.py", default_timeout=60).run()
    app = app.radio(key="mode").set_value("series").run()
    assert not app.exception
    assert app.text_input(key="new_series_name") is not None


def test_single_video_mode_points_at_a_series_episode_in_output(series_in_tmp):
    from streamlit.testing.v1 import AppTest
    path = series.create_series("Lupin", "fr", "English")
    Path(series.EPISODE_MARKER).parent.mkdir(parents=True)
    Path(series.EPISODE_MARKER).write_text(json.dumps({"series": str(path.resolve()), "episode": 2}), encoding="utf-8")
    app = AppTest.from_file(ROOT / "st.py", default_timeout=60).run()
    assert not app.exception
    assert any("Lupin" in info.value and "2" in info.value for info in app.info)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/Scripts/python -m pytest -q tests/test_series.py -k "page or points_at"`
Expected: FAIL with `KeyError` / `ValueError` from `app.radio(key="mode")` (no such widget), and the last test with an assertion error (no info).

- [ ] **Step 3: The Series page**

Create `core/st_utils/series_section.py`:

```python
"""The Series page: the episodes of one series, translated in order with a shared story bible."""
from pathlib import Path

import streamlit as st

from core import series
from core.st_utils.sidebar_setting import recognition_languages
from core.utils import load_key
from core.utils.onekeycleanup import cleanup
from translations.translations import translate as t


def _new_series_form():
    with st.form("new_series", clear_on_submit=True):
        name = st.text_input(t("Series name"), key="new_series_name")
        langs = recognition_languages(load_key("whisper.language"))
        langs.pop("Auto", None)
        configured = load_key("whisper.language")
        index = list(langs.values()).index(configured) if configured in langs.values() else 0
        source = st.selectbox(t("Recog Lang"), list(langs), index=index)
        target = st.text_input(t("Target Lang"), value=load_key("target_language"))
        if st.form_submit_button(t("Create series")):
            try:
                path = series.create_series(name, langs[source], target)
            except series.SeriesError as e:
                st.error(str(e))
                return
            st.session_state["series_name"] = path.name
            st.rerun()


def _episode_table(data):
    labels = {"pending": t("Pending"), "running": t("Running"), "done": t("Done"), "failed": t("Failed")}
    if not data["episodes"]:
        st.info(t("No episodes yet."))
        return
    st.dataframe([{t("Number"): e["number"], t("File"): e["file"], t("Status"): labels.get(e["status"], e["status"])}
                  for e in data["episodes"]], hide_index=True, width="stretch")


def _add_episodes(path):
    formats = load_key("allowed_video_formats") + load_key("allowed_audio_formats")
    with st.form("add_episodes", clear_on_submit=True):
        files = st.file_uploader(t("Add episodes"), type=formats, accept_multiple_files=True,
                                 help=t("Video or audio files of the episodes, added in the order of their names"))
        url = st.text_input(t("Or a video URL"))
        if st.form_submit_button(t("Add")):
            try:
                for file in sorted(files or [], key=lambda f: f.name):
                    series.add_episode(path, file.name, file.getbuffer())
                if url.strip():
                    series.add_episode_from_url(path, url.strip())
            except Exception as e:
                st.error(str(e))
                return
            st.rerun()


def _renumber(path, data):
    pending = [e["number"] for e in data["episodes"] if e["status"] == "pending"]
    if not pending:
        return
    with st.expander(t("Change the number of a pending episode")):
        c1, c2, c3 = st.columns(3)
        old = c1.selectbox(t("Episode"), pending, key="renumber_old")
        new = c2.number_input(t("New number"), min_value=1, step=1, value=int(old), key="renumber_new")
        if c3.button(t("Change number"), key="renumber_button"):
            try:
                series.renumber_episode(path, old, int(new))
            except series.SeriesError as e:
                st.error(str(e))
                return
            st.rerun()


def _run(path, data, runner, control_panel):
    if runner.is_active or runner.is_done:
        marker = series.active_episode()
        if marker:
            st.caption(f"{t('Episode')} {marker['episode']}")
        control_panel("_series_runner")
        return
    if series.output_holds_single_video():
        st.warning(t("`output/` holds a single video. Archive it before running the series."))
        if st.button(t("Archive it"), key="series_archive_single"):
            cleanup()
            st.rerun()
        return
    pending = series.pending_episodes(data)
    c1, c2 = st.columns(2)
    if c1.button(t("Run next episode"), disabled=not pending, key="series_run_next"):
        runner.start(series.episode_steps(path, pending[:1]))
        st.rerun()
    if c2.button(t("Run all pending episodes"), disabled=not pending, key="series_run_all"):
        runner.start(series.episode_steps(path, pending))
        st.rerun()
    done = [e["number"] for e in data["episodes"] if e["status"] == "done"]
    if done:
        with st.expander(t("Run a finished episode again")):
            number = st.selectbox(t("Episode"), done, key="rerun_number")
            if st.button(t("Run again"), key="series_rerun"):
                runner.start(series.episode_steps(path, [number]))
                st.rerun()


def _bible_view(path):
    bible = series.read_series_bible(path / "bible.json")
    with st.expander(t("Story bible")):
        st.markdown(f"**{t('Characters')}**")
        if bible["characters"]:
            st.dataframe([{t("Name"): c["label"], t("Target name"): c["tgt_name"] or "", t("Role"): c["role"]}
                          for c in bible["characters"]], hide_index=True, width="stretch")
        st.markdown(f"**{t('Episode summaries')}**")
        for e in bible["episodes"]:
            st.markdown(f"**{t('Episode')} {e['number']}**: {e['summary']}")
        st.caption(t("Edit `{path}` to change the bible. Changes are used from the next episode on.")
                   .replace("{path}", str(Path(path) / "bible.json")))


def series_page(runner, control_panel):
    st.header(t("Series"))
    names = series.list_series()
    with st.expander(t("New series"), expanded=not names):
        _new_series_form()
    if not names:
        return
    name = st.selectbox(t("Series"), names, key="series_name")
    path = Path(series.SERIES_ROOT) / name
    data = series.load_series(path)
    st.caption(f"{data['source_language']} → {data['target_language']}")
    _episode_table(data)
    _add_episodes(path)
    _renumber(path, data)
    _run(path, data, runner, control_panel)
    _bible_view(path)
```

- [ ] **Step 4: The mode switch**

In `st.py`, after the line `from core.utils.onekeycleanup import cleanup` add:

```python
from core import series
```

and in `main()` replace

```python
    if download_video_section():
        text_done = text_processing_section()
        from core._1_ytdlp import is_audio_only_input
        if text_done and not is_audio_only_input():
            audio_processing_section()
```

with

```python
    modes = {"single": t("Single video"), "series": t("Series")}
    mode = st.radio(t("Mode"), list(modes), format_func=modes.get, horizontal=True, key="mode")
    if mode == "series":
        from core.st_utils.series_section import series_page
        series_page(_get_runner("_series_runner"), _task_control_panel)
        return
    episode = series.active_episode()
    if episode:
        st.info(t("`output/` holds episode {number} of the series {name}. Switch to Series to continue it.")
                .replace("{number}", str(episode["episode"])).replace("{name}", Path(episode["series"]).name))
        return
    if download_video_section():
        text_done = text_processing_section()
        from core._1_ytdlp import is_audio_only_input
        if text_done and not is_audio_only_input():
            audio_processing_section()
```

`st.py` does not import `Path` yet: add `from pathlib import Path` below `import os, sys, time`.

- [ ] **Step 5: Translations**

Write the scratchpad file `series_ui_keys.json` and run `.venv/Scripts/python C:/Users/TUF/AppData/Local/Temp/claude/D--Projects-VideoLingo/3f783b77-e332-41ac-803b-4d8e73491e75/scratchpad/add_ui_keys_new.py C:/Users/TUF/AppData/Local/Temp/claude/D--Projects-VideoLingo/3f783b77-e332-41ac-803b-4d8e73491e75/scratchpad/series_ui_keys.json` (script from Task 4):

```json
{
  "Mode": {"es": "Modo", "fr": "Mode", "ja": "モード", "ru": "Режим", "zh-CN": "模式", "zh-HK": "模式"},
  "Single video": {"es": "Un solo vídeo", "fr": "Vidéo unique", "ja": "単一の動画", "ru": "Одно видео", "zh-CN": "单个视频", "zh-HK": "單個影片"},
  "Series": {"es": "Serie", "fr": "Série", "ja": "シリーズ", "ru": "Сериал", "zh-CN": "剧集", "zh-HK": "劇集"},
  "New series": {"es": "Nueva serie", "fr": "Nouvelle série", "ja": "新しいシリーズ", "ru": "Новый сериал", "zh-CN": "新建剧集", "zh-HK": "新建劇集"},
  "Series name": {"es": "Nombre de la serie", "fr": "Nom de la série", "ja": "シリーズ名", "ru": "Название сериала", "zh-CN": "剧集名称", "zh-HK": "劇集名稱"},
  "Create series": {"es": "Crear serie", "fr": "Créer la série", "ja": "シリーズを作成", "ru": "Создать сериал", "zh-CN": "创建剧集", "zh-HK": "建立劇集"},
  "Add episodes": {"es": "Añadir episodios", "fr": "Ajouter des épisodes", "ja": "エピソードを追加", "ru": "Добавить серии", "zh-CN": "添加分集", "zh-HK": "新增分集"},
  "Video or audio files of the episodes, added in the order of their names": {"es": "Archivos de vídeo o audio de los episodios, añadidos en el orden de sus nombres", "fr": "Fichiers vidéo ou audio des épisodes, ajoutés dans l'ordre de leurs noms", "ja": "エピソードの動画または音声ファイル。ファイル名の順に追加されます", "ru": "Видео- или аудиофайлы серий, добавляются в порядке их имён", "zh-CN": "各集的视频或音频文件，按文件名顺序添加", "zh-HK": "各集的影片或音訊檔案，按檔案名稱順序新增"},
  "Or a video URL": {"es": "O la URL de un vídeo", "fr": "Ou l'URL d'une vidéo", "ja": "または動画のURL", "ru": "Или ссылка на видео", "zh-CN": "或视频链接", "zh-HK": "或影片連結"},
  "Add": {"es": "Añadir", "fr": "Ajouter", "ja": "追加", "ru": "Добавить", "zh-CN": "添加", "zh-HK": "新增"},
  "No episodes yet.": {"es": "Todavía no hay episodios.", "fr": "Aucun épisode pour l'instant.", "ja": "まだエピソードがありません。", "ru": "Серий пока нет.", "zh-CN": "还没有分集。", "zh-HK": "還沒有分集。"},
  "Number": {"es": "Número", "fr": "Numéro", "ja": "番号", "ru": "Номер", "zh-CN": "编号", "zh-HK": "編號"},
  "File": {"es": "Archivo", "fr": "Fichier", "ja": "ファイル", "ru": "Файл", "zh-CN": "文件", "zh-HK": "檔案"},
  "Status": {"es": "Estado", "fr": "État", "ja": "状態", "ru": "Статус", "zh-CN": "状态", "zh-HK": "狀態"},
  "Pending": {"es": "Pendiente", "fr": "En attente", "ja": "未処理", "ru": "Ожидает", "zh-CN": "待处理", "zh-HK": "待處理"},
  "Running": {"es": "En curso", "fr": "En cours", "ja": "実行中", "ru": "Выполняется", "zh-CN": "运行中", "zh-HK": "執行中"},
  "Done": {"es": "Hecho", "fr": "Terminé", "ja": "完了", "ru": "Готово", "zh-CN": "已完成", "zh-HK": "已完成"},
  "Failed": {"es": "Fallido", "fr": "Échec", "ja": "失敗", "ru": "Ошибка", "zh-CN": "失败", "zh-HK": "失敗"},
  "Change the number of a pending episode": {"es": "Cambiar el número de un episodio pendiente", "fr": "Changer le numéro d'un épisode en attente", "ja": "未処理のエピソードの番号を変更", "ru": "Изменить номер ожидающей серии", "zh-CN": "修改待处理分集的编号", "zh-HK": "修改待處理分集的編號"},
  "Episode": {"es": "Episodio", "fr": "Épisode", "ja": "エピソード", "ru": "Серия", "zh-CN": "分集", "zh-HK": "分集"},
  "New number": {"es": "Nuevo número", "fr": "Nouveau numéro", "ja": "新しい番号", "ru": "Новый номер", "zh-CN": "新编号", "zh-HK": "新編號"},
  "Change number": {"es": "Cambiar número", "fr": "Changer le numéro", "ja": "番号を変更", "ru": "Изменить номер", "zh-CN": "修改编号", "zh-HK": "修改編號"},
  "Run next episode": {"es": "Procesar el siguiente episodio", "fr": "Traiter l'épisode suivant", "ja": "次のエピソードを処理", "ru": "Обработать следующую серию", "zh-CN": "处理下一集", "zh-HK": "處理下一集"},
  "Run a finished episode again": {"es": "Volver a procesar un episodio terminado", "fr": "Retraiter un épisode terminé", "ja": "完了したエピソードを再処理", "ru": "Повторно обработать готовую серию", "zh-CN": "重新处理已完成的分集", "zh-HK": "重新處理已完成的分集"},
  "Run again": {"es": "Volver a procesar", "fr": "Retraiter", "ja": "再処理", "ru": "Обработать снова", "zh-CN": "重新处理", "zh-HK": "重新處理"},
  "Run all pending episodes": {"es": "Procesar todos los episodios pendientes", "fr": "Traiter tous les épisodes en attente", "ja": "未処理のエピソードをすべて処理", "ru": "Обработать все ожидающие серии", "zh-CN": "处理所有待处理分集", "zh-HK": "處理所有待處理分集"},
  "`output/` holds a single video. Archive it before running the series.": {"es": "`output/` contiene un solo vídeo. Archívelo antes de procesar la serie.", "fr": "`output/` contient une vidéo unique. Archivez-la avant de traiter la série.", "ja": "`output/` に単一の動画があります。シリーズを処理する前にアーカイブしてください。", "ru": "В `output/` находится отдельное видео. Заархивируйте его перед обработкой сериала.", "zh-CN": "`output/` 中有一个单独的视频。处理剧集前请先归档。", "zh-HK": "`output/` 中有一個單獨的影片。處理劇集前請先歸檔。"},
  "Archive it": {"es": "Archivarlo", "fr": "L'archiver", "ja": "アーカイブする", "ru": "Заархивировать", "zh-CN": "归档", "zh-HK": "歸檔"},
  "Story bible": {"es": "Biblia de la historia", "fr": "Bible de l'histoire", "ja": "ストーリーバイブル", "ru": "Библия сюжета", "zh-CN": "故事设定集", "zh-HK": "故事設定集"},
  "Characters": {"es": "Personajes", "fr": "Personnages", "ja": "登場人物", "ru": "Персонажи", "zh-CN": "人物", "zh-HK": "人物"},
  "Name": {"es": "Nombre", "fr": "Nom", "ja": "名前", "ru": "Имя", "zh-CN": "名称", "zh-HK": "名稱"},
  "Target name": {"es": "Nombre traducido", "fr": "Nom traduit", "ja": "翻訳後の名前", "ru": "Имя в переводе", "zh-CN": "译名", "zh-HK": "譯名"},
  "Role": {"es": "Papel", "fr": "Rôle", "ja": "役割", "ru": "Роль", "zh-CN": "角色", "zh-HK": "角色"},
  "Episode summaries": {"es": "Resúmenes de los episodios", "fr": "Résumés des épisodes", "ja": "エピソードのあらすじ", "ru": "Краткое содержание серий", "zh-CN": "分集梗概", "zh-HK": "分集梗概"},
  "Edit `{path}` to change the bible. Changes are used from the next episode on.": {"es": "Edite `{path}` para cambiar la biblia. Los cambios se usan a partir del siguiente episodio.", "fr": "Modifiez `{path}` pour changer la bible. Les changements s'appliquent à partir de l'épisode suivant.", "ja": "設定を変更するには `{path}` を編集してください。変更は次のエピソードから使われます。", "ru": "Чтобы изменить библию, отредактируйте `{path}`. Изменения применяются со следующей серии.", "zh-CN": "如需修改设定集，请编辑 `{path}`。修改从下一集开始生效。", "zh-HK": "如需修改設定集，請編輯 `{path}`。修改從下一集開始生效。"},
  "`output/` holds episode {number} of the series {name}. Switch to Series to continue it.": {"es": "`output/` contiene el episodio {number} de la serie {name}. Cambie a Serie para continuarlo.", "fr": "`output/` contient l'épisode {number} de la série {name}. Passez en mode Série pour le poursuivre.", "ja": "`output/` にシリーズ {name} のエピソード {number} があります。続けるにはシリーズに切り替えてください。", "ru": "В `output/` находится серия {number} сериала {name}. Переключитесь на «Сериал», чтобы продолжить.", "zh-CN": "`output/` 中是剧集 {name} 的第 {number} 集。请切换到剧集模式继续。", "zh-HK": "`output/` 中是劇集 {name} 的第 {number} 集。請切換到劇集模式繼續。"}
}
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `.venv/Scripts/python -m pytest -q tests/test_series.py tests/test_ui_translations.py tests/test_dependencies.py -k "series or page or points_at or literal or locale or dynamic or homepage"`
Expected: all pass (`test_homepage` included: single-video mode still renders).

- [ ] **Step 7: Commit**

```bash
git add core/st_utils/series_section.py st.py translations/ tests/test_series.py
git commit -m "feat(series): Series page and the Single video | Series switch" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Full check and hand-over for the series test

**Files:** none.

- [ ] **Step 1: Run the whole suite**

Run: `.venv/Scripts/python -m pytest -q tests -p no:cacheprovider`
Expected: only the 9 pre-existing failures; every `test_series.py` test passes.

- [ ] **Step 2: Check the branch**

Run: `git log --oneline main..HEAD` and `git status --short`
Expected: the plan commit plus five feature commits; status shows only ` M config.yaml` and `?? cookies.txt`; no `series/` folder tracked (`git check-ignore series/x` prints a match).

- [ ] **Step 3: Hand over the manual test**

Tell the user, after restarting the app (the running app keeps old code):
1. Archive what `output/` holds (run 5 of the Lupin test).
2. Switch to **Series**, create "Lupin" (Français → English), add `Lupin.S01E01.mkv` … `E05.mkv` in one upload.
3. Keep **Pause before translation** on; **Run next episode**. At the pause of episode 1, apply the name fixes (Hassan → Assane, Babaka → Babakar, Perena → Perenna, Luce Perena → Luis Perenna), resume.
4. **Run all pending episodes**: episodes 2–5 should need no name fixes; check `series/Lupin/bible.json` and each episode's `trans.srt` against its English subtitles.
