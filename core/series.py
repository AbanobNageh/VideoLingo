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
    episodes = data.get("episodes", [])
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
