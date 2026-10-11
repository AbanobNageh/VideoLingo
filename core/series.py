"""Series mode: the episodes of one series are translated with a shared story bible.

A series lives in series/<name>/: series.json (languages, episodes and their
status), bible.json (characters, glossary and episode summaries), snapshots/
and episodes/E01/ (source/ with the media, output/ with the archived run).
Spec: docs/superpowers/specs/2026-10-10-story-context-and-series-design.md, section 4
"""
import json
from functools import partial
import re
import shutil
from pathlib import Path

from core import story_context as sc
from core._1_ytdlp import (GENERATED_AUDIO_NAMES, GENERATED_VIDEO_NAMES, download_video_ytdlp,
                           sanitize_filename, write_input_manifest)
from core.utils import load_key, rprint, update_key
from core.utils.models import _3_2_SPLIT_BY_MEANING, _4_1_STORY_CONTEXT
from core.utils.onekeycleanup import cleanup

SERIES_ROOT = "series"
STATUSES = ("pending", "running", "done", "failed")
OUTPUT = "output"
EPISODE_MARKER = "output/series_episode.json"  # which series episode output/ holds

# Step labels of an episode plan; they are translation keys
PREPARE_LABEL = "Prepare the episode"
FINISH_LABEL = "Add the episode to the series"


class SeriesError(ValueError):
    """A series action that can not be done; the message says why."""


class StatusKept(SeriesError):
    """A series error after which the episode keeps its status (it did not run, or it is done)."""


def series_dir(name):
    return Path(SERIES_ROOT) / sanitize_filename(name.strip())


def episode_dir(path, number):
    return Path(path) / "episodes" / f"E{number:02d}"


def natural_key(name):
    """Sort key that compares the numbers in a name as numbers: "Ep 2" before "Ep 10"."""
    return [int(part) if i % 2 else part.casefold() for i, part in enumerate(re.split(r"([0-9]+)", name))]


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
    done = [other["number"] for other in data["episodes"] if other["status"] == "done"]
    if done and new < max(done):
        raise SeriesError(f"Episode {new} would come before episode {max(done)}, which is done: "
                          "an episode joins the bible only after the episodes before it")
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
    data = _readable(load_series, path, path / "series.json")
    bible = _readable(read_series_bible, path / "bible.json")
    episode = _episode(data, number)
    waiting = [e["number"] for e in data["episodes"] if e["number"] < number and e["status"] != "done"]
    if waiting:
        raise StatusKept(f"Episode {number} runs after episodes {', '.join(map(str, waiting))} are done")
    marker = {"series": str(path.resolve()), "episode": number}
    fresh = active_episode() != marker
    output = Path(OUTPUT)
    if fresh and output.is_dir() and any(output.iterdir()):
        raise StatusKept("output/ holds another video or episode; archive it before running this episode")
    # The bible the episode starts from: bible.json as it is now, until its story context is built.
    # An episode that already joined the bible keeps the snapshot from before its first run.
    before = _before(path, number)
    contributed = any(e["number"] == number for e in bible["episodes"])
    if not before.exists() or (not contributed and not Path(_4_1_STORY_CONTEXT).exists()):
        write_series_bible(before, bible)
    if fresh:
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
    set_status(path, number, "running")


def _readable(read, arg, file=None):
    """read(arg), or StatusKept naming the file when it can not be read."""
    try:
        return read(arg)
    except (OSError, ValueError) as e:
        raise StatusKept(f"{file or arg}: {e}") from e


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
    locked = _locked_files()
    if locked:
        raise SeriesError(f"Close these files, then run episode {number} again: {', '.join(locked)}")
    lines = sc.read_lines(_3_2_SPLIT_BY_MEANING)
    context = sc.read_bible(_4_1_STORY_CONTEXT, len(lines))
    if not any(e["status"] == "done" and e["number"] > number for e in data["episodes"]):
        before = read_series_bible(_before(path, number))
        _set_aside_edits(path, number, before)
        known = {c["id"] for c in before["characters"]}
        characters = [c if c["id"] in known else {**c, "first_episode": number} for c in context["characters"]]
        summary = {"number": number, "title": Path(episode["file"]).stem, "summary": context["synopsis"]}
        episodes = sorted([e for e in before["episodes"] if e["number"] != number] + [summary],
                          key=lambda e: e["number"])
        bible = {**before, "characters": characters, "glossary": context["glossary"], "episodes": episodes}
        write_series_bible(path / "bible.json", bible)
        write_series_bible(path / "snapshots" / f"E{number:02d}.json", bible)
    archive = episode_dir(path, number) / "output"
    cleanup(video_dir=str(archive))
    set_status(path, number, "done")
    left = sorted(str(f) for f in Path(OUTPUT).rglob("*") if f.is_file())
    if left:
        raise StatusKept(f"Episode {number} is done, but these files are still in output/: {', '.join(left)}. "
                         f"Move them into {archive}")


def _locked_files():
    """Files in output/ that another program holds open (Excel, a player), so they can not be moved."""
    locked = []
    for file in sorted(Path(OUTPUT).rglob("*")):
        if file.is_file():
            try:
                with open(file, "ab"):
                    pass
            except PermissionError:
                locked.append(str(file))
    return locked


def _set_aside_edits(path, number, before):
    """bible.json edited while the episode ran is about to be replaced: keep a copy and say so."""
    file = path / "bible.json"
    if not file.exists():
        return
    try:
        current = read_series_bible(file)
        if current == before or any(e["number"] == number for e in current["episodes"]):
            return
    except (OSError, ValueError):
        pass
    kept = path / "snapshots" / f"E{number:02d}_replaced.json"
    shutil.copyfile(file, kept)
    rprint(f"[yellow]⚠️ {file} was edited while episode {number} ran. "
           f"It is replaced by the bible of the episode; the edited file is kept as {kept}[/yellow]")


def _guarded(path, number, step):
    """Run one step of an episode; a failed or stopped step marks the episode failed."""
    try:
        step()
    except StatusKept:
        raise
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
