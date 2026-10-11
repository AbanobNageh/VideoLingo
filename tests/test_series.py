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
