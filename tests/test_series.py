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


# ------------------------------------------------------------------
# Final review fixes
# ------------------------------------------------------------------

def _no_subtitle_steps(monkeypatch, steps=()):
    import core.pipeline as pipeline
    monkeypatch.setattr(pipeline, "get_steps", lambda stage: list(steps))


def _one_character(n):
    return [{"id": f"c{n}", "label": f"P{n}", "name": f"P{n}", "tgt_name": f"P{n}"}]


def _done_episodes(path, *numbers):
    for n in numbers:
        series.prepare_episode(path, n)
        _finish_episode_files(_one_character(n), f"Ep {n}.")
        series.finish_episode(path, n)


def _write_marker(path, number):
    Path(series.EPISODE_MARKER).parent.mkdir(parents=True, exist_ok=True)
    Path(series.EPISODE_MARKER).write_text(json.dumps({"series": str(Path(path).resolve()), "episode": number}),
                                           encoding="utf-8")


def test_a_refused_rerun_leaves_a_done_episode_done(workdir, monkeypatch):
    _no_subtitle_steps(monkeypatch)
    path = _series_with_episodes("a.mkv")
    series.set_status(path, 1, "done")
    os.makedirs("output")
    Path("output/other.mp4").write_bytes(b"x")
    runner = _run(series.episode_steps(path, [1]))
    assert runner.state == "error" and "output" in runner.error_msg
    assert series.load_series(path)["episodes"][0]["status"] == "done"


def test_a_waiting_episode_stays_pending_when_refused(workdir, monkeypatch):
    _no_subtitle_steps(monkeypatch)
    path = _series_with_episodes("a.mkv", "b.mkv")
    assert _run(series.episode_steps(path, [2])).state == "error"
    assert [e["status"] for e in series.load_series(path)["episodes"]] == ["pending", "pending"]


def test_a_refused_later_episode_keeps_its_place_in_the_bible(workdir, monkeypatch):
    path = _series_with_episodes("E01.mkv", "E02.mkv")
    _done_episodes(path, 1, 2)
    before = (path / "bible.json").read_text(encoding="utf-8")
    series.prepare_episode(path, 1)
    series.set_status(path, 1, "failed")  # the run of episode 1 again was stopped
    _no_subtitle_steps(monkeypatch)
    assert _run(series.episode_steps(path, [2])).state == "error"
    assert series.load_series(path)["episodes"][1]["status"] == "done"
    _finish_episode_files(_one_character(9), "Again.")
    series.finish_episode(path, 1)
    assert (path / "bible.json").read_text(encoding="utf-8") == before


def test_an_unreadable_series_bible_stops_the_episode_before_output(workdir):
    path = _series_with_episodes("a.mkv")
    (path / "bible.json").write_text('{"characters": [}', encoding="utf-8")
    with pytest.raises(series.SeriesError, match="bible.json"):
        series.prepare_episode(path, 1)
    assert not Path("output").exists() and not (path / "snapshots/E01_before.json").exists()
    assert series.load_series(path)["episodes"][0]["status"] == "pending"


def test_edits_between_two_tries_of_an_episode_reach_it(workdir):
    path = _series_with_episodes("a.mkv")
    series.prepare_episode(path, 1)
    series.set_status(path, 1, "failed")  # stopped before its bible step
    edited = {**series.empty_series_bible(),
              "characters": [{"id": "c1", "label": "Assane", "name": "Hassan", "tgt_name": "Assane"}]}
    series.write_series_bible(path / "bible.json", edited)
    series.prepare_episode(path, 1)
    assert series.episode_context(series.active_episode())["base"]["characters"][0]["tgt_name"] == "Assane"


def test_bible_edits_made_while_an_episode_runs_are_kept_aside(workdir):
    path = _series_with_episodes("E01.mkv")
    series.prepare_episode(path, 1)
    _finish_episode_files(_one_character(1), "One.")  # its story context is built
    edited = {**series.empty_series_bible(),
              "characters": [{"id": "c5", "label": "X", "name": "X", "tgt_name": "Y"}]}
    series.write_series_bible(path / "bible.json", edited)
    series.prepare_episode(path, 1)  # resumed after its bible step: it keeps the bible it started from
    assert series.episode_context(series.active_episode())["base"]["characters"] == []
    series.finish_episode(path, 1)
    kept = series.read_series_bible(path / "snapshots/E01_replaced.json")
    assert kept["characters"][0]["tgt_name"] == "Y"
    assert [c["id"] for c in series.read_series_bible(path / "bible.json")["characters"]] == ["c1"]


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing")
def test_a_file_open_elsewhere_stops_the_finish_before_anything_moves(workdir):
    import ctypes
    path = _series_with_episodes("E01.mkv")
    series.prepare_episode(path, 1)
    _finish_episode_files(_one_character(1), "One.")
    locked = Path("output/log/translation_results.xlsx")
    locked.write_bytes(b"x")
    kernel32 = ctypes.windll.kernel32
    kernel32.CreateFileW.restype = ctypes.c_void_p
    # Open for reading and let others only read, as Excel does with an open workbook
    handle = kernel32.CreateFileW(str(locked.resolve()), 0x80000000, 1, None, 3, 0x80, None)
    try:
        with pytest.raises(series.SeriesError, match="translation_results.xlsx"):
            series.finish_episode(path, 1)
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))
    assert Path("output/E01.mkv").exists() and series.active_episode() is not None
    assert series.read_series_bible(path / "bible.json") == series.empty_series_bible()
    series.finish_episode(path, 1)
    assert series.load_series(path)["episodes"][0]["status"] == "done"


def test_files_left_in_output_after_the_finish_are_reported(workdir, monkeypatch):
    path = _series_with_episodes("E01.mkv")
    _no_subtitle_steps(monkeypatch, [("Translate", lambda: _finish_episode_files(_one_character(1), "One."))])
    monkeypatch.setattr(series, "cleanup", lambda video_dir: None)  # moves nothing
    runner = _run(series.episode_steps(path, [1]))
    assert runner.state == "error" and "trans.srt" in runner.error_msg
    assert series.load_series(path)["episodes"][0]["status"] == "done"


def test_an_episode_can_not_be_renumbered_before_a_done_episode(workdir):
    path = _series_with_episodes("a.mkv", "b.mkv", "c.mkv")
    series.renumber_episode(path, 2, 5)
    series.set_status(path, 1, "done")
    series.set_status(path, 3, "done")
    with pytest.raises(series.SeriesError, match="3"):
        series.renumber_episode(path, 5, 2)
    series.renumber_episode(path, 5, 4)


def _english_app():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(ROOT / "st.py", default_timeout=60)
    app.session_state["_display_language"] = "en"
    return app


def _series_page(app):
    app.run()
    return app.radio(key="mode").set_value("series").run()


def test_the_page_offers_only_the_episode_in_output(series_in_tmp):
    path = series.create_series("Lupin", "fr", "English")
    series.add_episode(path, "E01.mkv", b"x")
    series.add_episode(path, "E02.mkv", b"x")
    series.set_status(path, 1, "done")
    series.set_status(path, 2, "failed")
    _write_marker(path, 2)
    app = _series_page(_english_app())
    assert not app.exception
    assert not app.button(key="series_run_next").disabled
    assert "rerun_number" not in [box.key for box in app.selectbox]
    assert any("2" in info.value and "output" in info.value for info in app.info)


def test_the_page_does_not_run_while_another_series_episode_is_in_output(series_in_tmp):
    lupin = series.create_series("Lupin", "fr", "English")
    series.add_episode(lupin, "E01.mkv", b"x")
    dark = series.create_series("Dark", "de", "English")
    series.add_episode(dark, "E01.mkv", b"x")
    _write_marker(lupin, 1)
    app = _series_page(_english_app())
    app = app.selectbox(key="series_name").set_value("Dark").run()
    assert not app.exception
    assert "series_run_next" not in [button.key for button in app.button]
    assert any("Lupin" in warning.value for warning in app.warning)


def test_the_series_page_waits_while_a_single_video_runs(series_in_tmp):
    from core.task_runner import TaskRunner
    path = series.create_series("Lupin", "fr", "English")
    series.add_episode(path, "E01.mkv", b"x")
    busy = TaskRunner()
    busy.state = "paused"
    app = _english_app()
    app.session_state["_text_runner"] = busy
    app = _series_page(app)
    assert not app.exception
    assert "series_run_next" not in [button.key for button in app.button]
    assert "series_archive_single" not in [button.key for button in app.button]


def test_single_video_mode_waits_while_a_series_episode_runs(series_in_tmp):
    from core.task_runner import TaskRunner
    busy = TaskRunner()
    busy.state = "running"
    app = _english_app()
    app.session_state["_series_runner"] = busy
    app.run()
    assert not app.exception
    assert any("Switch to Series" in info.value for info in app.info)


def test_the_progress_of_a_series_run_names_the_episode(series_in_tmp):
    from core.task_runner import TaskRunner
    path = series.create_series("Lupin", "fr", "English")
    series.add_episode(path, "E01.mkv", b"x")
    series.add_episode(path, "E02.mkv", b"x")
    series.set_status(path, 1, "done")
    _write_marker(path, 2)
    busy = TaskRunner()
    busy.state, busy.current_step, busy.total_steps, busy.current_label = "paused", 3, 9, series.PREPARE_LABEL
    app = _english_app()
    app.session_state["_series_runner"] = busy
    app = _series_page(app)
    assert not app.exception
    assert any("Episode 2" in warning.value for warning in app.warning)


@pytest.mark.parametrize("broken", ["bible.json", "series.json"])
def test_the_series_page_reports_a_broken_file(series_in_tmp, broken):
    path = series.create_series("Lupin", "fr", "English")
    (path / broken).write_text("{", encoding="utf-8")
    app = _series_page(_english_app())
    assert not app.exception
    assert any(broken in error.value for error in app.error)


# ------------------------------------------------------------------
# Adding episodes from the page
# ------------------------------------------------------------------

def test_dropped_files_wait_for_a_button_that_counts_them(series_in_tmp):
    path = series.create_series("Lupin", "fr", "English")
    app = _series_page(_english_app())
    assert app.button(key="series_add_files").disabled
    app.file_uploader[0].set_value([("E02.mkv", b"two", "video/x-matroska"), ("E01.mkv", b"one", "video/x-matroska")])
    app.run()
    add = app.button(key="series_add_files")
    assert not add.disabled and "2" in add.label
    assert series.load_series(path)["episodes"] == []
    app = add.click().run()
    assert not app.exception
    assert [(e["number"], e["file"]) for e in series.load_series(path)["episodes"]] == [(1, "E01.mkv"), (2, "E02.mkv")]
    assert app.file_uploader[0].value == [] and not app.button(key="series_run_next").disabled


def test_the_run_buttons_say_why_they_are_off(series_in_tmp):
    path = series.create_series("Lupin", "fr", "English")
    app = _series_page(_english_app())
    assert app.button(key="series_run_next").disabled
    assert any("Add episodes" in caption.value for caption in app.caption)
    series.add_episode(path, "E01.mkv", b"x")
    series.set_status(path, 1, "done")
    app = app.run()
    assert any("All episodes are done" in caption.value for caption in app.caption)


# ------------------------------------------------------------------
# Episode order and the bible view
# ------------------------------------------------------------------

def test_episode_files_sort_by_their_numbers():
    names = ["Ep 10.mkv", "Ep 2.mkv", "ep 1.mkv", "S01E10.mkv", "S01E09.mkv", "Pilot².mkv"]
    assert sorted(names, key=series.natural_key) == [
        "ep 1.mkv", "Ep 2.mkv", "Ep 10.mkv", "Pilot².mkv", "S01E09.mkv", "S01E10.mkv"]


def test_dropped_files_are_numbered_in_the_order_of_their_numbers(series_in_tmp):
    path = series.create_series("Lupin", "fr", "English")
    app = _series_page(_english_app())
    app.file_uploader[0].set_value([("Ep 10.mkv", b"ten", "video/x-matroska"), ("Ep 2.mkv", b"two", "video/x-matroska")])
    app.run()
    app = app.button(key="series_add_files").click().run()
    assert not app.exception
    assert [e["file"] for e in series.load_series(path)["episodes"]] == ["Ep 2.mkv", "Ep 10.mkv"]


def test_the_bible_view_shows_transcript_names_and_other_spellings(series_in_tmp):
    path = series.create_series("Lupin", "fr", "English")
    series.write_series_bible(path / "bible.json", {**series.empty_series_bible(), "characters": [
        {"id": "c1", "label": "Assane", "name": "Hassan", "tgt_name": "Assane",
         "aliases": [{"src": "Perena", "tgt": "Perenna"}, {"src": "Diop", "tgt": None}]}]})
    app = _series_page(_english_app())
    assert not app.exception
    row = app.dataframe[-1].value.iloc[0]
    assert row["In the transcript"] == "Hassan" and row["Target name"] == "Assane"
    assert row["Other spellings"] == "Perena → Perenna, Diop"
