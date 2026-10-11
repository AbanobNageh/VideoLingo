"""Speaker detection (phase 3): who speaks each sentence line.

Spec: docs/superpowers/specs/2026-10-11-speaker-detection-design.md
"""
import base64
import sys
from types import SimpleNamespace

import pytest


# ------------------------------------------------------------------
# ask_gpt: audio, model and reasoning
# ------------------------------------------------------------------

def _ask_gpt_module():
    import core.utils  # noqa: F401  (core.utils.ask_gpt the attribute is the function)
    return sys.modules["core.utils.ask_gpt"]


@pytest.fixture
def fake_client(monkeypatch, tmp_path):
    module = _ask_gpt_module()
    calls = []

    def create(**params):
        calls.append(params)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": 1}'))])

    config = {"api.key": "sk-test", "api.base_url": "https://openrouter.ai/api/v1",
              "api.model": "text-model", "api.llm_support_json": True}
    monkeypatch.setattr(module, "load_key", config.get)
    monkeypatch.setattr(module, "OpenAI", lambda api_key, base_url: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setattr(module, "GPT_LOG_FOLDER", str(tmp_path))
    return module, calls


def test_audio_is_sent_as_a_part_of_the_user_message(fake_client):
    module, calls = fake_client
    module.ask_gpt("Who speaks?", resp_type="json", model="audio-model", audio=(b"abc", "mp3"), reasoning="low")
    params = calls[0]
    assert params["model"] == "audio-model"
    assert params["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "Who speaks?"},
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(b"abc").decode(), "format": "mp3"}}]}]
    assert params["extra_body"] == {"reasoning": {"effort": "low"}}
    assert params["response_format"] == {"type": "json_object"}


def test_a_plain_request_is_unchanged(fake_client):
    module, calls = fake_client
    module.ask_gpt("Translate", resp_type="json")
    assert calls[0]["model"] == "text-model"
    assert calls[0]["messages"] == [{"role": "user", "content": "Translate"}]
    assert "extra_body" not in calls[0]


def test_the_cache_of_an_audio_request_matches_model_and_audio(fake_client):
    module, calls = fake_client
    ask = lambda model, audio: module.ask_gpt("Who speaks?", resp_type="json", log_title="speakers",
                                              model=model, audio=(audio, "mp3"))
    assert ask("m1", b"abc") == {"ok": 1}
    ask("m1", b"abc")
    assert len(calls) == 1
    ask("m1", b"other clip")
    ask("m2", b"abc")
    assert len(calls) == 3
    module.ask_gpt("Who speaks?", resp_type="json", log_title="speakers", model="m1", audio=(b"abc", "mp3"),
                   reasoning="high")
    assert len(calls) == 4  # another reasoning effort is asked again
    module.ask_gpt("Who speaks?", resp_type="json", log_title="speakers", model="m1", audio=(b"abc", "mp3"),
                   reasoning="high")
    assert len(calls) == 4
    module.ask_gpt("Who speaks?", resp_type="json", log_title="speakers")  # the text request is another one
    assert len(calls) == 5


def test_a_text_request_is_still_answered_from_the_cache(fake_client):
    module, calls = fake_client
    module.ask_gpt("Translate", resp_type="json", log_title="t")
    module.ask_gpt("Translate", resp_type="json", log_title="t")
    assert len(calls) == 1


# ------------------------------------------------------------------
# The `speakers` section of the bible
# ------------------------------------------------------------------

def make_bible(**overrides):
    from core import story_context as sc
    data = {
        "synopsis": "Marie runs a bakery.",
        "characters": [
            {"id": "c1", "label": "Marie Dubois", "name": "Marie", "tgt_name": "Marie", "gender": "female",
             "role": "Baker"},
            {"id": "c2", "label": "The landlord", "name": None, "tgt_name": None, "gender": "male"},
            {"id": "c3", "label": "Paul", "name": "Paul", "tgt_name": "Paul", "gender": "male", "role": "Her son"},
        ],
        "scenes": [
            {"lines": [1, 2], "summary": "Marie opens the shop.", "characters": ["c1"]},
            {"lines": [3, 6], "summary": "The landlord asks for rent.", "characters": ["c1", "c2"]},
        ],
        "glossary": [],
    }
    data.update(overrides)
    return sc.validate_bible(data, 1, 6)


def test_a_bible_without_speakers_stays_without_them():
    assert "speakers" not in make_bible()


def test_the_speakers_are_sorted_and_a_repeated_line_keeps_its_first_entry():
    bible = make_bible(speakers=[
        {"line": 3, "speakers": ["c2"], "to": ["c1"]},
        {"line": 1, "speakers": ["c1"], "to": []},
        {"line": 3, "speakers": ["c1"]},
        {"line": 2, "speakers": []},
        {"line": 4, "speakers": ["c2", "c1"]},
    ])
    assert bible["speakers"] == [
        {"line": 1, "speakers": ["c1"]},
        {"line": 2, "speakers": []},
        {"line": 3, "speakers": ["c2"], "to": ["c1"]},
        {"line": 4, "speakers": ["c2", "c1"]},
    ]


@pytest.mark.parametrize("entry", [
    {"line": 1, "speakers": ["c9"]},
    {"line": 1, "speakers": ["c1"], "to": ["c9"]},
    {"line": 1, "speakers": ["c1", "c2", "c3"]},
    {"line": 0, "speakers": ["c1"]},
    {"line": 7, "speakers": ["c1"]},
    {"line": "1", "speakers": ["c1"]},
    {"line": True, "speakers": ["c1"]},
    {"line": 1, "speakers": "c1"},
    {"line": 1},
    {"line": 1, "speakers": ["c1"], "to": "c2"},
    "c1",
])
def test_a_malformed_speaker_entry_rejects_the_bible(entry):
    from core import story_context as sc
    with pytest.raises(sc.BibleError):
        make_bible(speakers=[entry])


def test_speakers_must_be_a_list():
    from core import story_context as sc
    with pytest.raises(sc.BibleError):
        make_bible(speakers={"1": ["c1"]})


def test_a_character_removed_at_a_review_but_still_speaking_is_named_in_the_error():
    from core import story_context as sc
    bible = make_bible(speakers=[{"line": 1, "speakers": ["c3"]}])
    bible["characters"] = bible["characters"][:2]
    with pytest.raises(sc.BibleError, match="c3") as error:
        sc.validate_bible(bible, 1, 6)
    assert "delete the `speakers` section" in str(error.value)


def test_a_blank_line_dropped_between_chunks_keeps_the_numbering(monkeypatch, tmp_path):
    from pathlib import Path
    import core._4_2_translate as translate
    from core import story_context as sc
    monkeypatch.chdir(tmp_path)
    Path("output/log").mkdir(parents=True)
    Path("output/log/split_by_meaning.txt").write_text("Un.\nDeux.\n\nTrois.\nQuatre.", encoding="utf-8")
    monkeypatch.setattr(translate, "_3_2_SPLIT_BY_MEANING", "output/log/split_by_meaning.txt")
    chunks = translate.split_chunks_by_chars(chunk_size=600, max_i=2)
    assert chunks == ["Un.\nDeux.", "Trois.", "Quatre."]  # the blank line 3 is in no chunk
    sc.write_bible("output/log/story_context.json",
                   make_bible(speakers=[{"line": 4, "speakers": ["c3"]}, {"line": 5, "speakers": ["c1"]}]))
    first, second, third = translate.chunk_summary_prompts(chunks, "theme")
    assert "Who speaks" not in first
    assert "Who speaks (line numbers as in the subtitles):\n1: Paul\n" in second
    assert "Who speaks (line numbers as in the subtitles):\n1: Marie\n" in third


@pytest.fixture
def languages(monkeypatch):
    import core.prompts as prompts
    monkeypatch.setattr(prompts, "load_key", lambda key: {"target_language": "English"}[key])
    monkeypatch.setattr(prompts, "get_source_language", lambda: "French")


def _speaker_prompt(audio):
    from core.prompts import get_speaker_prompt
    bible = make_bible()
    return get_speaker_prompt(bible["characters"], ["The landlord asks for rent."],
                              [(2, "Bonjour.", "c1")],
                              [(3, "Le loyer.", 0.5 if audio else None), (4, "Non.", 12.25 if audio else None)],
                              audio)


def test_the_speaker_prompt_has_the_characters_scenes_and_previous_lines(languages):
    prompt = _speaker_prompt(audio=True)
    assert "c1: Marie Dubois (female) — Baker" in prompt
    assert "c2: The landlord (male)" in prompt
    assert "The landlord asks for rent." in prompt
    assert "2 (c1): Bonjour." in prompt
    assert "3 [0.5s]: Le loyer." in prompt and "4 [12.2s]: Non." in prompt
    assert "audio" in prompt and "voice-over" in prompt
    assert '"lines"' in prompt and "at most two" in prompt.lower()


def test_the_text_only_prompt_has_no_times_and_no_audio(languages):
    prompt = _speaker_prompt(audio=False)
    assert "3: Le loyer." in prompt and "[0.5s]" not in prompt
    assert "audio" not in prompt.lower()


def test_the_story_context_prompt_gives_a_voice_over_to_its_character(languages):
    from core.prompts import get_story_context_prompt
    from core import story_context as sc
    prompt = get_story_context_prompt("1: Bonjour.", 1, 1, sc.empty_bible(), [], "c1")
    assert "voice-over" in prompt and "narrator" in prompt


# ------------------------------------------------------------------
# The step: pieces, audio, replies, fallback
# ------------------------------------------------------------------

def test_lines_are_read_in_pieces_of_70():
    from core import speakers
    assert speakers.pieces(150) == [(1, 70), (71, 140), (141, 150)]
    assert speakers.pieces(70) == [(1, 70)]


def test_the_audio_of_a_piece_runs_from_a_second_before_to_a_second_after():
    from core import speakers
    times = [(0.4, 2.0), (3.0, 5.0), (6.0, 9.5)]
    assert speakers.audio_window(times, 1, 2) == (0.0, 6.0)
    assert speakers.audio_window(times, 2, 3) == (2.0, 10.5)


@pytest.mark.parametrize("reply", [
    {"lines": [{"line": 5, "speakers": ["c1"]}]},
    {"lines": [{"line": 2, "speakers": ["c9"]}]},
    {"lines": [{"line": 2, "speakers": ["c1", "c2", "c3"]}]},
    {"lines": "2: c1"},
    {"speakers": []},
])
def test_a_malformed_reply_is_asked_again(reply):
    from core import speakers
    assert speakers.valid_reply(1, 3, {"c1", "c2", "c3"})(reply)["status"] == "error"


def test_a_reply_gives_every_line_of_the_piece_once():
    from core import speakers
    reply = {"lines": [{"line": 3, "speakers": ["c2"], "to": ["c1"]}, {"line": 1, "speakers": ["c1"]},
                       {"line": 1, "speakers": ["c2"]}]}
    assert speakers.valid_reply(1, 3, {"c1", "c2"})(reply)["status"] == "success"
    assert speakers.read_reply(reply, 1, 3, {"c1", "c2"}) == [
        {"line": 1, "speakers": ["c1"]}, {"line": 2, "speakers": []},
        {"line": 3, "speakers": ["c2"], "to": ["c1"]}]


def test_empty_ids_in_a_reply_are_left_out_instead_of_asking_again():
    from core import speakers
    reply = {"lines": [{"line": 1, "speakers": ["c1", ""], "to": ["", "c2"]}, {"line": 2, "speakers": ["c1", []]},
                       {"line": 3, "speakers": None, "to": None}, {"line": 4, "speakers": [""]}]}
    assert speakers.valid_reply(1, 4, {"c1", "c2"})(reply)["status"] == "success"
    # "c1 and someone" is not c1 alone: the line has an unknown speaker
    assert speakers.read_reply(reply, 1, 4, {"c1", "c2"}) == [
        {"line": 1, "speakers": [], "to": ["c2"]}, {"line": 2, "speakers": []},
        {"line": 3, "speakers": []}, {"line": 4, "speakers": []}]


LINE_COUNT = 150


@pytest.fixture
def episode(monkeypatch, tmp_path, languages):
    """output/ of a video with story context and 150 lines; the LLM, ffmpeg and timings are faked."""
    import re
    from pathlib import Path
    from core import speakers, story_context as sc
    monkeypatch.chdir(tmp_path)
    Path("output/log").mkdir(parents=True)
    Path("output/audio").mkdir()
    Path("output/audio/raw.mp3").write_bytes(b"mp3")
    Path("output/log/split_by_meaning.txt").write_text(
        "\n".join(f"Ligne {n}." for n in range(1, LINE_COUNT + 1)), encoding="utf-8")
    sc.write_bible("output/log/story_context.json", make_bible())
    config = {"speaker_detection": True, "speaker_model": "audio-model", "speaker_reasoning": "low"}
    monkeypatch.setattr(speakers, "load_key_or", lambda key, default: config.get(key, default))
    monkeypatch.setattr(speakers, "line_times", lambda lines: [(2.0 * n, 2.0 * n + 1) for n in range(len(lines))])
    clips = []

    def cut_audio(path, start, end):
        clips.append((path, start, end))
        return f"{path} {start}-{end}".encode()
    monkeypatch.setattr(speakers, "cut_audio", cut_audio)
    state = SimpleNamespace(config=config, calls=[], clips=clips, fail_audio=None, audio_attempts=0)

    def ask(prompt, resp_type=None, valid_def=None, log_title="default", **kwargs):
        if kwargs.get("audio"):
            state.audio_attempts += 1
        if state.fail_audio and kwargs.get("audio"):
            raise state.fail_audio
        first, last = map(int, re.search(r"For each line from (\d+) to (\d+)", prompt).groups())
        state.calls.append({"prompt": prompt, "log_title": log_title, **kwargs})
        reply = {"lines": [{"line": n, "speakers": ["c1" if n % 2 else "c2"]} for n in range(first, last + 1)]}
        assert valid_def(reply)["status"] == "success"
        return reply
    monkeypatch.setattr(speakers, "ask_gpt", ask)
    return state


def _saved_speakers():
    from core import story_context as sc
    return sc.read_bible("output/log/story_context.json", LINE_COUNT).get("speakers")


def test_each_piece_is_heard_with_its_audio(episode):
    from core import speakers
    speakers.detect_speakers()
    assert [call["model"] for call in episode.calls] == ["audio-model"] * 3
    assert all(call["reasoning"] == "low" and call["log_title"] == "speakers" for call in episode.calls)
    assert episode.clips[0] == ("output/audio/raw.mp3", 0.0, 140.0)  # line 70 ends at 139 s
    assert episode.calls[1]["audio"] == (b"output/audio/raw.mp3 139.0-280.0", "mp3")
    assert "71 [1.0s]: Ligne 71." in episode.calls[1]["prompt"]
    saved = _saved_speakers()
    assert [entry["line"] for entry in saved] == list(range(1, LINE_COUNT + 1))
    assert saved[0] == {"line": 1, "speakers": ["c1"]}


def test_the_next_piece_gets_the_ten_lines_before_it_with_their_speakers(episode):
    from core import speakers
    speakers.detect_speakers()
    prompt = episode.calls[1]["prompt"]
    assert "61 (c1): Ligne 61." in prompt and "70 (c2): Ligne 70." in prompt
    assert "60 (c2): Ligne 60." not in prompt
    assert "start of the video" in episode.calls[0]["prompt"]


def test_vocals_are_preferred_over_the_raw_audio(episode):
    from pathlib import Path
    from core import speakers
    Path("output/audio/vocal.mp3").write_bytes(b"vocals")
    speakers.detect_speakers()
    assert {clip[0] for clip in episode.clips} == {"output/audio/vocal.mp3"}


def test_a_failed_audio_request_is_asked_again_as_text(episode):
    from core import speakers
    episode.fail_audio = RuntimeError("audio refused")
    speakers.detect_speakers()
    assert len(episode.calls) == 3
    assert all("audio" not in call and "model" not in call for call in episode.calls)
    assert "[1.0s]" not in episode.calls[1]["prompt"]
    assert len(_saved_speakers()) == LINE_COUNT
    assert episode.audio_attempts == 1  # the next pieces are not tried with audio again


def test_an_empty_speakers_section_is_detected_again(episode):
    from core import speakers, story_context as sc
    sc.write_bible("output/log/story_context.json", make_bible(speakers=[]))
    speakers.detect_speakers()
    assert len(episode.calls) == 3


def test_a_video_without_characters_is_not_sent(episode):
    from core import speakers, story_context as sc
    sc.write_bible("output/log/story_context.json", make_bible(characters=[], scenes=[]))
    speakers.detect_speakers()
    assert episode.calls == [] and _saved_speakers() is None


def test_speaker_detection_without_story_context_says_so(episode, capsys):
    from pathlib import Path
    from core import speakers
    Path("output/log/story_context.json").unlink()
    speakers.detect_speakers()
    assert "story context" in capsys.readouterr().out.lower()


def test_a_stop_during_an_audio_request_stops_the_step(episode):
    from core import speakers
    from core.task_runner import StopTask
    episode.fail_audio = StopTask()
    with pytest.raises(StopTask):
        speakers.detect_speakers()
    assert episode.calls == [] and _saved_speakers() is None


@pytest.mark.parametrize("change", ["no model", "no audio file", "no timings"])
def test_without_audio_every_piece_is_asked_as_text(episode, monkeypatch, change):
    from pathlib import Path
    from core import speakers
    if change == "no model":
        episode.config["speaker_model"] = ""
    elif change == "no audio file":
        Path("output/audio/raw.mp3").unlink()
    else:
        monkeypatch.setattr(speakers, "line_times", lambda lines: (_ for _ in ()).throw(ValueError("no match")))
    speakers.detect_speakers()
    assert len(episode.calls) == 3 and episode.clips == []
    assert all("audio" not in call and "model" not in call for call in episode.calls)


@pytest.mark.parametrize("case", ["off", "no story context", "speakers exist"])
def test_the_step_does_nothing(episode, case):
    from pathlib import Path
    from core import speakers, story_context as sc
    if case == "off":
        episode.config["speaker_detection"] = False
    elif case == "no story context":
        Path("output/log/story_context.json").unlink()
    else:
        sc.write_bible("output/log/story_context.json", make_bible(speakers=[{"line": 1, "speakers": ["c1"]}]))
    speakers.detect_speakers()
    assert episode.calls == []


def test_the_step_runs_after_the_review_and_before_the_translation():
    from core import pipeline
    calls = [call for _, calls in pipeline.SUBTITLE_STEPS for call in calls]
    index = calls.index("speakers.detect_speakers")
    assert calls[index - 1:index + 2] == [
        "pipeline.review_terminology", "speakers.detect_speakers", "_4_2_translate.translate_all"]


# ------------------------------------------------------------------
# Who speaks, in each translation chunk
# ------------------------------------------------------------------

def test_a_chunk_says_who_speaks_its_lines_numbered_as_in_the_translation():
    from core import story_context as sc
    bible = make_bible(speakers=[
        {"line": 2, "speakers": ["c1"]},
        {"line": 3, "speakers": ["c1"], "to": ["c2"]},
        {"line": 4, "speakers": []},
        {"line": 5, "speakers": ["c2", "c3"]},
    ])
    context = sc.chunk_context(bible, 3, 5, "Le loyer.\nNon.\nJamais.")
    assert "Who speaks (line numbers as in the subtitles):\n1: Marie → The landlord\n3: The landlord, then Paul" in context
    assert "\n2:" not in context
    assert "Paul (c3)" in context  # speaks, though the scene does not list him
    assert sc.SPEAKER_RULE in context


def test_a_chunk_without_speakers_has_the_context_of_before():
    from core import story_context as sc
    plain = sc.chunk_context(make_bible(), 3, 5, "Le loyer.")
    silent = sc.chunk_context(make_bible(speakers=[{"line": 3, "speakers": []}]), 3, 5, "Le loyer.")
    assert plain == silent
    assert "Who speaks" not in plain and sc.SPEAKER_RULE not in plain


# ------------------------------------------------------------------
# Speaker names in the subtitles
# ------------------------------------------------------------------

def test_a_name_is_shown_when_the_speaker_changes():
    from core._6_gen_sub import speaker_prefixes
    lines = [(0, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
    speakers = {1: ["c1"], 2: ["c1"], 3: ["c2"], 4: [], 5: ["c2"], 6: ["c1", "c2"]}
    names = {"c1": "Marie", "c2": "The landlord"}
    rows = [(0, 1), (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
    assert speaker_prefixes(rows, lines, speakers, names) == [
        "[Marie] ", "", "", "[The landlord] ", "", "[The landlord] ", ""]


def test_a_row_between_two_lines_takes_the_nearest_line():
    from core._6_gen_sub import speaker_prefixes
    lines = [(0, 2), (10, 12)]
    speakers = {1: ["c1"], 2: ["c2"]}
    names = {"c1": "Marie", "c2": "Paul"}
    assert speaker_prefixes([(2.2, 3), (8, 9.5)], lines, speakers, names) == ["[Marie] ", "[Paul] "]


def test_an_empty_subtitle_gets_no_name_and_the_next_one_does():
    from core._6_gen_sub import speaker_prefixes
    lines = [(0, 4)]
    assert speaker_prefixes([(0, 1), (1, 2), (2, 3)], lines, {1: ["c1"]}, {"c1": "Marie"},
                            texts=["", "Hello", "again"]) == ["", "[Marie] ", ""]


@pytest.fixture
def subtitles(monkeypatch, tmp_path):
    """output/ of a translated video with speakers, ready for the subtitle step."""
    from pathlib import Path
    import pandas as pd
    import core._6_gen_sub as gen_sub
    from core import story_context as sc
    monkeypatch.chdir(tmp_path)
    Path("output/log").mkdir(parents=True)
    words = [("Bonjour", 0, 1), ("Marie.", 1, 2), ("Le", 3, 3.5), ("loyer.", 3.5, 4), ("Non.", 5, 6),
             ("Jamais.", 7, 8)]
    pd.DataFrame(words, columns=["text", "start", "end"]).to_excel("output/log/cleaned_chunks.xlsx", index=False)
    Path("output/log/split_by_meaning.txt").write_text("Bonjour Marie.\nLe loyer.\nNon.\nJamais.", encoding="utf-8")
    pd.DataFrame({"Source": ["Bonjour", "Marie.", "Le loyer.", "Non.", "Jamais."],
                  "Translation": ["Hello", "Marie.", "The rent.", "No.", "Never."]}).to_excel(
        "output/log/translation_results_for_subtitles.xlsx", index=False)
    pd.DataFrame({"Source": ["Bonjour Marie.", "Le loyer.", "Non.", "Jamais."],
                  "Translation": ["Hello Marie.", "The rent.", "No.", "Never."]}).to_excel(
        "output/log/translation_results_remerged.xlsx", index=False)
    bible = make_bible(speakers=[{"line": 1, "speakers": ["c2"]}, {"line": 2, "speakers": ["c1"]},
                                 {"line": 3, "speakers": ["c1"]}, {"line": 4, "speakers": []}])
    sc.write_bible("output/log/story_context.json", bible)
    config = {"speaker_names": True}
    monkeypatch.setattr(gen_sub, "load_key_or", lambda key, default: config.get(key, default))
    return config


def _subtitle_texts(path):
    import re
    from pathlib import Path
    blocks = re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8").strip())
    return [block.split("\n")[2] for block in blocks]


def test_the_translated_subtitles_show_the_speaker_names(subtitles):
    import core._6_gen_sub as gen_sub
    gen_sub.align_timestamp_main()
    assert _subtitle_texts("output/trans.srt") == ["[The landlord] Hello", "Marie.", "[Marie] The rent.", "No.",
                                                   "Never."]
    assert _subtitle_texts("output/src_trans.srt")[2] == "Le loyer."
    assert "[Marie] The rent." in open("output/src_trans.srt", encoding="utf-8").read()
    assert _subtitle_texts("output/trans_src.srt")[2] == "[Marie] The rent."
    assert "[" not in open("output/src.srt", encoding="utf-8").read()
    assert "[" not in open("output/audio/trans_subs_for_audio.srt", encoding="utf-8").read()


def test_without_speaker_names_the_subtitles_are_plain(subtitles):
    import core._6_gen_sub as gen_sub
    subtitles["speaker_names"] = False
    gen_sub.align_timestamp_main()
    assert _subtitle_texts("output/trans.srt") == ["Hello", "Marie.", "The rent.", "No.", "Never."]


@pytest.fixture
def dub_chunks():
    import core._8_2_dub_chunks as module  # reads config.yaml when imported, so before the move into tmp_path
    return module


def test_dubbing_reads_the_subtitles_without_the_speaker_names(dub_chunks, subtitles, monkeypatch):
    import pandas as pd
    import core._6_gen_sub as gen_sub
    from core import story_context as sc
    gen_sub.align_timestamp_main()
    bible = sc.read_bible("output/log/story_context.json", 4)
    bible["characters"][1]["label"] = "The owner"  # renamed after the subtitles were made
    sc.write_bible("output/log/story_context.json", bible)
    pd.DataFrame({"text": ["Hello Marie.", "The rent.", "No.", "Never."]}).to_excel(
        "output/log/tts_tasks.xlsx", index=False)
    monkeypatch.setattr(dub_chunks, "_8_1_AUDIO_TASK", "output/log/tts_tasks.xlsx")
    monkeypatch.setattr(dub_chunks, "analyze_subtitle_timing_and_speed", lambda df: df)
    monkeypatch.setattr(dub_chunks, "process_cutoffs", lambda df: df)
    dub_chunks.gen_dub_chunks()
    lines = pd.read_excel("output/log/tts_tasks.xlsx")["lines"].tolist()
    assert lines[0] == "['Hello', 'Marie.']" and lines[1] == "['The rent.']"


# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------

def test_the_sidebar_turns_speaker_detection_and_names_on(monkeypatch, tmp_path):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from core.utils import config_utils
    root = Path(__file__).resolve().parents[1]
    config = tmp_path / "config.yaml"
    data = config_utils.yaml.load((root / "config.yaml").read_text(encoding="utf-8"))
    for key in ("speaker_detection", "speaker_model", "speaker_reasoning", "speaker_names"):
        data.pop(key, None)  # a config.yaml of before these settings
    with config.open("w", encoding="utf-8") as output:
        config_utils.yaml.dump(data, output)
    monkeypatch.setattr(config_utils, "CONFIG_PATH", str(config))

    app = AppTest.from_file(str(root / "st.py"), default_timeout=60)
    app.session_state["_display_language"] = "en"
    app = app.run()
    toggle = lambda label: next(item for item in app.toggle if item.label == label)
    assert not app.exception
    assert toggle("Speaker detection").value is False
    assert toggle("Speaker names in subtitles").disabled
    app = toggle("Speaker detection").set_value(True).run()
    assert not toggle("Speaker names in subtitles").disabled
    app = toggle("Speaker names in subtitles").set_value(True).run()
    assert not app.exception
    saved = config_utils.yaml.load(config.read_text(encoding="utf-8"))
    assert saved["speaker_detection"] is True and saved["speaker_names"] is True


def test_the_settings_have_their_defaults_in_config_yaml():
    import subprocess
    from core.utils import config_utils
    committed = subprocess.run(["git", "show", ":config.yaml"], capture_output=True, text=True, encoding="utf-8",
                               check=True).stdout
    data = config_utils.yaml.load(committed)
    assert (data["speaker_detection"], data["speaker_model"], data["speaker_reasoning"], data["speaker_names"]) == (
        False, "google/gemini-3.8-flash", "low", False)


def test_merge_keeps_the_speakers_of_the_base():
    from core import story_context as sc
    base = make_bible(speakers=[{"line": 1, "speakers": ["c1"]}])
    update = make_bible(speakers=[{"line": 1, "speakers": ["c2"]}])
    merged, _ = sc.merge(base, update)
    assert merged["speakers"] == [{"line": 1, "speakers": ["c1"]}]
