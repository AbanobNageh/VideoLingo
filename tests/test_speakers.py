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
    module.ask_gpt("Who speaks?", resp_type="json", log_title="speakers")  # the text request is another one
    assert len(calls) == 4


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
    with pytest.raises(sc.BibleError, match="c3"):
        sc.validate_bible(bible, 1, 6)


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


def test_merge_keeps_the_speakers_of_the_base():
    from core import story_context as sc
    base = make_bible(speakers=[{"line": 1, "speakers": ["c1"]}])
    update = make_bible(speakers=[{"line": 1, "speakers": ["c2"]}])
    merged, _ = sc.merge(base, update)
    assert merged["speakers"] == [{"line": 1, "speakers": ["c1"]}]
