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
