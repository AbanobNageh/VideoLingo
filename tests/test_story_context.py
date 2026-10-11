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
    assert marie["gender"] == "female" and marie["aliases"] == [{"src": "Maman", "tgt": None}] and marie["voice"] == [0.1]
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
    assert [a["src"] for a in landlord["aliases"]] == ["monsieur", "patron"] and conflicts == []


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

# ------------------------------------------------------------------
# Prompts, windows and the build
# ------------------------------------------------------------------

@pytest.fixture
def languages(monkeypatch):
    import core.prompts as prompts
    monkeypatch.setattr(prompts, "load_key", lambda key: {"target_language": "English"}[key])
    monkeypatch.setattr(prompts, "get_source_language", lambda: "French")


def fake_gpt(monkeypatch, replies, names=None):
    """ask_gpt of story_context answering `replies` in order; each reply must pass its valid_def.

    The name check is answered with `names`, and then recorded in the calls;
    without `names` it finds nothing and is not recorded.
    """
    calls = []

    def ask(prompt, resp_type=None, valid_def=None, log_title="default"):
        if log_title == "story_context_names" and names is None:
            return {"aliases": []}
        if log_title == "story_context_names":
            reply = names
        else:
            reply = replies[sum(call["log_title"] != "story_context_names" for call in calls)]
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
    Path("output/log/split_by_meaning.txt").write_text("Bonjour.\nOui.\nLe loyer.\nNon.", encoding="utf-8")
    sc.write_bible("output/log/story_context.json", make_bible())
    first, second = translate.chunk_summary_prompts(["Bonjour.\nOui.", "Le loyer.\nNon."], "theme")
    assert "Marie opens the shop." in first and "asks for rent" not in first
    assert "asks for rent" in second and "Marie opens the shop." not in second
    assert "The landlord (c2)" in second


# ------------------------------------------------------------------
# Final review fixes
# ------------------------------------------------------------------

def test_names_and_aliases_match_whole_words_only():
    bible = make_bible(characters=[character("c1", "Al", "Al", "Al", aliases=["Mom"])], scenes=[])
    assert "(c1)" not in sc.chunk_context(bible, 1, 1, "I also need a moment.")
    assert "(c1)" in sc.chunk_context(bible, 1, 1, "Al, call Mom's friend.")


def test_names_in_scripts_without_spaces_match_inside_a_sentence():
    bible = make_bible(characters=[character("c1", "田中", "田中", "Tanaka")], scenes=[])
    assert "(c1)" in sc.chunk_context(bible, 1, 1, "田中さんは来た。")


def test_a_known_character_may_come_back_with_only_its_new_fields(monkeypatch, languages):
    replies = [
        {"synopsis": "One.", "characters": [character("c1", "Marie", "Marie", "Marie")], "scenes": [], "glossary": []},
        {"synopsis": "Two.", "characters": [{"id": "c1", "role": "Owner"}], "scenes": [], "glossary": []},
        {"synopsis": "Three.", "characters": [{"id": "c1", "label": "Marie", "name": "Marie", "tgt_name": None}],
         "scenes": [], "glossary": []},
        {"synopsis": "All."},
    ]
    fake_gpt(monkeypatch, replies)
    bible = sc.build_story_context(["Bonjour Marie.", "Elle vend du pain.", "Marie sourit."], [], 25)
    marie = bible["characters"][0]
    assert (marie["label"], marie["name"], marie["tgt_name"], marie["role"]) == ("Marie", "Marie", "Marie", "Owner")


def test_translation_sends_each_chunk_its_story_context(monkeypatch, tmp_path):
    import core._4_2_translate as translate
    monkeypatch.chdir(tmp_path)
    os.makedirs("output/log")
    Path("config.yaml").write_text("max_workers: 1\n", encoding="utf-8")
    Path("output/log/split_by_meaning.txt").write_text("a\nb\nc\nd\n", encoding="utf-8")
    Path("output/log/terminology.json").write_text('{"theme": "theme", "terms": []}', encoding="utf-8")
    sc.write_bible("output/log/story_context.json", make_bible())
    monkeypatch.setattr(translate, "split_chunks_by_chars", lambda chunk_size, max_i: ["a\nb", "c\nd"])
    sent = {}

    def fake_translate_lines(lines, previous, after, notes, summary, index=0):
        sent[index] = summary
        return lines, lines

    monkeypatch.setattr(translate, "translate_lines", fake_translate_lines)
    with pytest.raises(FileNotFoundError):  # stops at the timestamps, after every chunk was translated
        translate.translate_all()
    assert "Marie opens the shop." in sent[0] and "asks for rent" in sent[1]


# ------------------------------------------------------------------
# Phase 1.1: aliases with their own spelling, shared aliases, misheard names
# ------------------------------------------------------------------

def test_aliases_may_carry_their_spelling_and_plain_texts_still_work():
    result = sc.validate_bible({"synopsis": "s", "characters": [{"id": "c1", "label": "Assane", "aliases": [
        "Maman", {"src": " Perena ", "tgt": "Perenna"}, {"src": "Maman", "tgt": "Mom"}, {"src": "Lupin", "tgt": " "}]}]}, 1, 1)
    assert result["characters"][0]["aliases"] == [
        {"src": "Maman", "tgt": None}, {"src": "Perena", "tgt": "Perenna"}, {"src": "Lupin", "tgt": None}]


@pytest.mark.parametrize("alias", [{"tgt": "x"}, {"src": 3}, {"src": "a", "tgt": 5}, 7])
def test_a_malformed_alias_is_rejected(alias):
    with pytest.raises(sc.BibleError, match="alias"):
        sc.validate_bible({"synopsis": "s", "characters": [{"id": "c1", "label": "A", "aliases": [alias]}]}, 1, 1)


def spelled_bible():
    return make_bible(characters=[
        character("c1", "Assane", "Hassan", "Assane",
                  aliases=[{"src": "Perena", "tgt": "Perenna"}, "Papa"], role="Thief"),
        character("c2", "The landlord", aliases=[{"src": "Le Boss", "tgt": "The Boss"}]),
    ], scenes=[], glossary=[])


def test_aliases_with_a_spelling_become_terms_of_named_characters_only():
    assert sc.derive_terminology(spelled_bible(), [])["terms"] == [
        {"src": "Hassan", "tgt": "Assane", "note": "Thief"},
        {"src": "Perena", "tgt": "Perenna", "note": "Another name of Assane"}]


def test_chunk_context_finds_and_spells_aliases():
    context = sc.chunk_context(spelled_bible(), 1, 1, "C'est Perena.")
    assert '- Assane (c1): name "Hassan" → "Assane"; also called "Perena" → "Perenna", Papa' in context


def test_merge_fills_an_alias_spelling_once_and_then_locks_it():
    base = sc.validate_bible({"synopsis": "", "characters": [character("c1", "A", aliases=["Perena", {"src": "Sernine", "tgt": "Sernine"}])]}, 1, 1)
    update = sc.validate_bible({"synopsis": "", "characters": [character("c1", "A", aliases=[
        {"src": "Perena", "tgt": "Perenna"}, {"src": "Sernine", "tgt": "Cernine"}, {"src": "Lupin", "tgt": "Lupin"}])]}, 1, 1)
    merged, conflicts = sc.merge(base, update)
    assert merged["characters"][0]["aliases"] == [
        {"src": "Perena", "tgt": "Perenna"}, {"src": "Sernine", "tgt": "Sernine"}, {"src": "Lupin", "tgt": "Lupin"}]
    assert len(conflicts) == 1 and "Cernine" in conflicts[0]
    assert base["characters"][0]["aliases"][0]["tgt"] is None


def _prompt_example(prompt):
    return json.loads(prompt.split("## Output in only JSON format")[1].split("```json\n")[1].split("\n```")[0])


def test_the_prompt_asks_for_every_spelling_and_no_shared_aliases(languages):
    from core.prompts import get_story_context_prompt
    prompt = get_story_context_prompt("120: Bonjour.", 120, 240, sc.empty_bible(), [], "c1")
    assert "one entry per spelling" in prompt and "several people" in prompt
    example = _prompt_example(prompt)
    assert all(alias["src"] != "Maman" for c in example["characters"] for alias in c["aliases"])
    assert all(120 <= n <= 240 for scene in example["scenes"] for n in scene["lines"])


def test_the_review_message_points_at_misheard_names():
    from core import pipeline
    assert "misheard" in pipeline.REVIEW_STORY_CONTEXT and "tgt_name" in pipeline.REVIEW_STORY_CONTEXT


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


# ------------------------------------------------------------------
# Name check: misheard spellings of known characters
# ------------------------------------------------------------------

def test_name_candidates_are_unknown_capitalised_words_never_written_in_lowercase():
    lines = ["Bonjour Babacar.", "Cerny.", "Mais je pars, bonjour et merci.", "mais non.",
             "Marie Dubois sourit.", "C'est Babacar !", "Et Babacar ?"]
    assert sc.name_candidates(lines, make_bible()) == [{"word": "Babacar", "lines": [1, 6]},
                                                       {"word": "Cerny", "lines": [2]}]


def test_name_candidates_are_capped_most_frequent_first():
    lines = ["voici Alpha.", "voici Bravo.", "voici Bravo.", "voici Charlie."]
    assert [c["word"] for c in sc.name_candidates(lines, sc.empty_bible(), limit=2)] == ["Bravo", "Alpha"]


def test_a_script_without_capital_letters_has_no_name_candidates():
    assert sc.name_candidates(["田中さん、Netflixを見た。", "ありがとうございます。"], sc.empty_bible()) == []


def test_the_name_check_adds_spellings_of_known_characters():
    bible = make_bible()
    lines = ["Bonjour Marie Dubwa.", "Voici Paul et Maman."]
    reply = {"aliases": [
        {"src": "Marie Dubwa", "id": "c1", "tgt": "Marie Dubois"},
        {"src": "Paul", "id": "c9", "tgt": "Paul"},          # no such character
        {"src": "Jean", "id": "c1", "tgt": "Jean"},          # not in the transcript
        {"src": "Maman", "id": "c2", "tgt": "Mom"},          # already an alias of c1
        {"src": "Marie Dubwa", "id": "c1", "tgt": "Marie"},  # already added
    ]}
    checked, notes = sc.apply_name_check(bible, reply, lines)
    assert checked["characters"][0]["aliases"] == [{"src": "Maman", "tgt": None},
                                                   {"src": "Marie Dubwa", "tgt": "Marie Dubois"}]
    assert checked["characters"][1] == bible["characters"][1]
    assert len(notes) == 5 and bible == make_bible()


@pytest.mark.parametrize("reply", [[], {"aliases": {}}, {"aliases": [{"src": "x", "id": "c1"}]},
                                   {"aliases": [{"src": " ", "id": "c1", "tgt": "x"}]}])
def test_a_malformed_name_check_reply_is_asked_again(reply):
    assert sc._valid_names(reply)["status"] == "error"


def _one_character_window():
    return {"synopsis": "s", "characters": [character("c1", "Babakar", "Babaka", "Babakar")],
            "scenes": [{"lines": [1, 2], "summary": "x", "characters": ["c1"]}], "glossary": []}


def test_the_build_ends_with_a_name_check(monkeypatch, languages):
    calls = fake_gpt(monkeypatch, [_one_character_window()],
                     names={"aliases": [{"src": "Babacar", "id": "c1", "tgt": "Babakar"}]})
    bible = sc.build_story_context(["Voici Babaka.", "voici Babacar."], [], 30000)
    assert [call["log_title"] for call in calls] == ["story_context", "story_context_names"]
    assert bible["characters"][0]["aliases"] == [{"src": "Babacar", "tgt": "Babakar"}]
    assert '"c1"' in calls[1]["prompt"] and "2: voici Babacar." in calls[1]["prompt"]
    assert "English" in calls[1]["prompt"]


def test_no_name_check_without_candidates(monkeypatch, languages):
    calls = fake_gpt(monkeypatch, [_one_character_window()], names={"aliases": []})
    sc.build_story_context(["Voici Babaka.", "voici."], [], 30000)
    assert len(calls) == 1


def test_a_name_capitalised_mid_sentence_is_a_candidate_even_if_once_in_lowercase():
    lines = ["Mais ton babacar, il était coupable.", "Et Babacar ?", "mais oui, et alors."]
    assert sc.name_candidates(lines, sc.empty_bible()) == [{"word": "Babacar", "lines": [2]}]


def test_name_candidates_seen_mid_sentence_come_first():
    lines = ["Regardez.", "Regardez !", "Sortez.", "voici Cerny."]
    assert [c["word"] for c in sc.name_candidates(lines, sc.empty_bible(), limit=1)] == ["Cerny"]


def test_the_name_check_prompt_keeps_the_translation_to_the_same_name(languages):
    from core.prompts import get_name_check_prompt
    prompt = get_name_check_prompt(make_bible()["characters"], [{"word": "Pellegrin", "lines": [1]}], ["Voici Pellegrin."])
    assert "1: Voici Pellegrin." in prompt and "never add a first name, surname or title" in prompt
