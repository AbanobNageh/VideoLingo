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
