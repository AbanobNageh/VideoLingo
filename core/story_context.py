"""Story context: the story bible of a video (synopsis, characters, scenes, glossary).

The bible is built from the numbered lines of split_by_meaning.txt, reviewed by
the user like terminology.json, and gives each translation chunk the part of
the story it needs. Spec: docs/superpowers/specs/2026-10-10-story-context-and-series-design.md
"""
import copy
import json
from pathlib import Path

GENDERS = ("male", "female", "unknown")
TEXT_FIELDS = ("role", "relationships", "speech")


class BibleError(ValueError):
    """A bible the pipeline can not use; the message says what to fix."""


def _list(data, key):
    value = data.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise BibleError(f"`{key}` must be a list")
    return value


def normalize_character(character):
    """A character with the defaults of its optional fields; raises BibleError."""
    if not isinstance(character, dict):
        raise BibleError(f"Each character must be an object: {character!r}")
    result = dict(character)  # keeps fields of later phases, such as `voice`
    for key in ("id", "label"):
        if not isinstance(result.get(key), str) or not result[key].strip():
            raise BibleError(f"Each character needs a `{key}`: {character!r}")
        result[key] = result[key].strip()
    for key in ("name", "tgt_name"):
        value = result.get(key)
        if value is not None and not isinstance(value, str):
            raise BibleError(f"`{key}` of {result['id']} must be a text or null")
        result[key] = value.strip() if value and value.strip() else None
    if result["name"] and not result["tgt_name"]:
        raise BibleError(f"{result['id']} has a `name` but no `tgt_name`")
    if not result["name"]:
        result["tgt_name"] = None
    aliases = result.get("aliases") or []
    if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
        raise BibleError(f"`aliases` of {result['id']} must be a list of texts")
    result["aliases"] = list(dict.fromkeys(alias.strip() for alias in aliases if alias.strip()))
    gender = str(result.get("gender") or "unknown").strip().lower()
    result["gender"] = gender if gender in GENDERS else "unknown"
    for key in TEXT_FIELDS:
        value = result.get(key) or ""
        if not isinstance(value, str):
            raise BibleError(f"`{key}` of {result['id']} must be a text")
        result[key] = value.strip()
    return result


def _glossary_entry(entry):
    if not isinstance(entry, dict):
        raise BibleError(f"Each glossary entry must be an object: {entry!r}")
    result = dict(entry)
    for key in ("src", "tgt"):
        if not isinstance(result.get(key), str) or not result[key].strip():
            raise BibleError(f"Each glossary entry needs a `{key}`: {entry!r}")
        result[key] = result[key].strip()
    note = result.get("note") or ""
    if not isinstance(note, str):
        raise BibleError(f"`note` of {result['src']} must be a text")
    result["note"] = note.strip()
    return result


def _scenes(scenes, first, last, ids):
    """Scenes sorted, clipped to `first`..`last` and without overlaps; empty ones are dropped."""
    parsed = []
    for scene in scenes:
        if not isinstance(scene, dict):
            raise BibleError(f"Each scene must be an object: {scene!r}")
        lines = scene.get("lines")
        if not (isinstance(lines, list) and len(lines) == 2
                and all(isinstance(n, int) and not isinstance(n, bool) for n in lines)):
            raise BibleError(f"`lines` of a scene must be [first, last]: {scene!r}")
        summary = scene.get("summary") or ""
        if not isinstance(summary, str):
            raise BibleError(f"`summary` of scene {lines} must be a text")
        present = scene.get("characters") or []
        if not isinstance(present, list) or not all(isinstance(i, str) for i in present):
            raise BibleError(f"`characters` of scene {lines} must be a list of ids")
        unknown = [i for i in present if i not in ids]
        if unknown:
            raise BibleError(f"Scene {lines} names unknown characters: {', '.join(unknown)}")
        parsed.append({**scene, "lines": [max(lines[0], first), min(lines[1], last)],
                       "summary": summary.strip(), "characters": present})
    parsed.sort(key=lambda scene: scene["lines"][0])
    result, end = [], first - 1
    for scene in parsed:
        start = max(scene["lines"][0], end + 1)
        if start > scene["lines"][1]:
            continue
        scene["lines"] = [start, scene["lines"][1]]
        result.append(scene)
        end = scene["lines"][1]
    return result


def validate_bible(data, first, last, known_ids=()):
    """A normalized copy of `data` for lines `first`..`last`; raises BibleError with what to fix.

    `known_ids` are characters of earlier parts that scenes may name.
    """
    if not isinstance(data, dict):
        raise BibleError("The story context must be a JSON object")
    synopsis = data.get("synopsis")
    if not isinstance(synopsis, str):
        raise BibleError("`synopsis` must be a text")
    characters = [normalize_character(c) for c in _list(data, "characters")]
    ids = [c["id"] for c in characters]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise BibleError(f"Character ids are used twice: {', '.join(duplicates)}")
    glossary = [_glossary_entry(entry) for entry in _list(data, "glossary")]
    scenes = _scenes(_list(data, "scenes"), first, last, set(ids) | set(known_ids))
    return {**data, "version": data.get("version", 1), "synopsis": synopsis.strip(),
            "characters": characters, "scenes": scenes, "glossary": glossary}


def read_lines(path):
    """The sentence lines of split_by_meaning.txt, read as the translation reads them."""
    return Path(path).read_text(encoding="utf-8").strip().split("\n")


def read_bible(path, line_count):
    return validate_bible(json.loads(Path(path).read_text(encoding="utf-8")), 1, line_count)


def write_bible(path, bible):
    Path(path).write_text(json.dumps(bible, ensure_ascii=False, indent=2), encoding="utf-8")


def bible_error(path, line_count):
    """What is wrong with the bible file, or None when the pipeline can use it."""
    try:
        read_bible(path, line_count)
    except (OSError, ValueError) as e:
        return str(e)
    return None


def merge(base, update):
    """`base` with the characters and glossary of `update`, and the proposals it refused.

    Both are validated bibles. Names and glossary translations are locked once
    set: only a character without a name can get one. Synopsis and scenes of
    `base` stay as they are.
    """
    merged = copy.deepcopy(base)
    conflicts = []
    characters = {c["id"]: c for c in merged["characters"]}
    for new in update["characters"]:
        old = characters.get(new["id"])
        if old is None:
            old = characters[new["id"]] = copy.deepcopy(new)
            merged["characters"].append(old)
            continue
        if old["name"] is None:
            old["name"], old["tgt_name"] = new["name"], new["tgt_name"]
        elif new["name"] is not None and (new["name"], new["tgt_name"]) != (old["name"], old["tgt_name"]):
            conflicts.append(f'{old["id"]} ({old["label"]}): kept "{old["name"]}" → "{old["tgt_name"]}", '
                             f'ignored "{new["name"]}" → "{new["tgt_name"]}"')
        old["aliases"] += [alias for alias in new["aliases"] if alias not in old["aliases"]]
        if new["gender"] != "unknown":
            old["gender"] = new["gender"]
        for key in TEXT_FIELDS:
            if new[key]:
                old[key] = new[key]
        for key, value in new.items():
            old.setdefault(key, copy.deepcopy(value))
    glossary = {entry["src"]: entry for entry in merged["glossary"]}
    for entry in update["glossary"]:
        old = glossary.get(entry["src"])
        if old is None:
            old = glossary[entry["src"]] = dict(entry)
            merged["glossary"].append(old)
        elif entry["tgt"] != old["tgt"]:
            conflicts.append(f'"{old["src"]}": kept "{old["tgt"]}", ignored "{entry["tgt"]}"')
        if not old["note"] and entry["note"]:
            old["note"] = entry["note"]
    return merged, conflicts


CHARACTER_RULE = ("Use the gender, relationships and speech of these characters to choose pronouns, "
                  "gender agreement and the level of formality, and write their names as given after →.")


def derive_terminology(bible, custom_terms):
    """terminology.json of a video with story context: the names, the glossary and the custom terms.

    Aliases are left out: "Maman" is translated as "Mom", not as the name of the
    character. The chunk context tells the translator who an alias is.
    """
    terms = [{"src": c["name"], "tgt": c["tgt_name"], "note": c["role"] or c["label"]}
             for c in bible["characters"] if c["name"]]
    terms += [{"src": g["src"], "tgt": g["tgt"], "note": g["note"]} for g in bible["glossary"]]
    return {"theme": bible["synopsis"], "terms": terms + list(custom_terms)}


def _describe(character):
    details = [f'name "{character["name"]}" → "{character["tgt_name"]}"' if character["name"] else "never named"]
    if character["aliases"]:
        details.append("also called " + ", ".join(character["aliases"]))
    if character["gender"] != "unknown":
        details.append(character["gender"])
    details += [f"{key}: {character[key]}" for key in TEXT_FIELDS if character[key]]
    return f"- {character['label']} ({character['id']}): " + "; ".join(details)


def chunk_context(bible, first, last, text):
    """The "Content Summary" of the chunk of lines `first`..`last`, whose text is `text`.

    The characters are those of the scenes the chunk overlaps, and the named
    characters whose name or alias the chunk contains.
    """
    scenes = [s for s in bible["scenes"] if s["lines"][0] <= last and s["lines"][1] >= first]
    present = {i for scene in scenes for i in scene["characters"]}
    lowered = text.lower()
    characters = [c for c in bible["characters"] if c["id"] in present or (
        c["name"] and any(n.lower() in lowered for n in (c["name"], *c["aliases"])))]
    parts = [f"Synopsis: {bible['synopsis']}"]
    if scenes:
        parts.append("Current scene: " + " / ".join(scene["summary"] for scene in scenes))
    if characters:
        parts.append("Characters:\n" + "\n".join(_describe(c) for c in characters))
        parts.append(CHARACTER_RULE)
    return "\n".join(parts)
