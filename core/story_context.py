"""Story context: the story bible of a video (synopsis, characters, scenes, glossary).

The bible is built from the numbered lines of split_by_meaning.txt, reviewed by
the user like terminology.json, and gives each translation chunk the part of
the story it needs. Spec: docs/superpowers/specs/2026-10-10-story-context-and-series-design.md
"""
import copy
import json
import os
import re
from pathlib import Path

from core.prompts import get_name_check_prompt, get_story_context_prompt, get_story_synopsis_prompt
from core.utils import ask_gpt, check_cancel, load_key_or, rprint
from core.utils.config_utils import _spaced_word_char
from core.utils.models import _3_2_SPLIT_BY_MEANING, _4_1_STORY_CONTEXT, _4_1_TERMINOLOGY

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


def _aliases(aliases, owner):
    """Aliases as {"src", "tgt"}, one for each `src`; `tgt` is the fixed spelling in subtitles, or None.

    A plain text is an alias without a fixed spelling, such as "Maman", which is
    translated as a word (bibles of before this format only have those).
    """
    result = {}
    for alias in aliases:
        if isinstance(alias, str):
            alias = {"src": alias, "tgt": None}
        if not isinstance(alias, dict) or not isinstance(alias.get("src"), str):
            raise BibleError(f"Each alias of {owner} must be a text or an object with a `src`: {alias!r}")
        tgt = alias.get("tgt")
        if tgt is not None and not isinstance(tgt, str):
            raise BibleError(f"`tgt` of the alias {alias['src']!r} of {owner} must be a text or null")
        src = alias["src"].strip()
        if src and src not in result:
            result[src] = {"src": src, "tgt": tgt.strip() if tgt and tgt.strip() else None}
    return list(result.values())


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
    if not isinstance(aliases, list):
        raise BibleError(f"`aliases` of {result['id']} must be a list")
    result["aliases"] = _aliases(aliases, result["id"])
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


def _ids(value, what, ids):
    if not isinstance(value, list) or not all(isinstance(i, str) for i in value):
        raise BibleError(f"{what} must be a list of ids")
    unknown = [i for i in value if i not in ids]
    if unknown:
        raise BibleError(f"{what} names unknown characters: {', '.join(unknown)}")
    return value


def validate_speakers(entries, first, last, ids):
    """Who speaks each line, sorted by line; a repeated line keeps its first entry."""
    result = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise BibleError(f"Each entry of `speakers` must be an object: {entry!r}")
        line = entry.get("line")
        if not isinstance(line, int) or isinstance(line, bool) or not first <= line <= last:
            raise BibleError(f"`line` of a speakers entry must be a line number from {first} to {last}: {entry!r}")
        speakers = _ids(entry.get("speakers"), f"`speakers` of line {line}", ids)
        if len(speakers) > 2:
            raise BibleError(f"Line {line} has more than two speakers")
        to = _ids(entry.get("to") or [], f"`to` of line {line}", ids)
        if line not in result:
            result[line] = {"line": line, "speakers": speakers, **({"to": to} if to else {})}
    return [result[line] for line in sorted(result)]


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
    result = {**data, "version": data.get("version", 1), "synopsis": synopsis.strip(),
              "characters": characters, "scenes": scenes, "glossary": glossary}
    if "speakers" in data:  # written by the speaker step (core/speakers.py)
        try:
            result["speakers"] = validate_speakers(_list(data, "speakers"), first, last, set(ids))
        except BibleError as e:
            raise BibleError(f"{e}. Fix it, or delete the `speakers` section to detect the speakers again") from None
    return result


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
        aliases = {alias["src"]: alias for alias in old["aliases"]}
        for alias in new["aliases"]:
            known = aliases.get(alias["src"])
            if known is None:
                known = aliases[alias["src"]] = dict(alias)
                old["aliases"].append(known)
            elif known["tgt"] is None:
                known["tgt"] = alias["tgt"]
            elif alias["tgt"] is not None and alias["tgt"] != known["tgt"]:
                conflicts.append(f'{old["id"]} ({old["label"]}): kept alias "{known["src"]}" → "{known["tgt"]}", '
                                 f'ignored "{alias["tgt"]}"')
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
SPEAKER_RULE = ("Use who speaks each line, and to whom, for the speaker's pronouns, gender agreement, "
                "register and way of speaking.")


def derive_terminology(bible, custom_terms):
    """terminology.json of a video with story context: the names, the glossary and the custom terms.

    Of the aliases, only those of named characters with a fixed spelling become
    terms: "Maman" is translated as "Mom", not as the name of the character, and
    the chunk context tells the translator who it is.
    """
    terms = []
    for c in bible["characters"]:
        if c["name"]:
            terms.append({"src": c["name"], "tgt": c["tgt_name"], "note": c["role"] or c["label"]})
            terms += [{"src": a["src"], "tgt": a["tgt"], "note": f"Another name of {c['label']}"}
                      for a in c["aliases"] if a["tgt"]]
    terms +=[{"src": g["src"], "tgt": g["tgt"], "note": g["note"]} for g in bible["glossary"]]
    return {"theme": bible["synopsis"], "terms": terms + list(custom_terms)}


def _describe(character):
    details = [f'name "{character["name"]}" → "{character["tgt_name"]}"' if character["name"] else "never named"]
    if character["aliases"]:
        details.append("also called " + ", ".join(
            f'"{a["src"]}" → "{a["tgt"]}"' if a["tgt"] else a["src"] for a in character["aliases"]))
    if character["gender"] != "unknown":
        details.append(character["gender"])
    details += [f"{key}: {character[key]}" for key in TEXT_FIELDS if character[key]]
    return f"- {character['label']} ({character['id']}): " + "; ".join(details)


def _mentions(text, word):
    """Whether `text` contains `word`, ignoring case.

    In scripts written with spaces it must be a whole word ("Al" is not in
    "also"); in scripts without spaces any occurrence counts (田中 in 田中さん).
    """
    text, word = text.casefold(), word.casefold()
    start = text.find(word)
    while start != -1:
        end = start + len(word)
        before = start == 0 or not (_spaced_word_char(word[0]) and _spaced_word_char(text[start - 1]))
        after = end == len(text) or not (_spaced_word_char(word[-1]) and _spaced_word_char(text[end]))
        if before and after:
            return True
        start = text.find(word, start + 1)
    return False


def _who_speaks(bible, first, last):
    """The speakers of the lines `first`..`last` that have one, numbered from 1 as in the translation prompt."""
    names = {c["id"]: c["tgt_name"] or c["label"] for c in bible["characters"]}
    rows = []
    for entry in bible.get("speakers", []):
        if first <= entry["line"] <= last and entry["speakers"]:
            who = ", then ".join(names[i] for i in entry["speakers"])
            if entry.get("to"):
                who += " → " + ", ".join(names[i] for i in entry["to"])
            rows.append(f"{entry['line'] - first + 1}: {who}")
    return rows


def chunk_context(bible, first, last, text):
    """The "Content Summary" of the chunk of lines `first`..`last`, whose text is `text`.

    The characters are those of the scenes the chunk overlaps, those who speak or
    are spoken to in it, and the named characters whose name or alias the chunk
    contains.
    """
    scenes = [s for s in bible["scenes"] if s["lines"][0] <= last and s["lines"][1] >= first]
    present = {i for scene in scenes for i in scene["characters"]}
    present |= {i for entry in bible.get("speakers", []) if first <= entry["line"] <= last
                for i in entry["speakers"] + entry.get("to", [])}
    characters = [c for c in bible["characters"] if c["id"] in present or (
        c["name"] and any(_mentions(text, n) for n in (c["name"], *(a["src"] for a in c["aliases"]))))]
    parts = [f"Synopsis: {bible['synopsis']}"]
    if scenes:
        parts.append("Current scene: " + " / ".join(scene["summary"] for scene in scenes))
    if characters:
        parts.append("Characters:\n" + "\n".join(_describe(c) for c in characters))
        parts.append(CHARACTER_RULE)
    speaking = _who_speaks(bible, first, last)
    if speaking:
        parts.append("Who speaks (line numbers as in the subtitles):\n" + "\n".join(speaking))
        parts.append(SPEAKER_RULE)
    return "\n".join(parts)


DEFAULT_WINDOW = 30000


def empty_bible():
    return {"version": 1, "synopsis": "", "characters": [], "scenes": [], "glossary": []}


def numbered(lines, first, last):
    return "\n".join(f"{n}: {lines[n - 1]}" for n in range(first, last + 1))


def windows(lines, limit):
    """1-based ranges of lines whose numbered text fits in `limit` characters.

    A line longer than `limit` gets a range of its own.
    """
    ranges, first, size = [], 1, 0
    for number, line in enumerate(lines, 1):
        length = len(f"{number}: {line}\n")
        if size and size + length > limit:
            ranges.append((first, number - 1))
            first, size = number, 0
        size += length
    ranges.append((first, len(lines)))
    return ranges


def next_id(bible):
    numbers = [int(c["id"][1:]) for c in bible["characters"] if re.fullmatch(r"c\d+", c["id"])]
    return f"c{max(numbers, default=0) + 1}"


def _fill_known(reply, bible):
    """`reply` with the label and name its updates of known characters left out, taken from `bible`.

    The prompt asks for known characters only with new information, so a reply
    may carry nothing else.
    """
    if not isinstance(reply, dict) or not isinstance(reply.get("characters"), list):
        return reply
    known = {c["id"]: c for c in bible["characters"]}
    characters = []
    for character in reply["characters"]:
        old = known.get(character.get("id")) if isinstance(character, dict) and isinstance(character.get("id"), str) else None
        if old is not None:
            character = dict(character)
            if not character.get("label"):
                character["label"] = old["label"]
            if not character.get("name"):
                character["name"], character["tgt_name"] = old["name"], old["tgt_name"]
            elif not character.get("tgt_name") and character["name"] == old["name"]:
                character["tgt_name"] = old["tgt_name"]
        characters.append(character)
    return {**reply, "characters": characters}


def _read_part(reply, first, last, bible):
    """The reply for lines `first`..`last` as a validated bible; scenes may name the characters of `bible`."""
    return validate_bible(_fill_known(reply, bible), first, last, [c["id"] for c in bible["characters"]])


def _valid_part(first, last, bible):
    def valid(resp):
        try:
            _read_part(resp, first, last, bible)
        except BibleError as e:
            return {"status": "error", "message": str(e)}
        return {"status": "success", "message": "Story context completed"}
    return valid


def _valid_synopsis(resp):
    if isinstance(resp, dict) and isinstance(resp.get("synopsis"), str) and resp["synopsis"].strip():
        return {"status": "success", "message": "Synopsis completed"}
    return {"status": "error", "message": "`synopsis` must be a text"}


def build_story_context(lines, custom_terms, limit, base=None, previously=()):
    """The bible of the sentence `lines`, read by the LLM in windows of at most `limit` characters.

    Each window gets the characters and glossary found so far and its reply is
    merged into them; a last call writes the synopsis of the whole video when
    there was more than one window. `base` is the bible of a series whose
    characters and glossary the build starts from; `previously` tells the LLM
    what happened in earlier episodes.
    """
    if not lines:
        raise ValueError("There are no sentences to build the story context from")
    bible, synopses = empty_bible(), []
    if base:
        bible.update(characters=copy.deepcopy(base["characters"]), glossary=copy.deepcopy(base["glossary"]))
    parts = windows(lines, limit)
    for index, (first, last) in enumerate(parts, 1):
        check_cancel()
        rprint(f"📖 Reading the story: lines {first}-{last} ({index}/{len(parts)})")
        prompt = get_story_context_prompt(numbered(lines, first, last), first, last, bible, custom_terms,
                                          next_id(bible), previously)
        reply = ask_gpt(prompt, resp_type="json", valid_def=_valid_part(first, last, bible), log_title="story_context")
        part = _read_part(reply, first, last, bible)
        bible, conflicts = merge(bible, part)
        for conflict in conflicts:
            rprint(f"[yellow]⚠️ Story context: {conflict}[/yellow]")
        bible["scenes"] += part["scenes"]
        synopses.append(part["synopsis"])
    if len(synopses) == 1:
        bible["synopsis"] = synopses[0]
    else:
        reply = ask_gpt(get_story_synopsis_prompt(synopses), resp_type="json",
                        valid_def=_valid_synopsis, log_title="story_context_synopsis")
        bible["synopsis"] = reply["synopsis"].strip()
    check_cancel()
    bible = check_names(bible, lines)
    return validate_bible(bible, 1, len(lines))


# ------------------------------------------------------------------
# Name check: speech recognition spells a name differently from line to line
# ------------------------------------------------------------------

NAME_CANDIDATE_LIMIT = 100
_WORD = re.compile(r"[^\W\d_](?:[\w-]*\w)?")


def _cased(text):
    """Whether most letters of `text` have an upper and a lower case (no for Japanese, Chinese, Thai…)."""
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and 2 * sum(ch.lower() != ch.upper() for ch in letters) >= len(letters)


def _mid_sentence(line, start):
    before = line[:start].rstrip()
    return bool(before) and before[-1] not in ".!?…"


def name_candidates(lines, bible, limit=NAME_CANDIDATE_LIMIT):
    """Capitalised words of the transcript that the bible does not know: possibly misheard names.

    A word capitalised in the middle of a sentence is a candidate; one that is
    capitalised only at the start of sentences is a candidate only when it is
    never written in lowercase (else it is an ordinary word). Each candidate
    comes with its first two line numbers; those seen mid-sentence come first,
    then the most frequent.
    """
    if not _cased("".join(lines)):
        return []
    known = set()
    for c in bible["characters"]:
        for text in [c["label"], c["name"] or "", c["tgt_name"] or ""] + [a["src"] for a in c["aliases"]]:
            known.update(word.casefold() for word in _WORD.findall(text))
    for entry in bible["glossary"]:
        known.update(word.casefold() for word in _WORD.findall(entry["src"]))
    words = [(n, match.group(), _mid_sentence(line, match.start()))
             for n, line in enumerate(lines, 1) for match in _WORD.finditer(line)]
    lowercase = {word for _, word, _ in words if word.islower()}
    found, mid = {}, set()
    for n, word, in_sentence in words:
        if len(word) > 1 and word[0].isupper() and word.casefold() not in known:
            found.setdefault(word, []).append(n)
            if in_sentence:
                mid.add(word)
    found = {word: numbers for word, numbers in found.items() if word in mid or word.lower() not in lowercase}
    ranked = sorted(found.items(), key=lambda item: (item[0] not in mid, -len(item[1])))
    return [{"word": word, "lines": list(dict.fromkeys(numbers))[:2]} for word, numbers in ranked[:limit]]


def _valid_names(resp):
    entries = resp.get("aliases") if isinstance(resp, dict) else None
    if isinstance(entries, list) and all(
            isinstance(e, dict) and all(isinstance(e.get(k), str) and e[k].strip() for k in ("src", "id", "tgt"))
            for e in entries):
        return {"status": "success", "message": "Name check completed"}
    return {"status": "error", "message": "`aliases` must be a list of objects with the texts `src`, `id` and `tgt`"}


def apply_name_check(bible, reply, lines):
    """`bible` with the spellings of the name check as aliases, and a note on each entry of `reply`.

    An entry is kept only for a known character, a spelling found in the
    transcript, and a spelling that is not already a name or alias.
    """
    checked = copy.deepcopy(bible)
    characters = {c["id"]: c for c in checked["characters"]}
    transcript = "\n".join(lines)
    taken = {text.casefold() for c in checked["characters"]
             for text in [c["name"] or ""] + [a["src"] for a in c["aliases"]] if text}
    notes = []
    for entry in reply["aliases"]:
        src, id, tgt = (entry[key].strip() for key in ("src", "id", "tgt"))
        character = characters.get(id)
        if character is None:
            notes.append(f'ignored "{src}": there is no character {id}')
        elif src not in transcript:
            notes.append(f'ignored "{src}": it is not in the transcript')
        elif src.casefold() in taken:
            notes.append(f'ignored "{src}": it is already a name of a character')
        else:
            character["aliases"].append({"src": src, "tgt": tgt})
            taken.add(src.casefold())
            notes.append(f'"{src}" → {tgt} ({id}, {character["label"]})')
    return checked, notes


def check_names(bible, lines):
    """The bible with the misheard spellings of its characters found in `lines` added as aliases."""
    candidates = name_candidates(lines, bible)
    if not candidates or not bible["characters"]:
        return bible
    reply = ask_gpt(get_name_check_prompt(bible["characters"], candidates, lines), resp_type="json",
                    valid_def=_valid_names, log_title="story_context_names")
    checked, notes = apply_name_check(bible, reply, lines)
    for note in notes:
        rprint(f"🔎 Name check: {note}")
    return checked


def save_terminology(bible, custom_terms):
    with open(_4_1_TERMINOLOGY, "w", encoding="utf-8") as f:
        json.dump(derive_terminology(bible, custom_terms), f, ensure_ascii=False, indent=4)


def summarize(custom_terms, base=None, previously=()):
    """The summary step with story context: the bible, then terminology.json derived from it.

    An existing bible is kept, so the edits of a review survive a retry. `base`
    and `previously` come from the series of an episode (see build_story_context).
    """
    lines = read_lines(_3_2_SPLIT_BY_MEANING)
    if os.path.exists(_4_1_STORY_CONTEXT):
        bible = read_bible(_4_1_STORY_CONTEXT, len(lines))
    else:
        limit = int(load_key_or("story_context_window", DEFAULT_WINDOW))
        bible = build_story_context(lines, custom_terms, limit, base, previously)
        write_bible(_4_1_STORY_CONTEXT, bible)
    save_terminology(bible, custom_terms)
    rprint(f"💾 Story context saved to → `{_4_1_STORY_CONTEXT}`")
