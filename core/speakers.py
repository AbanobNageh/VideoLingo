"""Speaker detection: who speaks each sentence line of a video with story context.

An audio LLM hears each piece of the video and reads its lines; without audio a
text LLM decides from the dialogue alone. The result is the `speakers` section of
story_context.json, used by the translation and the subtitles.
Spec: docs/superpowers/specs/2026-10-11-speaker-detection-design.md
"""
import os
import subprocess

import pandas as pd

from core.prompts import get_speaker_prompt
from core.story_context import BibleError, read_bible, read_lines, validate_bible, validate_speakers, write_bible
from core.task_runner import StopTask
from core.utils import ask_gpt, check_cancel, load_key_or, rprint
from core.utils.models import (_2_CLEANED_CHUNKS, _3_2_SPLIT_BY_MEANING, _4_1_STORY_CONTEXT, _RAW_AUDIO_FILE,
                               _VOCAL_AUDIO_FILE)

SPEAKER_PIECE_LINES = 70
PREVIOUS_LINES = 10
AUDIO_PAD = 1.0  # seconds of audio before the first and after the last line of a piece
DEFAULT_MODEL = "google/gemini-3.8-flash"


def pieces(count, size=SPEAKER_PIECE_LINES):
    """1-based ranges of `size` lines covering `count` lines."""
    return [(first, min(first + size - 1, count)) for first in range(1, count + 1, size)]


def audio_window(times, first, last, pad=AUDIO_PAD):
    """Start and end in seconds of the audio of lines `first`..`last`; `times` are the lines' (start, end)."""
    return max(0.0, times[first - 1][0] - pad), times[last - 1][1] + pad


def audio_source():
    """The vocals when Demucs separated them, else the audio of the video, or None."""
    return next((path for path in (_VOCAL_AUDIO_FILE, _RAW_AUDIO_FILE) if os.path.exists(path)), None)


def cut_audio(path, start, end):
    """The audio of `path` from `start` to `end` seconds as mono MP3, small enough for a request."""
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{start:.3f}', '-i', str(path), '-t', f'{end - start:.3f}', '-vn',
           '-ac', '1', '-ar', '16000', '-b:a', '32k', '-f', 'mp3', 'pipe:1']
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def line_times(lines):
    """(start, end) of each sentence line, matched to the word timings as the subtitles are."""
    from core._6_gen_sub import get_sentence_timestamps
    df_words = pd.read_excel(_2_CLEANED_CHUNKS)
    df_words['text'] = df_words['text'].str.strip('"').str.strip()
    return get_sentence_timestamps(df_words, pd.DataFrame({'Source': lines}))


_EMPTY_IDS = ("", None, [])


def _tidy(entries):
    """The entries of a reply without the empty ids a model writes for "someone unknown" ("", [], null).

    A line whose speakers include someone unknown has unknown speakers: ["c1", ""]
    is not c1 alone.
    """
    def speakers(value):
        if not isinstance(value, list):
            return value if value else []
        return [] if any(i in _EMPTY_IDS for i in value) else value

    def to(value):
        return [i for i in value if i not in _EMPTY_IDS] if isinstance(value, list) else value if value else []
    return [{**entry, "speakers": speakers(entry.get("speakers")), "to": to(entry.get("to"))}
            if isinstance(entry, dict) else entry for entry in entries]


def valid_reply(first, last, ids):
    def valid(resp):
        entries = resp.get("lines") if isinstance(resp, dict) else None
        if not isinstance(entries, list):
            return {"status": "error", "message": "`lines` must be a list"}
        try:
            validate_speakers(_tidy(entries), first, last, ids)
        except BibleError as e:
            return {"status": "error", "message": str(e)}
        return {"status": "success", "message": "Speakers completed"}
    return valid


def read_reply(resp, first, last, ids):
    """One entry for each line `first`..`last`; the lines the reply left out have no speakers."""
    decided = {entry["line"]: entry for entry in validate_speakers(_tidy(resp["lines"]), first, last, ids)}
    return [decided.get(n, {"line": n, "speakers": []}) for n in range(first, last + 1)]


def _ask_piece(bible, lines, first, last, decided, audio):
    """The speakers of lines `first`..`last`, and whether the request with audio failed.

    `audio` = (source, line times, model, reasoning), or None to ask without audio.
    """
    ids = {c["id"] for c in bible["characters"]}
    scenes = [s["summary"] for s in bible["scenes"] if s["lines"][0] <= last and s["lines"][1] >= first]
    previous = [(e["line"], lines[e["line"] - 1], ", ".join(e["speakers"])) for e in decided[-PREVIOUS_LINES:]]
    valid = valid_reply(first, last, ids)
    if audio:
        source, times, model, reasoning = audio
        start, end = audio_window(times, first, last)
        piece = [(n, lines[n - 1], times[n - 1][0] - start) for n in range(first, last + 1)]
        try:
            clip = cut_audio(source, start, end)
            reply = ask_gpt(get_speaker_prompt(bible["characters"], scenes, previous, piece, True), resp_type="json",
                            valid_def=valid, log_title="speakers", model=model, audio=(clip, "mp3"),
                            reasoning=reasoning)
            return read_reply(reply, first, last, ids), False
        except StopTask:
            raise
        except Exception as e:
            rprint(f"[yellow]⚠️ Speakers of lines {first}-{last}: the request with audio failed ({e}). "
                   f"This and the next lines are decided without audio.[/yellow]")
    piece = [(n, lines[n - 1], None) for n in range(first, last + 1)]
    reply = ask_gpt(get_speaker_prompt(bible["characters"], scenes, previous, piece, False), resp_type="json",
                    valid_def=valid, log_title="speakers")
    return read_reply(reply, first, last, ids), bool(audio)


def _audio_settings(lines):
    """(source, line times, model, reasoning) for requests with audio, or None for text only."""
    model = str(load_key_or("speaker_model", DEFAULT_MODEL) or "").strip()
    if not model:
        rprint("🗣️ No `speaker_model`: speakers are decided from the text only")
        return None
    source = audio_source()
    if source is None:
        rprint("[yellow]⚠️ Speakers: no audio file in output/audio, deciding from the text only[/yellow]")
        return None
    try:
        times = line_times(lines)
    except Exception as e:
        rprint(f"[yellow]⚠️ Speakers: the lines could not be timed ({e}), deciding from the text only[/yellow]")
        return None
    reasoning = str(load_key_or("speaker_reasoning", "low") or "").strip() or None
    return source, times, model, reasoning


def detect_speakers():
    """The `speakers` section of story_context.json, when speaker detection is on.

    An existing section is kept (a retry costs nothing); delete it, or empty it, to detect again.
    """
    if not load_key_or("speaker_detection", False):
        return
    if not os.path.exists(_4_1_STORY_CONTEXT):
        rprint("[yellow]⚠️ Speaker detection needs the story context: turn on Story context to use it[/yellow]")
        return
    lines = read_lines(_3_2_SPLIT_BY_MEANING)
    bible = read_bible(_4_1_STORY_CONTEXT, len(lines))
    if bible.get("speakers"):
        rprint(f"🗣️ Speakers are already in `{_4_1_STORY_CONTEXT}`")
        return
    if not bible["characters"]:
        rprint("🗣️ The story context has no characters: there are no speakers to detect")
        return
    audio = _audio_settings(lines)
    decided = []
    parts = pieces(len(lines))
    for index, (first, last) in enumerate(parts, 1):
        check_cancel()
        rprint(f"🗣️ Who speaks: lines {first}-{last} ({index}/{len(parts)})")
        entries, audio_failed = _ask_piece(bible, lines, first, last, decided, audio)
        decided += entries
        if audio_failed:  # a model or provider that refuses audio would cost the same retries on every piece
            audio = None
    write_bible(_4_1_STORY_CONTEXT, validate_bible({**bible, "speakers": decided}, 1, len(lines)))
    rprint(f"💾 Speakers saved to → `{_4_1_STORY_CONTEXT}`")
