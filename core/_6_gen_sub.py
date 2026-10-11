import pandas as pd
import json
import os
import re
from rich.panel import Panel
from rich.console import Console
import autocorrect_py as autocorrect
from core.utils import *
from core.utils.models import *
console = Console()

SUBTITLE_OUTPUT_CONFIGS = [ 
    ('src.srt', ['Source']),
    ('trans.srt', ['Translation']),
    ('src_trans.srt', ['Source', 'Translation']),
    ('trans_src.srt', ['Translation', 'Source'])
]

AUDIO_SUBTITLE_OUTPUT_CONFIGS = [
    ('src_subs_for_audio.srt', ['Source']),
    ('trans_subs_for_audio.srt', ['Translation'])
]

def convert_to_srt_format(start_time, end_time):
    """Convert time (in seconds) to the format: hours:minutes:seconds,milliseconds"""
    def seconds_to_hmsm(seconds):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        seconds = seconds % 60
        milliseconds = int(seconds * 1000) % 1000
        return f"{hours:02d}:{minutes:02d}:{int(seconds):02d},{milliseconds:03d}"

    start_srt = seconds_to_hmsm(start_time)
    end_srt = seconds_to_hmsm(end_time)
    return f"{start_srt} --> {end_srt}"

def remove_punctuation(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

def show_difference(str1, str2):
    """Show the difference positions between two strings"""
    min_len = min(len(str1), len(str2))
    diff_positions = []
    
    for i in range(min_len):
        if str1[i] != str2[i]:
            diff_positions.append(i)
    
    if len(str1) != len(str2):
        diff_positions.extend(range(min_len, max(len(str1), len(str2))))
    
    print("Difference positions:")
    print(f"Expected sentence: {str1}")
    print(f"Actual match: {str2}")
    print("Position markers: " + "".join("^" if i in diff_positions else " " for i in range(max(len(str1), len(str2)))))
    print(f"Difference indices: {diff_positions}")

def get_sentence_timestamps(df_words, df_sentences):
    time_stamp_list = []
    
    # Build complete string and position mapping
    full_words_str = ''
    position_to_word_idx = {}
    
    for idx, word in enumerate(df_words['text']):
        clean_word = remove_punctuation(word.lower())
        start_pos = len(full_words_str)
        full_words_str += clean_word
        for pos in range(start_pos, len(full_words_str)):
            position_to_word_idx[pos] = idx
    
    current_pos = 0
    for idx, sentence in df_sentences['Source'].items():
        clean_sentence = remove_punctuation(sentence.lower()).replace(" ", "")
        sentence_len = len(clean_sentence)

        # A line with nothing but punctuation has no words to match; place it after the loop
        if sentence_len == 0:
            time_stamp_list.append(None)
            continue

        match_found = False
        while current_pos <= len(full_words_str) - sentence_len:
            if full_words_str[current_pos:current_pos+sentence_len] == clean_sentence:
                start_word_idx = position_to_word_idx[current_pos]
                end_word_idx = position_to_word_idx[current_pos + sentence_len - 1]
                
                time_stamp_list.append((
                    float(df_words['start'][start_word_idx]),
                    float(df_words['end'][end_word_idx])
                ))
                
                current_pos += sentence_len
                match_found = True
                break
            current_pos += 1
            
        if not match_found:
            print(f"\n⚠️ Warning: No exact match found for sentence: {sentence}")
            show_difference(clean_sentence, 
                          full_words_str[current_pos:current_pos+len(clean_sentence)])
            print("\nOriginal sentence:", df_sentences['Source'][idx])
            raise ValueError("❎ No match found for sentence.")

    # Punctuation-only lines fill the gap between their neighbours
    for i, stamp in enumerate(time_stamp_list):
        if stamp is None:
            start = time_stamp_list[i-1][1] if i > 0 else 0.0
            following = next((s for s in time_stamp_list[i+1:] if s is not None), None)
            time_stamp_list[i] = (start, max(start, following[0]) if following else start)

    return time_stamp_list

# ------------
# speaker names: `[Name] ` before a subtitle whose speaker changes
# ------------

SPEAKER_NAMES_FILE = "output/log/speaker_names.json"  # the names the subtitles carry, for dubbing to remove

def speaker_prefixes(row_times, line_times, line_speakers, names, texts=None):
    """The `[Name] ` each subtitle row starts with, or "".

    A row takes the speaker of the sentence line whose time span holds the row's
    midpoint (else of the nearest line); `line_speakers` maps 1-based lines to
    their speaker ids. A name is shown when the speaker changes; a row without a
    speaker or with two shows none, and the next row with one speaker shows it again.
    An empty row of `texts` shows no name and leaves it to the next row.
    """
    prefixes, previous = [], None
    for row, (start, end) in enumerate(row_times):
        if texts is not None and not str(texts[row]).strip():
            prefixes.append("")
            continue
        middle = (start + end) / 2
        line = 1 + min(range(len(line_times)),
                       key=lambda i: max(line_times[i][0] - middle, middle - line_times[i][1], 0))
        ids = line_speakers.get(line, [])
        speaker = ids[0] if len(ids) == 1 else None
        prefixes.append(f"[{names[speaker]}] " if speaker and speaker != previous else "")
        previous = speaker
    return prefixes

def _speaker_bible():
    """The story context and its sentence lines when it says who speaks, else None."""
    if not os.path.exists(_4_1_STORY_CONTEXT):
        return None
    from core import story_context as sc
    lines = sc.read_lines(_3_2_SPLIT_BY_MEANING)
    bible = sc.read_bible(_4_1_STORY_CONTEXT, len(lines))
    return (bible, lines) if bible.get("speakers") else None

def _speaker_name(character):
    return character["tgt_name"] or character["label"]

def add_speaker_names(df_text, df_translate):
    """`df_translate` with `[Name] ` before the translations, when speaker names are on and known."""
    found = _speaker_bible() if load_key_or("speaker_names", False) else None
    if not found:
        if os.path.exists(SPEAKER_NAMES_FILE):
            os.remove(SPEAKER_NAMES_FILE)
        return df_translate
    bible, lines = found
    line_times = get_sentence_timestamps(df_text, pd.DataFrame({'Source': lines}))
    row_times = get_sentence_timestamps(df_text, df_translate)
    names = {c["id"]: _speaker_name(c) for c in bible["characters"]}
    speakers = {entry["line"]: entry["speakers"] for entry in bible["speakers"]}
    prefixes = speaker_prefixes(row_times, line_times, speakers, names, list(df_translate['Translation']))
    with open(SPEAKER_NAMES_FILE, 'w', encoding='utf-8') as f:
        json.dump(sorted(set(prefixes) - {""}), f, ensure_ascii=False, indent=2)
    return df_translate.assign(Translation=[p + t for p, t in zip(prefixes, df_translate['Translation'])])

def speaker_name_prefixes():
    """Every `[Name] ` the translated subtitles start with, for the steps that need their plain text."""
    try:
        with open(SPEAKER_NAMES_FILE, encoding='utf-8') as f:
            return set(json.load(f))
    except (OSError, ValueError):
        return set()

def strip_speaker_name(text, prefixes):
    return next((text[len(prefix):] for prefix in prefixes if text.startswith(prefix)), text)

def align_timestamp(df_text, df_translate, subtitle_output_configs: list, output_dir: str, for_display: bool = True):
    """Align timestamps and add a new timestamp column to df_translate"""
    df_trans_time = df_translate.copy()

    # Assign an ID to each word in df_text['text'] and create a new DataFrame
    words = df_text['text'].str.split(expand=True).stack().reset_index(level=1, drop=True).reset_index()
    words.columns = ['id', 'word']
    words['id'] = words['id'].astype(int)

    # Process timestamps ⏰
    time_stamp_list = get_sentence_timestamps(df_text, df_translate)
    df_trans_time['timestamp'] = time_stamp_list
    df_trans_time['duration'] = df_trans_time['timestamp'].apply(lambda x: x[1] - x[0])

    # Remove gaps 🕳️
    for i in range(len(df_trans_time)-1):
        delta_time = df_trans_time.loc[i+1, 'timestamp'][0] - df_trans_time.loc[i, 'timestamp'][1]
        if 0 < delta_time < 1:
            df_trans_time.at[i, 'timestamp'] = (df_trans_time.loc[i, 'timestamp'][0], df_trans_time.loc[i+1, 'timestamp'][0])

    # Convert start and end timestamps to SRT format
    df_trans_time['timestamp'] = df_trans_time['timestamp'].apply(lambda x: convert_to_srt_format(x[0], x[1]))

    # Polish subtitles: replace punctuation in Translation if for_display
    if for_display:
        df_trans_time['Translation'] = df_trans_time['Translation'].apply(lambda x: re.sub(r'[，。]', ' ', x).strip())

    # Output subtitles 📜
    def generate_subtitle_string(df, columns):
        return ''.join([f"{i+1}\n{row['timestamp']}\n{row[columns[0]].strip()}\n{row[columns[1]].strip() if len(columns) > 1 else ''}\n\n" for i, row in df.iterrows()]).strip()

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for filename, columns in subtitle_output_configs:
            subtitle_str = generate_subtitle_string(df_trans_time, columns)
            with open(os.path.join(output_dir, filename), 'w', encoding='utf-8') as f:
                f.write(subtitle_str)
    
    return df_trans_time

def gen_source_subtitles():
    """Transcription only: `src.srt` from the split sentences, without a translation."""
    from core._1_ytdlp import find_subtitle_file
    from core._5_split_sub import split_source_lines
    df_text = pd.read_excel(_2_CLEANED_CHUNKS)
    df_text['text'] = df_text['text'].str.strip('"').str.strip()
    with open(_3_2_SPLIT_BY_MEANING, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    # The subtitles of the user keep their lines
    df_source = pd.DataFrame({'Source': lines if find_subtitle_file() else split_source_lines(lines)})
    align_timestamp(df_text, df_source, [('src.srt', ['Source'])], _OUTPUT_DIR, for_display=False)
    console.print(Panel("[bold green]🎉📝 Source subtitles are ready: `output/src.srt`[/bold green]"))

# ✨ Beautify the translation
def clean_translation(x):
    if pd.isna(x):
        return ''
    cleaned = str(x).strip('。').strip('，')
    return autocorrect.format(cleaned)

def align_timestamp_main():
    df_text = pd.read_excel(_2_CLEANED_CHUNKS)
    df_text['text'] = df_text['text'].str.strip('"').str.strip()
    df_translate = pd.read_excel(_5_SPLIT_SUB)
    df_translate['Translation'] = df_translate['Translation'].apply(clean_translation)
    df_translate = add_speaker_names(df_text, df_translate)  # not in the subtitles for dubbing below
    
    align_timestamp(df_text, df_translate, SUBTITLE_OUTPUT_CONFIGS, _OUTPUT_DIR)
    console.print(Panel("[bold green]🎉📝 Subtitles generation completed! Please check in the `output` folder 👀[/bold green]"))

    # for audio
    df_translate_for_audio = pd.read_excel(_5_REMERGED) # use remerged file to avoid unmatched lines when dubbing
    df_translate_for_audio['Translation'] = df_translate_for_audio['Translation'].apply(clean_translation)
    
    align_timestamp(df_text, df_translate_for_audio, AUDIO_SUBTITLE_OUTPUT_CONFIGS, _AUDIO_DIR)
    console.print(Panel(f"[bold green]🎉📝 Audio subtitles generation completed! Please check in the `{_AUDIO_DIR}` folder 👀[/bold green]"))
    

if __name__ == '__main__':
    align_timestamp_main()