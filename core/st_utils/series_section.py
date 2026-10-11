"""The Series page: the episodes of one series, translated in order with a shared story bible."""
from pathlib import Path

import streamlit as st

from core import series
from core.st_utils.sidebar_setting import recognition_languages
from core.utils import load_key
from core.utils.onekeycleanup import cleanup
from translations.translations import translate as t


def _new_series_form():
    with st.form("new_series", clear_on_submit=True):
        name = st.text_input(t("Series name"), key="new_series_name")
        langs = recognition_languages(load_key("whisper.language"))
        langs.pop("Auto", None)
        configured = load_key("whisper.language")
        index = list(langs.values()).index(configured) if configured in langs.values() else 0
        source = st.selectbox(t("Recog Lang"), list(langs), index=index)
        target = st.text_input(t("Target Lang"), value=load_key("target_language"))
        if st.form_submit_button(t("Create series")):
            try:
                path = series.create_series(name, langs[source], target)
            except series.SeriesError as e:
                st.error(str(e))
                return
            st.session_state["series_name"] = path.name
            st.rerun()


def _episode_table(data):
    labels = {"pending": t("Pending"), "running": t("Running"), "done": t("Done"), "failed": t("Failed")}
    if not data["episodes"]:
        st.info(t("No episodes yet."))
        return
    st.dataframe([{t("Number"): e["number"], t("File"): e["file"], t("Status"): labels.get(e["status"], e["status"])}
                  for e in data["episodes"]], hide_index=True, width="stretch")


def _add_episodes(path):
    formats = load_key("allowed_video_formats") + load_key("allowed_audio_formats")
    # A new key after each add gives an empty uploader
    upload_round = st.session_state.get("_episode_upload_round", 0)
    files = st.file_uploader(t("Add episodes"), type=formats, accept_multiple_files=True,
                             help=t("Video or audio files of the episodes, added in the order of their names"),
                             key=f"episode_files_{upload_round}")
    count = len(files or [])
    if st.button(t("Add {count} episodes").replace("{count}", str(count)), disabled=not count,
                 type="primary", key="series_add_files"):
        try:
            for file in sorted(files, key=lambda f: series.natural_key(f.name)):
                series.add_episode(path, file.name, file.getbuffer())
        except Exception as e:
            st.error(str(e))
            return
        st.session_state["_episode_upload_round"] = upload_round + 1
        st.rerun()
    with st.form("add_episode_url", clear_on_submit=True):
        url = st.text_input(t("Or a video URL"))
        if st.form_submit_button(t("Add")) and url.strip():
            try:
                series.add_episode_from_url(path, url.strip())
            except Exception as e:
                st.error(str(e))
                return
            st.rerun()


def _renumber(path, data):
    pending = [e["number"] for e in data["episodes"] if e["status"] == "pending"]
    if not pending:
        return
    with st.expander(t("Change the number of a pending episode")):
        c1, c2, c3 = st.columns(3)
        old = c1.selectbox(t("Episode"), pending, key="renumber_old")
        new = c2.number_input(t("New number"), min_value=1, step=1, value=int(old), key="renumber_new")
        if c3.button(t("Change number"), key="renumber_button"):
            try:
                series.renumber_episode(path, old, int(new))
            except series.SeriesError as e:
                st.error(str(e))
                return
            st.rerun()


def _run(path, data, runner, control_panel, single_busy):
    if runner.is_active or runner.is_done:
        control_panel("_series_runner")
        return
    if single_busy:
        st.warning(t("A single video is being processed. Run the series when it is done."))
        return
    if series.output_holds_single_video():
        st.warning(t("`output/` holds a single video. Archive it before running the series."))
        if st.button(t("Archive it"), key="series_archive_single"):
            try:
                cleanup()
            except Exception as e:
                st.error(str(e))
                return
            st.rerun()
        return
    marker = series.active_episode()
    if marker and Path(marker["series"]) != path.resolve():
        st.warning(t("`output/` holds episode {number} of the series {name}. Finish it there first.")
                   .replace("{number}", str(marker["episode"])).replace("{name}", Path(marker["series"]).name))
        return
    pending = series.pending_episodes(data)
    if marker:
        st.info(t("Episode {number} is in `output/`. Running continues it.").replace("{number}", str(marker["episode"])))
        pending = [marker["episode"]] + [number for number in pending if number != marker["episode"]]
    c1, c2 = st.columns(2)
    if c1.button(t("Run next episode"), disabled=not pending, key="series_run_next"):
        runner.start(series.episode_steps(path, pending[:1]))
        st.rerun()
    if c2.button(t("Run all pending episodes"), disabled=not pending, key="series_run_all"):
        runner.start(series.episode_steps(path, pending))
        st.rerun()
    if not pending:
        st.caption(t("All episodes are done.") if data["episodes"] else t("Add episodes to run them."))
    done = [e["number"] for e in data["episodes"] if e["status"] == "done"]
    if done and not marker:
        with st.expander(t("Run a finished episode again")):
            number = st.selectbox(t("Episode"), done, key="rerun_number")
            if st.button(t("Run again"), key="series_rerun"):
                runner.start(series.episode_steps(path, [number]))
                st.rerun()


def _bible_view(path):
    try:
        bible = series.read_series_bible(path / "bible.json")
    except (OSError, ValueError) as e:
        st.error(f"{path / 'bible.json'}: {e}")
        return
    with st.expander(t("Story bible")):
        st.markdown(f"**{t('Characters')}**")
        if bible["characters"]:
            st.dataframe([{t("Name"): c["label"], t("In the transcript"): c["name"] or "",
                           t("Target name"): c["tgt_name"] or "",
                           t("Other spellings"): ", ".join(f"{a['src']} → {a['tgt']}" if a["tgt"] else a["src"]
                                                           for a in c["aliases"]),
                           t("Role"): c["role"]}
                          for c in bible["characters"]], hide_index=True, width="stretch")
        st.markdown(f"**{t('Episode summaries')}**")
        for e in bible["episodes"]:
            st.markdown(f"**{t('Episode')} {e['number']}**: {e['summary']}")
        st.caption(t("Edit `{path}` between episodes to change the bible. Edits made while an episode runs are "
                     "replaced when it finishes (a copy is kept in `snapshots/`): during an episode, edit its "
                     "story context at the review pause.")
                   .replace("{path}", str(Path(path) / "bible.json")))


def series_page(runner, control_panel, single_busy=False):
    """`single_busy`: a single video is being processed, so no episode may start."""
    st.header(t("Series"))
    names = series.list_series()
    with st.expander(t("New series"), expanded=not names):
        _new_series_form()
    if not names:
        return
    name = st.selectbox(t("Series"), names, key="series_name")
    path = Path(series.SERIES_ROOT) / name
    try:
        data = series.load_series(path)
    except (OSError, ValueError) as e:
        st.error(f"{path / 'series.json'}: {e}")
        return
    st.caption(f"{data['source_language']} → {data['target_language']}")
    _episode_table(data)
    _add_episodes(path)
    _renumber(path, data)
    _run(path, data, runner, control_panel, single_busy)
    _bible_view(path)
