"""Main Streamlit application for PULSE — Physiological Intelligence & Reliability Platform."""

from __future__ import annotations

import streamlit as st

from dashboard.components import (
    render_disclaimer,
    render_global_header,
    render_sidebar_brand,
)
from dashboard.experiments import render_experiments_page
from dashboard.history import render_history_page
from dashboard.monitoring import render_monitoring_page
from dashboard.overview import render_overview_page
from dashboard.reliability_page import render_reliability_page
from dashboard.simulator import render_simulator_page
from dashboard.state import (
    APP_VERSION,
    ensure_session_defaults,
    get_genuine_window_context,
)
from dashboard.theme import inject_theme
from dashboard.uncertainty_page import render_uncertainty_page
from src.data_loader import get_dataset_status


st.set_page_config(
    page_title="PULSE — Physiological Intelligence & Reliability Platform",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
ensure_session_defaults()

PAGES = {
    "Overview": render_overview_page,
    "Signal Explorer": render_monitoring_page,
    "Failure Simulator": render_simulator_page,
    "Reliability Engine": render_reliability_page,
    "ML Laboratory": render_experiments_page,
    "Trust & Uncertainty": render_uncertainty_page,
    "Research Centre": render_history_page,
}

with st.sidebar:
    render_sidebar_brand(APP_VERSION)

    st.markdown("### Navigation")
    selected_page = st.radio(
        "Navigation",
        list(PAGES.keys()),
        label_visibility="collapsed",
        key="nav_page",
    )

    st.divider()
    st.markdown("### Dataset & Playback")
    ds = get_dataset_status("data/raw")
    if ds["wesad_available"]:
        st.success(f"WESAD Ready ({ds['wesad_subject_count']} subjects)")
        current_subj = st.session_state.get("selected_subject", ds["wesad_subjects"][0])
        if current_subj not in ds["wesad_subjects"]:
            current_subj = ds["wesad_subjects"][0]
        st.session_state["selected_subject"] = st.selectbox(
            "Active Subject",
            ds["wesad_subjects"],
            index=ds["wesad_subjects"].index(current_subj),
        )
        ds_status_text = f"WESAD ({ds['wesad_subject_count']} subjects)"
    elif ds["bidmc_available"]:
        st.info(f"BIDMC Ready ({len(ds['bidmc_records'])} records)")
        current_rec = st.session_state.get("selected_subject", ds["bidmc_records"][0])
        if current_rec not in ds["bidmc_records"]:
            current_rec = ds["bidmc_records"][0]
        st.session_state["selected_subject"] = st.selectbox(
            "Active Record",
            ds["bidmc_records"],
            index=ds["bidmc_records"].index(current_rec),
        )
        ds_status_text = f"BIDMC ({len(ds['bidmc_records'])} records)"
    else:
        st.warning("No dataset in `data/raw/`.")
        ds_status_text = "Not Loaded"

    st.session_state["window_sec"] = st.select_slider(
        "Window Duration (s)",
        options=[5.0, 10.0, 15.0, 20.0, 30.0],
        value=float(st.session_state.get("window_sec", 10.0)),
    )
    st.session_state["window_overlap"] = st.select_slider(
        "Window Overlap",
        options=[0.0, 0.25, 0.5, 0.75],
        value=float(st.session_state.get("window_overlap", 0.5)),
    )

    st.divider()
    st.caption(f"PULSE {APP_VERSION} • Academic Research Prototype")

# Global Header + Disclaimer
genuine_ctx = get_genuine_window_context()
g_win = genuine_ctx.get("genuine_window")
active_subj_str = st.session_state.get("selected_subject", "None")
if g_win is not None:
    win_str = f"#{g_win.window_idx} ({g_win.start_sec:.1f}–{g_win.end_sec:.1f}s)"
else:
    win_str = "No window"

render_global_header(
    page_name=selected_page,
    active_subject=active_subj_str,
    dataset_status_text=ds_status_text,
    window_text=win_str,
)
render_disclaimer()

PAGES[selected_page]()
