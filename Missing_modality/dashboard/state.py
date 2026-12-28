"""Shared Streamlit session state management for genuine WESAD playback and executable simulations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from src.data_loader import (
    SubjectRecording,
    get_dataset_status,
    load_bidmc_record,
    load_wesad_subject,
)
from src.missing_modality import SimulationConfig
from src.preprocessing import SynchronisedWindow, segment_multimodal_recording
from src.reliability import ReliabilityPolicy, assess_reliability
from src.signal_quality import assess_window_quality


APP_VERSION = "v1.0.0"


def default_sim_execution() -> Dict[str, Any]:
    return {
        "status": "Not executed",
        "sim_id": None,
        "timestamp": None,
        "subject_id": None,
        "window_idx": None,
        "window_sec": None,
        "window_overlap": None,
        "scenario_name": None,
        "config": None,
        "genuine_window": None,
        "genuine_sqa": None,
        "sim_result": None,
        "sim_sqa": None,
        "sim_reliability": None,
        "error": None,
    }


def ensure_session_defaults() -> None:
    if "sim_config" not in st.session_state:
        st.session_state["sim_config"] = SimulationConfig()
    if "sim_scenario_name" not in st.session_state:
        st.session_state["sim_scenario_name"] = "All modalities available"
    if "sim_execution" not in st.session_state:
        st.session_state["sim_execution"] = default_sim_execution()
    if "window_sec" not in st.session_state:
        st.session_state["window_sec"] = 10.0
    if "window_overlap" not in st.session_state:
        st.session_state["window_overlap"] = 0.5
    if "selected_window_idx" not in st.session_state:
        st.session_state["selected_window_idx"] = 0
    if "reliability_policy" not in st.session_state:
        st.session_state["reliability_policy"] = ReliabilityPolicy()
    if "benchmark_results" not in st.session_state:
        st.session_state["benchmark_results"] = None


@st.cache_data(show_spinner=False)
def cached_load_wesad_windows(
    subject_id: str,
    wesad_root: str = "data/raw/WESAD",
    window_sec: float = 10.0,
    overlap: float = 0.5,
    max_duration_sec: float = 600.0,
) -> tuple[SubjectRecording, List[SynchronisedWindow]]:
    rec = load_wesad_subject(
        Path(wesad_root) / subject_id,
        acc_source="wrist",
        max_duration_sec=max_duration_sec,
    )
    windows = segment_multimodal_recording(
        rec, window_sec=window_sec, overlap=overlap, valid_labels=(1, 2, 3)
    )
    return rec, windows


@st.cache_data(show_spinner=False)
def cached_load_bidmc_windows(
    record_name: str,
    bidmc_root: str = "data/raw/BIDMC",
    window_sec: float = 10.0,
    overlap: float = 0.5,
) -> tuple[SubjectRecording, List[SynchronisedWindow]]:
    rec = load_bidmc_record(record_name, data_dir=bidmc_root)
    windows = segment_multimodal_recording(
        rec, window_sec=window_sec, overlap=overlap, valid_labels=()
    )
    return rec, windows


def get_genuine_window_context() -> Dict[str, Any]:
    """Return active genuine WESAD/BIDMC recording, windows, current window, SQA, and reliability."""
    ensure_session_defaults()
    status = get_dataset_status("data/raw")
    rec: Optional[SubjectRecording] = None
    windows: List[SynchronisedWindow] = []

    if status["wesad_available"]:
        subj = st.session_state.get("selected_subject", status["wesad_subjects"][0])
        if subj not in status["wesad_subjects"]:
            subj = status["wesad_subjects"][0]
        rec, windows = cached_load_wesad_windows(
            subj,
            window_sec=st.session_state["window_sec"],
            overlap=st.session_state["window_overlap"],
        )
    elif status["bidmc_available"]:
        rec_name = st.session_state.get("selected_subject", status["bidmc_records"][0])
        if rec_name not in status["bidmc_records"]:
            rec_name = status["bidmc_records"][0]
        rec, windows = cached_load_bidmc_windows(
            rec_name,
            window_sec=st.session_state["window_sec"],
            overlap=st.session_state["window_overlap"],
        )

    if not windows:
        return {
            "dataset_status": status,
            "recording": rec,
            "windows": [],
            "genuine_window": None,
            "quality_reports": None,
            "reliability": None,
        }

    idx = min(st.session_state["selected_window_idx"], len(windows) - 1)
    st.session_state["selected_window_idx"] = idx
    genuine_win = windows[idx]
    sqa = assess_window_quality(genuine_win)
    rel = assess_reliability(sqa, probabilities=None, policy=st.session_state["reliability_policy"])

    return {
        "dataset_status": status,
        "recording": rec,
        "windows": windows,
        "genuine_window": genuine_win,
        "quality_reports": sqa,
        "reliability": rel,
    }


def get_effective_assessment_context(prefer_simulation: bool = True) -> Dict[str, Any]:
    """Return assessment context from the latest executed simulation (if any) or genuine baseline."""
    genuine_ctx = get_genuine_window_context()
    sim_exec = st.session_state.get("sim_execution", default_sim_execution())

    if (
        prefer_simulation
        and sim_exec.get("status") == "Completed"
        and sim_exec.get("sim_sqa") is not None
    ):
        # Re-evaluate reliability with current ReliabilityPolicy so threshold changes reflect immediately
        sim_sqa = sim_exec["sim_sqa"]
        rel = assess_reliability(
            sim_sqa,
            probabilities=None,
            policy=st.session_state["reliability_policy"],
            provenance_map=sim_exec.get("provenance_map"),
            reconstruction_metrics=sim_exec.get("recon_metrics_map"),
        )
        return {
            **genuine_ctx,
            "source_mode": "Executed Simulation",
            "sim_execution": sim_exec,
            "active_window": sim_exec["sim_result"].window,
            "sim_result": sim_exec["sim_result"],
            "quality_reports": sim_sqa,
            "reliability": rel,
        }

    return {
        **genuine_ctx,
        "source_mode": "Genuine Baseline",
        "sim_execution": sim_exec,
        "active_window": genuine_ctx["genuine_window"],
        "sim_result": None,
    }


def get_active_window_context() -> Dict[str, Any]:
    """Backward-compatible helper returning effective context."""
    return get_effective_assessment_context(prefer_simulation=True)
