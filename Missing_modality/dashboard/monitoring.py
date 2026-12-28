"""Page 2: Signal Explorer — Synchronised Physiological Waveform Inspection."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import render_modality_card
from dashboard.state import get_genuine_window_context
from dashboard.theme import PALETTE, plotly_dark_layout
from src.data_loader import WESAD_LABEL_NAMES
from src.preprocessing import preprocess_acc, preprocess_ecg, preprocess_ppg


def _downsample_for_display(t: np.ndarray, y: np.ndarray, max_points: int = 2500) -> tuple[np.ndarray, np.ndarray]:
    """Downsample waveform for Plotly rendering without altering underlying data."""
    if len(t) <= max_points:
        return t, y
    step = max(1, len(t) // max_points)
    return t[::step], y[::step]


def _add_missing_regions(fig: go.Figure, t: np.ndarray, valid_mask: np.ndarray) -> None:
    """Highlight contiguous NaN/missing segments with subtle red shading."""
    invalid = ~valid_mask
    if not np.any(invalid):
        return
    in_seg = False
    start_t = 0.0
    for i, is_inv in enumerate(invalid):
        if is_inv and not in_seg:
            in_seg = True
            start_t = float(t[i])
        elif not is_inv and in_seg:
            in_seg = False
            fig.add_vrect(x0=start_t, x1=float(t[i]), fillcolor="rgba(248,113,113,0.18)", line_width=0)
    if in_seg:
        fig.add_vrect(x0=start_t, x1=float(t[-1]), fillcolor="rgba(248,113,113,0.18)", line_width=0)


def _signal_stats_dict(sig: np.ndarray) -> dict[str, str]:
    valid = sig[np.isfinite(sig)]
    valid_pct = (len(valid) / len(sig) * 100.0) if len(sig) > 0 else 0.0
    if len(valid) == 0:
        return {"Mean": "NaN", "Std": "NaN", "Min": "NaN", "Max": "NaN", "Valid": "0.0%"}
    return {
        "Mean": f"{np.mean(valid):.4f}",
        "Std": f"{np.std(valid):.4f}",
        "Min": f"{np.min(valid):.4f}",
        "Max": f"{np.max(valid):.4f}",
        "Valid": f"{valid_pct:.1f}%",
    }


def _build_1d_figure(
    raw: np.ndarray,
    filtered: Optional[np.ndarray],
    fs: float,
    start_sec: float,
    title: str,
    y_label: str,
    color_main: str,
    view_mode: str,
) -> go.Figure:
    t = start_sec + np.arange(len(raw)) / max(fs, 1.0)
    fig = go.Figure()

    if view_mode in ("Raw", "Compare Raw vs Filtered"):
        t_ds, raw_ds = _downsample_for_display(t, raw)
        fig.add_trace(
            go.Scatter(
                x=t_ds,
                y=raw_ds,
                mode="lines",
                name="Raw",
                line=dict(color=PALETTE["text_secondary"] if view_mode == "Compare Raw vs Filtered" else color_main, width=1.2),
                opacity=0.65 if view_mode == "Compare Raw vs Filtered" else 1.0,
            )
        )

    if view_mode in ("Filtered", "Compare Raw vs Filtered") and filtered is not None:
        t_ds, filt_ds = _downsample_for_display(t, filtered)
        fig.add_trace(
            go.Scatter(
                x=t_ds,
                y=filt_ds,
                mode="lines",
                name="Filtered",
                line=dict(color=color_main, width=1.5),
            )
        )

    _add_missing_regions(fig, t, np.isfinite(raw))
    fig.update_xaxes(title_text="Recording Time (s)")
    fig.update_yaxes(title_text=y_label)
    return plotly_dark_layout(fig, title=title, height=265)


def render_monitoring_page() -> None:
    st.title("Signal Explorer")
    st.caption("Inspect synchronised genuine physiological waveforms across Chest RespiBAN and Wrist Empatica E4.")

    ctx = get_genuine_window_context()
    ds = ctx["dataset_status"]
    windows = ctx["windows"]

    if not windows:
        st.warning("No dataset loaded. Please place WESAD in `data/raw/WESAD/` (see `data/README.md`).")
        return

    rec = ctx["recording"]
    win = ctx["genuine_window"]
    sqa = ctx["quality_reports"]

    # Navigation & window controls
    nav_c1, nav_c2, nav_c3, nav_c4, nav_c5 = st.columns([2, 1, 1, 1.5, 1.5])
    with nav_c1:
        if ds["wesad_available"]:
            subj_list = ds["wesad_subjects"]
            cur = st.session_state.get("selected_subject", subj_list[0])
            new_subj = st.selectbox("Subject", subj_list, index=subj_list.index(cur) if cur in subj_list else 0)
            if new_subj != cur:
                st.session_state["selected_subject"] = new_subj
                st.session_state["selected_window_idx"] = 0
                st.rerun()
    with nav_c2:
        if st.button("Prev Window", use_container_width=True, disabled=win.window_idx <= 0):
            st.session_state["selected_window_idx"] = max(0, win.window_idx - 1)
            st.rerun()
    with nav_c3:
        if st.button("Next Window", use_container_width=True, disabled=win.window_idx >= len(windows) - 1):
            st.session_state["selected_window_idx"] = min(len(windows) - 1, win.window_idx + 1)
            st.rerun()
    with nav_c4:
        lbl_txt = WESAD_LABEL_NAMES.get(win.label, "Unlabeled") if win.label is not None else "Unlabeled"
        st.metric("Condition Label", f"{lbl_txt} ({win.label})" if win.label is not None else "Unlabeled")
    with nav_c5:
        st.metric("Time Span", f"{win.start_sec:.1f}–{win.end_sec:.1f}s")

    idx = st.slider(
        "Window Index",
        min_value=0,
        max_value=len(windows) - 1,
        value=win.window_idx,
    )
    if idx != st.session_state["selected_window_idx"]:
        st.session_state["selected_window_idx"] = idx
        st.rerun()

    view_mode = st.radio(
        "Signal View Mode",
        ["Filtered", "Raw", "Compare Raw vs Filtered"],
        horizontal=True,
        index=0,
    )

    # Panel 1: ECG (700 Hz)
    st.subheader("1. Chest ECG (RespiBAN • 700 Hz)")
    c_sig, c_info = st.columns([3, 1])
    with c_info:
        render_modality_card("ecg", win.fs.get("ecg"), sqa["ecg"])
        if win.ecg is not None:
            st.dataframe(pd.DataFrame([_signal_stats_dict(win.ecg)]), use_container_width=True, hide_index=True)
    with c_sig:
        if win.ecg is not None:
            prep_ecg = preprocess_ecg(win.ecg, win.fs["ecg"])
            st.plotly_chart(
                _build_1d_figure(
                    raw=win.ecg,
                    filtered=prep_ecg.filtered,
                    fs=win.fs["ecg"],
                    start_sec=win.start_sec,
                    title=f"ECG Waveform — {win.subject_id} (display downsampled if >2500 pts)",
                    y_label="Amplitude (mV)",
                    color_main=PALETTE["accent"],
                    view_mode=view_mode,
                ),
                use_container_width=True,
            )
        else:
            st.error("ECG signal is absent in this recording.")

    # Panel 2: PPG / BVP (64 Hz)
    st.subheader("2. Wrist PPG / BVP (Empatica E4 • 64 Hz)")
    c_sig, c_info = st.columns([3, 1])
    with c_info:
        render_modality_card("ppg", win.fs.get("ppg"), sqa["ppg"])
        if win.ppg is not None:
            st.dataframe(pd.DataFrame([_signal_stats_dict(win.ppg)]), use_container_width=True, hide_index=True)
    with c_sig:
        if win.ppg is not None:
            prep_ppg = preprocess_ppg(win.ppg, win.fs["ppg"])
            st.plotly_chart(
                _build_1d_figure(
                    raw=win.ppg,
                    filtered=prep_ppg.filtered,
                    fs=win.fs["ppg"],
                    start_sec=win.start_sec,
                    title=f"PPG / BVP Waveform — {win.subject_id}",
                    y_label="BVP (a.u.)",
                    color_main=PALETTE["healthy"],
                    view_mode=view_mode,
                ),
                use_container_width=True,
            )
        else:
            st.error("PPG/BVP signal is absent in this recording.")

    # Panel 3: ACC (32 Hz)
    st.subheader(f"3. Wrist 3-Axis Accelerometer ({rec.acc_source.title()} • 32 Hz)")
    c_sig, c_info = st.columns([3, 1])
    with c_info:
        render_modality_card("acc", win.fs.get("acc"), sqa["acc"])
        if win.acc is not None:
            mag = np.linalg.norm(win.acc, axis=1)
            st.dataframe(pd.DataFrame([_signal_stats_dict(mag)]), use_container_width=True, hide_index=True)
    with c_sig:
        if win.acc is not None:
            prep_acc = preprocess_acc(win.acc, win.fs["acc"])
            acc_arr = prep_acc.filtered if (view_mode == "Filtered" and prep_acc.filtered is not None) else win.acc
            t_acc = win.start_sec + np.arange(len(acc_arr)) / max(win.fs["acc"], 1.0)
            fig_acc = go.Figure()
            for ax_i, (ax_name, col) in enumerate(
                [("X", PALETTE["accent"]), ("Y", PALETTE["healthy"]), ("Z", PALETTE["accent_secondary"])]
            ):
                fig_acc.add_trace(
                    go.Scatter(x=t_acc, y=acc_arr[:, ax_i], mode="lines", name=f"ACC {ax_name}", line=dict(color=col, width=1.3))
                )
            _add_missing_regions(fig_acc, t_acc, np.all(np.isfinite(win.acc), axis=1))
            fig_acc.update_xaxes(title_text="Recording Time (s)")
            fig_acc.update_yaxes(title_text="Acceleration (raw / g)")
            st.plotly_chart(
                plotly_dark_layout(fig_acc, title=f"3-Axis Accelerometer (X, Y, Z) — {win.subject_id}", height=265),
                use_container_width=True,
            )
        else:
            st.error("Accelerometer signal is absent in this recording.")

    # Download selected window as CSV
    st.divider()
    export_rows = {}
    if win.ecg is not None:
        export_rows["ecg_700hz"] = pd.Series(win.ecg)
    if win.ppg is not None:
        export_rows["ppg_64hz"] = pd.Series(win.ppg)
    if win.acc is not None:
        export_rows["acc_x_32hz"] = pd.Series(win.acc[:, 0])
        export_rows["acc_y_32hz"] = pd.Series(win.acc[:, 1])
        export_rows["acc_z_32hz"] = pd.Series(win.acc[:, 2])
    if export_rows:
        df_export = pd.DataFrame(export_rows)
        st.download_button(
            label=f"Download Window #{win.window_idx} ({win.subject_id}) as CSV",
            data=df_export.to_csv(index=False).encode("utf-8"),
            file_name=f"pulse_{win.subject_id}_win{win.window_idx}_{win.start_sec:.0f}s.csv",
            mime="text/csv",
        )
