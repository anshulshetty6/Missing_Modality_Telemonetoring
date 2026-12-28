"""Page 1: Overview — System Command Centre."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import render_explanation_box, render_modality_card
from dashboard.state import get_effective_assessment_context
from dashboard.theme import (
    PALETTE,
    plotly_dark_layout,
    reliability_badge_html,
    render_card,
)
from src.history_db import fetch_history


def render_overview_page() -> None:
    st.title("System Command Centre")
    st.caption(
        "Real-time operational summary of physiological signal integrity, modality availability, "
        "and reliability-aware decision gating."
    )

    ctx = get_effective_assessment_context(prefer_simulation=True)
    ds = ctx["dataset_status"]
    rec = ctx["recording"]
    sqa = ctx["quality_reports"]
    rel = ctx["reliability"]
    win = ctx["active_window"]
    source_mode = ctx["source_mode"]

    if not ds["wesad_available"] and not ds["bidmc_available"]:
        st.warning(
            "No physiological dataset found in `data/raw/`. "
            "Place **WESAD** into `data/raw/WESAD/S2/S2.pkl` ... (see `data/README.md`). "
            "PULSE strictly never fabricates physiological waveforms."
        )
        return

    if source_mode == "Executed Simulation":
        sim_exec = ctx["sim_execution"]
        render_explanation_box(
            "Active Assessment Source",
            f"Displaying results from executed simulation <code>{sim_exec['sim_id']}</code> "
            f"({sim_exec['scenario_name']}) on Subject {sim_exec['subject_id']}. "
            "Reset or re-run in Failure Simulator to return to baseline.",
        )

    dataset_name = rec.source if rec is not None else ("WESAD" if ds["wesad_available"] else "BIDMC")
    n_subjects = ds["wesad_subject_count"] if ds["wesad_available"] else len(ds["bidmc_records"])
    active_subj = win.subject_id if win is not None else st.session_state.get("selected_subject", "—")

    # Top row: Dataset & Subject metrics
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    with r1c1:
        render_card("Dataset", dataset_name, f"{n_subjects} subjects available")
    with r1c2:
        dur_txt = f"{rec.duration_sec:.0f}s loaded" if rec is not None else "—"
        render_card("Active Subject", str(active_subj), dur_txt)
    with r1c3:
        if rel is not None:
            render_card(
                "Available Modalities",
                f"{rel.usable_count} / 3",
                f"Good: {len(rel.available_modalities)} • Degraded: {len(rel.degraded_modalities)}",
            )
        else:
            render_card("Available Modalities", "—", "No active window")
    with r1c4:
        if rel is not None:
            render_card(
                "Data Completeness",
                f"{rel.completeness * 100:.1f}%",
                f"Mean SQI: {rel.mean_quality_score:.2f} [0–1]",
            )
        else:
            render_card("Data Completeness", "—", "No active window")

    # Second row: Reliability & Prediction Permission
    r2c1, r2c2 = st.columns([2, 1])
    with r2c1:
        if rel is not None:
            st.markdown(
                f"""
                <div class="pulse-card">
                    <div class="pulse-card-label">Overall Reliability Decision ({source_mode})</div>
                    <div style="margin:6px 0;">{reliability_badge_html(rel.outcome)}</div>
                    <div class="pulse-card-sub">
                        Mean SQI: <strong>{rel.mean_quality_score:.3f}</strong> &bull;
                        Usable Modalities: <strong>{rel.usable_count}/3</strong> &bull;
                        Window: <strong>{win.start_sec:.1f}–{win.end_sec:.1f}s</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with r2c2:
        if rel is not None:
            perm_txt = "PERMITTED" if rel.prediction_permitted else "ABSTAINED"
            perm_sub = (
                "Evidence policy satisfied for experimental inference."
                if rel.prediction_permitted
                else "Insufficient sensor evidence — prediction withheld."
            )
            render_card("Prediction Permission", perm_txt, perm_sub)

    # Modality Cards
    st.subheader("Modality Integrity Snapshot")
    if sqa is not None and win is not None:
        m_cols = st.columns(3)
        for col, mod in zip(m_cols, ("ecg", "ppg", "acc")):
            with col:
                render_modality_card(mod=mod, fs_hz=win.fs.get(mod), report=sqa[mod])

        # Visualisations: Modality Quality Comparison & Data Completeness
        v_left, v_right = st.columns(2)
        with v_left:
            mods = ["ECG", "PPG", "ACC"]
            sqi_vals = [sqa[m].score for m in ("ecg", "ppg", "acc")]
            bar_colors = [
                PALETTE["healthy"] if v >= 0.75 else (PALETTE["warning"] if v >= 0.30 else PALETTE["critical"])
                for v in sqi_vals
            ]
            fig_sqi = go.Figure(
                go.Bar(
                    x=mods,
                    y=sqi_vals,
                    marker_color=bar_colors,
                    text=[f"{v:.2f}" for v in sqi_vals],
                    textposition="outside",
                    hovertemplate="%{x} SQI: %{y:.3f}<extra></extra>",
                )
            )
            fig_sqi.update_yaxes(range=[0, 1.12], title_text="SQI [0–1]")
            st.plotly_chart(
                plotly_dark_layout(fig_sqi, title="Modality Signal-Quality Index (SQI)", height=280),
                use_container_width=True,
            )

        with v_right:
            comp_vals = [(1.0 - sqa[m].missing_ratio) * 100.0 for m in ("ecg", "ppg", "acc")]
            miss_vals = [sqa[m].missing_ratio * 100.0 for m in ("ecg", "ppg", "acc")]
            fig_comp = go.Figure()
            fig_comp.add_trace(
                go.Bar(
                    name="Valid Data (%)",
                    y=mods,
                    x=comp_vals,
                    orientation="h",
                    marker_color=PALETTE["accent"],
                    hovertemplate="%{y} Valid: %{x:.1f}%<extra></extra>",
                )
            )
            fig_comp.add_trace(
                go.Bar(
                    name="Missing (%)",
                    y=mods,
                    x=miss_vals,
                    orientation="h",
                    marker_color=PALETTE["critical"],
                    hovertemplate="%{y} Missing: %{x:.1f}%<extra></extra>",
                )
            )
            fig_comp.update_layout(barmode="stack")
            fig_comp.update_xaxes(range=[0, 105], title_text="Completeness (%)")
            st.plotly_chart(
                plotly_dark_layout(fig_comp, title="Per-Modality Data Completeness", height=280),
                use_container_width=True,
            )

    # Warnings & Abstention Triggers
    if rel is not None and (rel.warnings or rel.abstention_reasons):
        st.subheader("System Warnings & Policy Notices")
        for w in rel.warnings:
            st.warning(w)
        for r in rel.abstention_reasons:
            st.error(f"Abstention trigger: {r}")

    # Recent Experiment Activity & Reliability Decisions
    st.subheader("Recent Experiment Activity & Reliability Decisions")
    events = fetch_history(limit=12)
    if events:
        df = pd.DataFrame(events)[
            ["id", "timestamp_utc", "event_type", "subject_id", "model_used", "outcome", "prediction"]
        ]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No saved experiments yet. Run a simulation or ML experiment to record genuine history.")
