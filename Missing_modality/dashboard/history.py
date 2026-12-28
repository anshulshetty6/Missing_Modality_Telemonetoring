"""Page 7: Research Centre — Experiment History, Comparison, Export & Report Generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from dashboard.components import render_explanation_box
from dashboard.experiments import _load_saved_results
from dashboard.state import get_genuine_window_context
from src.history_db import clear_history, fetch_history


def _parse_json_col(val: Any) -> Dict[str, Any]:
    if isinstance(val, dict):
        return val
    if not val:
        return {}
    try:
        return json.loads(val)
    except Exception:
        return {}


def _generate_research_report(row: Dict[str, Any], bench: Dict[str, Any] | None) -> str:
    miss_cfg = _parse_json_col(row.get("missing_config"))
    qual_sum = _parse_json_col(row.get("quality_summary"))
    metrics = _parse_json_col(row.get("metrics_json"))

    lines = [
        "# PULSE — Experiment Research Report",
        "",
        f"**Experiment ID:** {row.get('id')}  ",
        f"**Timestamp (UTC):** {row.get('timestamp_utc')}  ",
        f"**Event Type:** {row.get('event_type')}  ",
        f"**Dataset:** {row.get('dataset_source') or 'WESAD'}  ",
        f"**Subject(s):** {row.get('subject_id')}  ",
        f"**Model / Pipeline:** {row.get('model_used')}  ",
        f"**Outcome:** {row.get('outcome')}  ",
        f"**Prediction / Status:** {row.get('prediction')}  ",
        "",
        "## 1. Configuration",
        "```json",
        json.dumps(miss_cfg, indent=2),
        "```",
        "",
        "## 2. Methodology",
        "- Genuine WESAD recordings (ECG @ 700 Hz, PPG/BVP @ 64 Hz, ACC @ 32 Hz) are preserved unaltered.",
        "- Independent per-modality Signal Quality Assessment (SQI) evaluates missingness, flatlines, discontinuities, and spectral integrity.",
        "- Reliability Engine separates technical sensor sufficiency from predictive confidence.",
        "",
        "## 3. Observed Signal Quality & Metrics",
    ]
    if qual_sum:
        lines.append("### Modality Quality Summary")
        lines.append("```json")
        lines.append(json.dumps(qual_sum, indent=2))
        lines.append("```")
    if metrics:
        lines.append("### Recorded Metrics")
        lines.append("```json")
        lines.append(json.dumps(metrics, indent=2))
        lines.append("```")
    if bench and row.get("event_type") == "ml_benchmark":
        lines.extend(
            [
                "",
                f"### Active ML Benchmark Context ({bench['backbone']} | {bench['cv_mode'].upper()})",
                f"- Subjects: {bench['n_subjects']}, Windows: {bench['n_samples']}",
                f"- Classes: {bench['classes']}",
            ]
        )

    lines.extend(
        [
            "",
            "## 4. Limitations & Scope",
            "- Academic research prototype; not clinically validated for diagnosis or treatment.",
            "- Heuristic SQI and threshold-based reliability gating require dataset-specific validation before deployment.",
        ]
    )
    return "\n".join(lines)


def render_history_page() -> None:
    st.title("Research Centre")
    st.caption(
        "Persistent SQLite experiment archive, side-by-side experiment comparison, "
        "multi-format Export Centre, and structured Research Report Generator."
    )

    c1, c2 = st.columns([3, 1])
    with c1:
        limit = st.slider("Max Records to Load", 10, 500, 100, 10)
    with c2:
        st.write("")
        if st.button("Clear History", use_container_width=True):
            clear_history()
            st.success("Experiment history cleared.")
            st.rerun()

    rows = fetch_history(limit=limit)
    if not rows:
        st.info("No saved experiments yet. Save a simulation in **Failure Simulator** or run an experiment in **ML Laboratory**.")
        return

    # 1. Experiment History Table
    st.subheader("1. Experiment History")
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # 2. Experiment Comparison
    st.divider()
    st.subheader("2. Experiment Comparison")
    id_options = [r["id"] for r in rows]
    default_sel = id_options[:2] if len(id_options) >= 2 else id_options
    sel_ids = st.multiselect("Select 2 or more Experiments to Compare", id_options, default=default_sel)

    if len(sel_ids) >= 2:
        comp_rows: List[Dict[str, Any]] = []
        for r in rows:
            if r["id"] not in sel_ids:
                continue
            q = _parse_json_col(r.get("quality_summary"))
            m = _parse_json_col(r.get("metrics_json"))
            cfg = _parse_json_col(r.get("missing_config"))
            comp_rows.append(
                {
                    "ID": r["id"],
                    "Type": r["event_type"],
                    "Subject": r["subject_id"],
                    "Scenario": cfg.get("scenario", "—"),
                    "ECG SQI": q.get("ecg", {}).get("score", "—"),
                    "PPG SQI": q.get("ppg", {}).get("score", "—"),
                    "ACC SQI": q.get("acc", {}).get("score", "—"),
                    "Completeness": m.get("completeness", "—"),
                    "Outcome": r["outcome"],
                    "Prediction / Metric": r["prediction"],
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("Select at least 2 experiment IDs to view a side-by-side comparison.")

    # 3. Research Report Generator
    st.divider()
    st.subheader("3. Research Report Generator")
    rep_id = st.selectbox("Select Experiment for Structured Report", id_options)
    sel_row = next(r for r in rows if r["id"] == rep_id)
    bench = _load_saved_results()
    report_md = _generate_research_report(sel_row, bench)
    with st.expander("Preview Generated Research Report", expanded=False):
        st.markdown(report_md)
    st.download_button(
        label=f"Download Research Report (Experiment #{rep_id}.md)",
        data=report_md.encode("utf-8"),
        file_name=f"pulse_research_report_exp_{rep_id}.md",
        mime="text/markdown",
    )

    # 4. Export Centre
    st.divider()
    st.subheader("4. Export Centre")
    ex_c1, ex_c2, ex_c3, ex_c4 = st.columns(4)
    with ex_c1:
        st.download_button(
            label="Export History (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="pulse_experiment_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ex_c2:
        st.download_button(
            label="Export History (JSON)",
            data=json.dumps(rows, indent=2).encode("utf-8"),
            file_name="pulse_experiment_history.json",
            mime="application/json",
            use_container_width=True,
        )
    with ex_c3:
        if bench is not None:
            st.download_button(
                label="Export ML Metrics (JSON)",
                data=json.dumps(bench["results"], indent=2).encode("utf-8"),
                file_name="pulse_ml_metrics.json",
                mime="application/json",
                use_container_width=True,
            )
        else:
            st.button("Export ML Metrics (JSON)", disabled=True, use_container_width=True)
    with ex_c4:
        g_ctx = get_genuine_window_context()
        g_win = g_ctx.get("genuine_window")
        if g_win is not None and g_win.ecg is not None:
            win_df = pd.DataFrame({"ecg_700hz": pd.Series(g_win.ecg)})
            if g_win.ppg is not None:
                win_df["ppg_64hz"] = pd.Series(g_win.ppg)
            st.download_button(
                label=f"Export Window ({g_win.subject_id})",
                data=win_df.to_csv(index=False).encode("utf-8"),
                file_name=f"pulse_window_{g_win.subject_id}_{g_win.window_idx}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.button("Export Active Window", disabled=True, use_container_width=True)
