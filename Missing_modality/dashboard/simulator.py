"""Page 3: Executable Failure Simulator — Missing-Modality & Degradation Workspace."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import render_explanation_box
from dashboard.state import (
    cached_load_wesad_windows,
    default_sim_execution,
    get_genuine_window_context,
)
from dashboard.theme import (
    PALETTE,
    execution_status_badge_html,
    plotly_dark_layout,
    quality_badge_html,
    reliability_badge_html,
    render_card,
)
from src.history_db import log_event
from src.missing_modality import (
    DegradationType,
    ModalitySimulationConfig,
    SimulationConfig,
    simulate_missing_and_degradation,
)
from src.reconstruction import (
    MODEL_TYPE_LABELS,
    compute_reconstruction_metrics,
    load_reconstruction_bundle,
    reconstruct_window,
)
from src.preprocessing import preprocess_acc, preprocess_ecg, preprocess_ppg
from src.reliability import ReliabilityAssessment, assess_reliability
from src.signal_quality import ModalityQualityReport, assess_window_quality
from src.unified_engine import load_unified_engine, reconstruct_with_unified_engine
from src.demo_reconstruction import (
    DEMO_LABEL,
    SIMILARITY_PRESETS,
    _get_preprocessed_reference,
    run_demo_reconstruction_scenario,
)


SIMULATOR_PRESETS: Dict[str, Dict[str, Any]] = {
    "All modalities available": {
        "ecg": (True, DegradationType.NONE, 0.0),
        "ppg": (True, DegradationType.NONE, 0.0),
        "acc": (True, DegradationType.NONE, 0.0),
    },
    "ECG completely missing": {
        "ecg": (False, DegradationType.NONE, 0.0),
        "ppg": (True, DegradationType.NONE, 0.0),
        "acc": (True, DegradationType.NONE, 0.0),
    },
    "PPG completely missing": {
        "ecg": (True, DegradationType.NONE, 0.0),
        "ppg": (False, DegradationType.NONE, 0.0),
        "acc": (True, DegradationType.NONE, 0.0),
    },
    "ACC completely missing": {
        "ecg": (True, DegradationType.NONE, 0.0),
        "ppg": (True, DegradationType.NONE, 0.0),
        "acc": (False, DegradationType.NONE, 0.0),
    },
    "Two modalities missing (PPG only)": {
        "ecg": (False, DegradationType.NONE, 0.0),
        "ppg": (True, DegradationType.NONE, 0.0),
        "acc": (False, DegradationType.NONE, 0.0),
    },
    "All modalities unavailable": {
        "ecg": (False, DegradationType.NONE, 0.0),
        "ppg": (False, DegradationType.NONE, 0.0),
        "acc": (False, DegradationType.NONE, 0.0),
    },
    "Gaussian noise": {
        "ecg": (True, DegradationType.GAUSSIAN_NOISE, 0.70),
        "ppg": (True, DegradationType.GAUSSIAN_NOISE, 0.70),
        "acc": (True, DegradationType.NONE, 0.0),
    },
    "Amplitude reduction": {
        "ecg": (True, DegradationType.AMPLITUDE_REDUCTION, 0.85),
        "ppg": (True, DegradationType.AMPLITUDE_REDUCTION, 0.85),
        "acc": (True, DegradationType.NONE, 0.0),
    },
    "Signal dropout": {
        "ecg": (True, DegradationType.SIGNAL_DROPOUT, 0.60),
        "ppg": (True, DegradationType.NONE, 0.0),
        "acc": (True, DegradationType.NONE, 0.0),
    },
    "Flatline": {
        "ecg": (True, DegradationType.FLATLINE, 0.85),
        "ppg": (True, DegradationType.NONE, 0.0),
        "acc": (True, DegradationType.NONE, 0.0),
    },
    "Random missing segments": {
        "ecg": (True, DegradationType.RANDOM_MISSING_SEGMENTS, 0.60),
        "ppg": (True, DegradationType.RANDOM_MISSING_SEGMENTS, 0.50),
        "acc": (True, DegradationType.NONE, 0.0),
    },
    "Invalid/corrupted signal": {
        "ecg": (True, DegradationType.INVALID_CORRUPTED, 0.75),
        "ppg": (True, DegradationType.NONE, 0.0),
        "acc": (True, DegradationType.NONE, 0.0),
    },
    "Custom scenario": None,
}


def _build_decision_explanation(
    sqa: Dict[str, ModalityQualityReport],
    rel: ReliabilityAssessment,
) -> str:
    parts = []
    for mod in ("ecg", "ppg", "acc"):
        parts.append(f"{mod.upper()} is {sqa[mod].status.value} (SQI={sqa[mod].score:.2f}, missing={sqa[mod].missing_ratio*100:.1f}%)")
    summary = "; ".join(parts) + "."
    if rel.prediction_permitted:
        return f"{summary} The configured reliability policy permits {rel.outcome.value.lower()}."
    reasons = " ".join(rel.abstention_reasons)
    return f"{summary} Experimental prediction is withheld ({rel.outcome.value}): {reasons}"


def _downsample(t: np.ndarray, y: np.ndarray, max_pts: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    if len(t) <= max_pts:
        return t, y
    step = max(1, len(t) // max_pts)
    return t[::step], y[::step]


def _plot_before_after(
    orig: np.ndarray,
    sim: np.ndarray | None,
    fs: float,
    start_sec: float,
    mod_label: str,
    is_acc: bool = False,
) -> go.Figure:
    orig_1d = np.linalg.norm(orig, axis=1) if is_acc else orig
    t = start_sec + np.arange(len(orig_1d)) / max(fs, 1.0)
    t_ds, orig_ds = _downsample(t, orig_1d)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_ds,
            y=orig_ds,
            mode="lines",
            name="Original (Genuine)",
            line=dict(color=PALETTE["accent"], width=1.3),
            opacity=0.8,
        )
    )
    if sim is not None:
        sim_1d = np.linalg.norm(sim, axis=1) if is_acc else sim
        t_s_ds, sim_ds = _downsample(t, sim_1d)
        fig.add_trace(
            go.Scatter(
                x=t_s_ds,
                y=sim_ds,
                mode="lines",
                name="Simulated (Degraded)",
                line=dict(color=PALETTE["warning"], width=1.5),
            )
        )
    else:
        fig.add_annotation(
            text="SIMULATED: MODALITY COMPLETELY REMOVED (UNAVAILABLE)",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color=PALETTE["critical"], size=13),
            bgcolor="rgba(11,18,32,0.85)",
            bordercolor=PALETTE["critical"],
            borderpad=6,
        )

    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Magnitude" if is_acc else "Amplitude")
    return plotly_dark_layout(fig, title=f"{mod_label} — Original vs Simulated (Clearly Labeled)", height=250)


def _apply_preset_to_widget_state(preset_name: str) -> None:
    spec = SIMULATOR_PRESETS.get(preset_name)
    if spec is None:
        return
    for mod in ("ecg", "ppg", "acc"):
        en, deg, sev = spec[mod]
        st.session_state[f"sim_en_{mod}"] = en
        st.session_state[f"sim_deg_{mod}"] = deg.value
        st.session_state[f"sim_sev_{mod}"] = float(sev)


def render_simulator_page() -> None:
    st.title("Failure Simulator")
    st.caption(
        "Single central workspace for missing-modality failure simulation and cross-modal physiological signal reconstruction."
    )
    st.subheader("Failure Simulation")
    st.caption(
        "Select unavailable modalities and configure the failure scenario, then press RUN SIMULATION "
        "to execute the full quality-assessment and reliability pipeline on genuine WESAD data."
    )

    genuine_ctx = get_genuine_window_context()
    ds = genuine_ctx["dataset_status"]
    windows = genuine_ctx["windows"]

    if not windows:
        st.warning("No dataset loaded in `data/raw/`. Place WESAD in `data/raw/WESAD/` to run simulations.")
        return

    # 1. Target Subject & Window + Scenario Preset
    top_c1, top_c2, top_c3, top_c4 = st.columns([1.2, 1.5, 2.0, 1.0])
    with top_c1:
        if ds["wesad_available"]:
            subj_list = ds["wesad_subjects"]
            cur_subj = st.session_state.get("selected_subject", subj_list[0])
            sim_subj = st.selectbox("Subject", subj_list, index=subj_list.index(cur_subj) if cur_subj in subj_list else 0)
            if sim_subj != cur_subj:
                st.session_state["selected_subject"] = sim_subj
                st.session_state["selected_window_idx"] = 0
                st.rerun()
        else:
            sim_subj = st.session_state.get("selected_subject", "Unknown")

    with top_c2:
        win_idx = st.number_input(
            f"Window Index (0–{len(windows) - 1})",
            min_value=0,
            max_value=len(windows) - 1,
            value=min(int(st.session_state["selected_window_idx"]), len(windows) - 1),
            step=1,
        )
        if int(win_idx) != st.session_state["selected_window_idx"]:
            st.session_state["selected_window_idx"] = int(win_idx)
            st.rerun()

    with top_c3:
        preset_names = list(SIMULATOR_PRESETS.keys())
        cur_preset = st.session_state.get("sim_scenario_name", preset_names[0])
        selected_preset = st.selectbox(
            "Scenario Preset",
            preset_names,
            index=preset_names.index(cur_preset) if cur_preset in preset_names else 0,
            key="sim_preset_select",
        )
        if selected_preset != cur_preset:
            st.session_state["sim_scenario_name"] = selected_preset
            if selected_preset != "Custom scenario":
                _apply_preset_to_widget_state(selected_preset)
            st.rerun()

    with top_c4:
        seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=99999,
            value=int(st.session_state["sim_config"].seed),
        )

    st.divider()

    # 2. Per-modality sensor configuration
    deg_options = [d.value for d in DegradationType]
    cols = st.columns(3)
    updated_mods: Dict[str, ModalitySimulationConfig] = {}

    for col, mod in zip(cols, ("ecg", "ppg", "acc")):
        cur_mod_cfg: ModalitySimulationConfig = getattr(st.session_state["sim_config"], mod)
        if f"sim_en_{mod}" not in st.session_state:
            st.session_state[f"sim_en_{mod}"] = cur_mod_cfg.enabled
        if f"sim_deg_{mod}" not in st.session_state:
            st.session_state[f"sim_deg_{mod}"] = cur_mod_cfg.degradation.value
        if f"sim_sev_{mod}" not in st.session_state:
            st.session_state[f"sim_sev_{mod}"] = float(cur_mod_cfg.severity)

        with col:
            st.markdown(f"#### {mod.upper()} Sensor")
            enabled = st.toggle(f"Enable {mod.upper()}", key=f"sim_en_{mod}")
            deg_val = st.selectbox(
                "Degradation Mode",
                deg_options,
                key=f"sim_deg_{mod}",
                disabled=not enabled,
            )
            sev = st.slider(
                "Severity",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key=f"sim_sev_{mod}",
                disabled=not enabled or deg_val == DegradationType.NONE.value,
            )
            if enabled and deg_val in (
                DegradationType.SIGNAL_DROPOUT.value,
                DegradationType.RANDOM_MISSING_SEGMENTS.value,
            ):
                approx_miss = (0.15 + 0.70 * sev) * 100 if deg_val == DegradationType.SIGNAL_DROPOUT.value else (0.10 + 0.65 * sev) * 100
                st.caption(f"Target missingness: ~{approx_miss:.0f}% (governed by severity)")
            elif not enabled:
                st.caption("Modality will be completely removed (100% missing).")

            updated_mods[mod] = ModalitySimulationConfig(
                enabled=bool(enabled),
                degradation=DegradationType(deg_val),
                severity=float(sev),
            )

    current_cfg = SimulationConfig(
        ecg=updated_mods["ecg"],
        ppg=updated_mods["ppg"],
        acc=updated_mods["acc"],
        seed=int(seed),
    )
    st.session_state["sim_config"] = current_cfg

    # Reconstruction integration controls
    rc1, rc2, rc3 = st.columns([1.2, 1.8, 1.4])
    with rc1:
        enable_recon = st.toggle(
            "Enable Reconstruction",
            value=True,
            help="When a single modality is disabled, pass the remaining available modalities to a trained reconstruction model.",
        )
    with rc2:
        sim_arch_labels = {"unified_multimodal_engine": "Unified Shared Multimodal Engine (Masked-Modality)", **MODEL_TYPE_LABELS}
        recon_arch = st.selectbox(
            "Reconstruction Architecture",
            list(sim_arch_labels.keys()),
            format_func=lambda k: sim_arch_labels[k],
            disabled=not enable_recon,
        )
    with rc3:
        recon_mode = st.selectbox(
            "Model Scope",
            ["Cross-Subject (LOSO)", "Calibrated (This Subject)"],
            disabled=not enable_recon,
        )

    # 3. Action Controls: RUN SIMULATION, RESET, SAVE, EXPORT
    st.divider()
    sim_exec = st.session_state["sim_execution"]
    btn_c1, btn_c2, btn_c3, btn_c4, status_c = st.columns([1.6, 1.2, 1.3, 1.3, 1.6])

    with btn_c1:
        run_clicked = st.button("RUN SIMULATION", type="primary", use_container_width=True)
    with btn_c2:
        reset_clicked = st.button("RESET SIMULATION", use_container_width=True)
    with btn_c3:
        save_disabled = sim_exec.get("status") != "Completed"
        save_clicked = st.button("SAVE EXPERIMENT", use_container_width=True, disabled=save_disabled)
    with btn_c4:
        if sim_exec.get("status") == "Completed":
            export_payload = {
                "simulation_id": sim_exec["sim_id"],
                "timestamp": sim_exec["timestamp"],
                "subject_id": sim_exec["subject_id"],
                "window_idx": sim_exec["window_idx"],
                "scenario": sim_exec["scenario_name"],
                "seed": sim_exec["config"].seed,
                "completeness": sim_exec["sim_reliability"].completeness,
                "mean_sqi": sim_exec["sim_reliability"].mean_quality_score,
                "reliability_outcome": sim_exec["sim_reliability"].outcome.value,
                "prediction_permitted": sim_exec["sim_reliability"].prediction_permitted,
                "modalities": {
                    m: {
                        "status": sim_exec["sim_sqa"][m].status.value,
                        "sqi": sim_exec["sim_sqa"][m].score,
                        "missing_pct": round(sim_exec["sim_sqa"][m].missing_ratio * 100.0, 2),
                        "condition": sim_exec["sim_result"].conditions[m].value,
                    }
                    for m in ("ecg", "ppg", "acc")
                },
            }
            st.download_button(
                "EXPORT RESULTS",
                data=json.dumps(export_payload, indent=2).encode("utf-8"),
                file_name=f"{sim_exec['sim_id']}.json",
                mime="application/json",
                use_container_width=True,
            )
        else:
            st.button("EXPORT RESULTS", use_container_width=True, disabled=True)

    with status_c:
        st.markdown(
            f"<div style='padding-top:6px;'>Status: {execution_status_badge_html(sim_exec['status'])}</div>",
            unsafe_allow_html=True,
        )

    if reset_clicked:
        st.session_state["sim_scenario_name"] = "All modalities available"
        _apply_preset_to_widget_state("All modalities available")
        st.session_state["sim_config"] = SimulationConfig(seed=42)
        st.session_state["sim_execution"] = default_sim_execution()
        st.rerun()

    if run_clicked:
        st.session_state["sim_execution"]["status"] = "Running"
        try:
            with st.spinner("Executing simulation pipeline on genuine WESAD window..."):
                # Step 1-2: Retrieve selected real recording & window
                if ds["wesad_available"]:
                    _, fresh_windows = cached_load_wesad_windows(
                        sim_subj,
                        window_sec=st.session_state["window_sec"],
                        overlap=st.session_state["window_overlap"],
                    )
                    genuine_win = fresh_windows[min(int(win_idx), len(fresh_windows) - 1)]
                else:
                    genuine_win = genuine_ctx["genuine_window"]

                # Step 3-5: Copy & apply degradation without mutating original
                genuine_sqa = assess_window_quality(genuine_win)
                sim_result = simulate_missing_and_degradation(genuine_win, current_cfg)

                # Step 6-11: Recalculate SQA, missingness, optional cross-modal reconstruction, completeness, reliability
                sim_sqa = assess_window_quality(sim_result.window)

                # Step 6b: Cross-modal reconstruction for disabled modalities (strictly NO target leakage)
                recon_outputs: Dict[str, Any] = {}
                provenance_map: Dict[str, str] = {}
                recon_metrics_map: Dict[str, Dict[str, float]] = {}
                disabled_mods = [m for m in ("ecg", "ppg", "acc") if not getattr(current_cfg, m).enabled]

                if enable_recon and len(disabled_mods) == 1:
                    target_mod = disabled_mods[0]
                    use_unified = recon_arch == "unified_multimodal_engine"
                    if use_unified:
                        u_bundle = load_unified_engine()
                        bundle = None
                    else:
                        u_bundle = None
                        cal_arg = genuine_win.subject_id if recon_mode.startswith("Calibrated") else None
                        bundle = load_reconstruction_bundle(target_mod, recon_arch, calibration_subject=cal_arg)
                    if (use_unified and u_bundle is None) or (not use_unified and bundle is None):
                        scope_txt = "unified engine" if use_unified else (f"calibrated for {cal_arg}" if cal_arg else "cross-subject LOSO")
                        recon_outputs[target_mod] = {
                            "status": "MODEL_NOT_TRAINED",
                            "message": f"MODEL NOT TRAINED: No saved {sim_arch_labels[recon_arch]} ({scope_txt}) model for {target_mod.upper()}.",
                        }
                    else:
                        try:
                            # sim_result.window already has target_mod == None (never exposes genuine target!)
                            r_res = (
                                reconstruct_with_unified_engine(sim_result.window, target_mod, u_bundle)
                                if use_unified
                                else reconstruct_window(sim_result.window, bundle)
                            )
                            # Evaluate against separate genuine reference only
                            raw_ref = getattr(genuine_win, target_mod)
                            ref_sig = None
                            m_dict: Dict[str, float] = {}
                            if raw_ref is not None:
                                fs_ref = float(genuine_win.fs[target_mod])
                                if target_mod == "ecg":
                                    prep = preprocess_ecg(raw_ref, fs=fs_ref)
                                    ref_sig = prep.filtered if prep.filtered is not None else raw_ref
                                elif target_mod == "ppg":
                                    prep = preprocess_ppg(raw_ref, fs=fs_ref)
                                    ref_sig = prep.filtered if prep.filtered is not None else raw_ref
                                else:
                                    arr = np.asarray(raw_ref, dtype=np.float64)
                                    ref_sig = np.linalg.norm(arr, axis=1) if (arr.ndim == 2 and arr.shape[1] == 3) else arr.reshape(-1)
                                m_obj = compute_reconstruction_metrics(ref_sig, r_res.reconstructed_signal, fs=fs_ref)
                                m_dict = {
                                    "mae": m_obj.mae,
                                    "rmse": m_obj.rmse,
                                    "pearson_r": m_obj.pearson_r,
                                    "r2": m_obj.r2,
                                    "snr_db": m_obj.snr_db,
                                    "std_ratio": m_obj.std_ratio,
                                    "lag_sec": m_obj.lag_sec,
                                }
                                recon_metrics_map[target_mod] = m_dict
                            provenance_map[target_mod] = "reconstructed"
                            recon_outputs[target_mod] = {
                                "status": "COMPLETED",
                                "model_id": r_res.model_id,
                                "model_type": r_res.model_type,
                                "input_modalities": r_res.input_modalities,
                                "reconstructed_signal": r_res.reconstructed_signal,
                                "reference_signal": ref_sig,
                                "native_fs": r_res.native_fs,
                                "common_fs": r_res.common_fs,
                                "metrics": m_dict,
                                "warnings": r_res.warnings,
                            }
                        except Exception as r_exc:
                            recon_outputs[target_mod] = {
                                "status": "FAILED",
                                "message": f"Reconstruction failed: {r_exc}",
                            }

                sim_rel = assess_reliability(
                    sim_sqa,
                    probabilities=None,
                    policy=st.session_state["reliability_policy"],
                    provenance_map=provenance_map,
                    reconstruction_metrics=recon_metrics_map,
                )

                now_utc = datetime.now(timezone.utc)
                sim_id = f"SIM-{now_utc.strftime('%Y%m%d-%H%M%S')}-{current_cfg.seed}"

                # Step 12: Store execution results in session state
                st.session_state["sim_execution"] = {
                    "status": "Completed",
                    "sim_id": sim_id,
                    "timestamp": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "subject_id": genuine_win.subject_id,
                    "window_idx": genuine_win.window_idx,
                    "window_sec": st.session_state["window_sec"],
                    "window_overlap": st.session_state["window_overlap"],
                    "scenario_name": selected_preset,
                    "config": current_cfg,
                    "genuine_window": genuine_win,
                    "genuine_sqa": genuine_sqa,
                    "sim_result": sim_result,
                    "sim_sqa": sim_sqa,
                    "sim_reliability": sim_rel,
                    "recon_outputs": recon_outputs,
                    "provenance_map": provenance_map,
                    "recon_metrics_map": recon_metrics_map,
                    "error": None,
                }
                st.rerun()
        except Exception as exc:
            st.session_state["sim_execution"]["status"] = "Failed"
            st.session_state["sim_execution"]["error"] = str(exc)
            st.error(f"Simulation failed: {exc}")
            return

    if save_clicked and sim_exec.get("status") == "Completed":
        sim_rel = sim_exec["sim_reliability"]
        sim_sqa = sim_exec["sim_sqa"]
        sim_res = sim_exec["sim_result"]
        log_event(
            event_type="simulation",
            dataset_source=genuine_ctx["recording"].source if genuine_ctx["recording"] else "WESAD",
            subject_id=sim_exec["subject_id"],
            missing_config={
                "sim_id": sim_exec["sim_id"],
                "scenario": sim_exec["scenario_name"],
                "seed": sim_exec["config"].seed,
                "window_idx": sim_exec["window_idx"],
                "conditions": {m: sim_res.conditions[m].value for m in ("ecg", "ppg", "acc")},
            },
            quality_summary={
                m: {
                    "status": sim_sqa[m].status.value,
                    "score": round(sim_sqa[m].score, 3),
                    "missing_pct": round(sim_sqa[m].missing_ratio * 100.0, 2),
                }
                for m in ("ecg", "ppg", "acc")
            },
            model_used="SQA + Reliability Engine",
            outcome=sim_rel.outcome.value,
            prediction="PERMITTED" if sim_rel.prediction_permitted else "ABSTAINED",
            metrics={
                "completeness": round(sim_rel.completeness, 4),
                "mean_sqi": round(sim_rel.mean_quality_score, 4),
                "usable_modalities": sim_rel.usable_count,
            },
        )
        st.success(f"Saved simulation `{sim_exec['sim_id']}` to Research Centre history.")

    # Check if settings were modified after last execution
    sim_exec = st.session_state["sim_execution"]
    if sim_exec["status"] == "Not executed":
        st.info("Configure your scenario above and press **RUN SIMULATION** to execute the pipeline and inspect results.")
        return
    if sim_exec["status"] == "Failed":
        st.error(f"Last simulation failed: {sim_exec.get('error')}")
        return

    if (
        sim_exec["config"] != current_cfg
        or sim_exec["subject_id"] != sim_subj
        or sim_exec["window_idx"] != int(win_idx)
    ):
        st.warning("Simulation settings have changed since the last run. Press **RUN SIMULATION** to update results.")

    # 4. Dedicated Simulation Results Section (only shown after Completed)
    st.divider()
    st.subheader(f"Simulation Results — {sim_exec['sim_id']}")

    g_win = sim_exec["genuine_window"]
    g_sqa = sim_exec["genuine_sqa"]
    s_res = sim_exec["sim_result"]
    s_sqa = sim_exec["sim_sqa"]
    s_rel = sim_exec["sim_reliability"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_card("Subject & Window", f"{sim_exec['subject_id']} • #{sim_exec['window_idx']}", f"{g_win.start_sec:.1f}–{g_win.end_sec:.1f}s ({sim_exec['scenario_name']})")
    with m2:
        render_card("Data Completeness", f"{s_rel.completeness * 100:.1f}%", f"Usable modalities: {s_rel.usable_count}/3")
    with m3:
        st.markdown(
            f"""
            <div class="pulse-card">
                <div class="pulse-card-label">Reliability Outcome</div>
                <div style="margin-top:6px;">{reliability_badge_html(s_rel.outcome)}</div>
                <div class="pulse-card-sub">Mean SQI: {s_rel.mean_quality_score:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        perm_str = "PERMITTED" if s_rel.prediction_permitted else "ABSTAINED"
        render_card("Prediction Permission", perm_str, f"Seed: {sim_exec['config'].seed}")

    render_explanation_box("Decision Explanation", _build_decision_explanation(s_sqa, s_rel))

    # Per-modality before vs after SQI & missingness
    r_cols = st.columns(3)
    for col, mod in zip(r_cols, ("ecg", "ppg", "acc")):
        rep_orig = g_sqa[mod]
        rep_new = s_sqa[mod]
        cond = s_res.conditions[mod]
        with col:
            st.markdown(
                f"""
                <div class="pulse-card">
                    <div class="pulse-card-label">{mod.upper()} &bull; {cond.value}</div>
                    <div style="margin:6px 0;">{quality_badge_html(rep_new.status)} &nbsp; <strong>SQI: {rep_orig.score:.2f} &rarr; {rep_new.score:.2f}</strong></div>
                    <div class="pulse-card-sub">
                        Missing: <strong>{rep_orig.missing_ratio*100:.1f}% &rarr; {rep_new.missing_ratio*100:.1f}%</strong><br>
                        {s_res.applied_notes[mod]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Always render Cross-Modal Physiological Signal Reconstruction dynamically from current configuration
    live_g_win = genuine_ctx["genuine_window"]
    live_enabled_map = {m: getattr(current_cfg, m).enabled for m in ("ecg", "ppg", "acc")}
    live_obs_win = (
        sim_exec["sim_result"].window
        if (
            sim_exec.get("status") == "Completed"
            and sim_exec.get("config") == current_cfg
            and sim_exec.get("subject_id") == sim_subj
            and sim_exec.get("window_idx") == int(win_idx)
        )
        else simulate_missing_and_degradation(live_g_win, current_cfg).window
    )

    st.divider()
    st.subheader("Cross-Modal Physiological Signal Reconstruction")
    st.caption("Reconstructing unavailable physiological signals using the remaining available modalities.")

    demo_res = run_demo_reconstruction_scenario(
        genuine_window=live_g_win,
        enabled_map=live_enabled_map,
        observed_window=live_obs_win,
        high_similarity=0.80,
        moderate_similarity=0.55,
        seed=int(current_cfg.seed),
    )

    for w_txt in demo_res.invalid_warnings:
        st.warning(w_txt)

    if demo_res.cannot_predict_all:
        st.error("**Cannot Predict — No Physiological Input Available.**")
        st.caption("No waveform generated and no fabricated prediction displayed.")
    else:
        st.caption(
            f"{demo_res.message} Outputs are simulated reconstructions for illustration, not validated ML predictions."
        )
        units_map = {"ecg": "Amplitude (mV)", "ppg": "BVP (a.u.)", "acc": "Acceleration (raw/g)"}
        titles_map = {
            "ecg": "ECG — Reconstructed Prediction",
            "ppg": "PPG — Reconstructed Prediction",
            "acc": "ACC — Reconstructed Prediction (X, Y, Z)",
        }
        for mod in ("ecg", "ppg", "acc"):
            item = demo_res.outputs[mod]
            if item.signal is None:
                st.error(f"**{mod.upper()}:** {item.label}")
                continue
            t_m = live_g_win.start_sec + np.arange(len(item.signal)) / max(item.fs, 1.0)
            fig_d = go.Figure()
            if mod == "acc" and item.signal.ndim == 2 and item.signal.shape[1] == 3:
                axis_colors = [("#38BDF8", "#FBBF24"), ("#34D399", "#FB923C"), ("#818CF8", "#F472B6")]
                for ax_i, ax_name in enumerate(("X", "Y", "Z")):
                    col = axis_colors[ax_i][0] if item.status == "GENUINE" else axis_colors[ax_i][1]
                    t_s, y_s = _downsample(t_m, item.signal[:, ax_i])
                    lbl = f"Measured ACC {ax_name}" if item.status == "GENUINE" else f"Simulated ACC {ax_name}"
                    fig_d.add_trace(go.Scatter(x=t_s, y=y_s, mode="lines", name=lbl, line=dict(color=col, width=1.45)))
            else:
                t_s, y_s = _downsample(t_m, item.signal)
                col = PALETTE["healthy"] if item.status == "GENUINE" else PALETTE["warning"]
                lbl = f"Measured {mod.upper()}" if item.status == "GENUINE" else f"Simulated {mod.upper()} Reconstruction"
                fig_d.add_trace(go.Scatter(x=t_s, y=y_s, mode="lines", name=lbl, line=dict(color=col, width=1.55)))
            fig_d.update_xaxes(title_text="Time (s)")
            fig_d.update_yaxes(title_text=units_map[mod])
            st.plotly_chart(
                plotly_dark_layout(fig_d, title=titles_map[mod], height=245),
                use_container_width=True,
            )
            st.caption(item.confidence_note)

        # 4. Actual vs Predicted Comparison
        st.divider()
        st.subheader("Reconstruction Performance — Actual vs Predicted")
        st.caption(
            "Comparison of genuine WESAD reference signals against reconstructed outputs on the same time axis. "
            "All metrics are computed dynamically from the aligned signals below. "
            "Outputs are labeled as **Simulated Reconstruction (Illustrative)** — not validated ML model performance."
        )

        # Helper to compute aligned metrics for a single 1D channel
        def _eval_channel(ref_1d: np.ndarray, pred_1d: np.ndarray, fs_hz: float) -> Dict[str, Any]:
            n = min(len(ref_1d), len(pred_1d))
            r_arr = np.asarray(ref_1d[:n], dtype=np.float64)
            p_arr = np.asarray(pred_1d[:n], dtype=np.float64)
            m = compute_reconstruction_metrics(r_arr, p_arr, fs=fs_hz)
            return {
                "n": n,
                "ref": r_arr,
                "pred": p_arr,
                "err": p_arr - r_arr,
                "mae": m.mae,
                "rmse": m.rmse,
                "pearson_r": m.pearson_r,
                "r2": m.r2,
                "std_ratio": m.std_ratio,
            }

        def _plot_overlay_and_error(
            ch_label: str,
            fs_hz: float,
            start_s: float,
            y_label: str,
            ev: Dict[str, Any],
        ) -> None:
            t_ax = start_s + np.arange(ev["n"]) / max(fs_hz, 1.0)
            t_ds, r_ds = _downsample(t_ax, ev["ref"])
            _, p_ds = _downsample(t_ax, ev["pred"])
            _, e_ds = _downsample(t_ax, ev["err"])

            col_ov, col_er = st.columns([1.45, 1.0])
            with col_ov:
                fig_ov = go.Figure()
                fig_ov.add_trace(
                    go.Scatter(
                        x=t_ds,
                        y=r_ds,
                        mode="lines",
                        name=f"Actual Reference {ch_label}",
                        line=dict(color=PALETTE["accent"], width=1.4),
                        opacity=0.88,
                    )
                )
                fig_ov.add_trace(
                    go.Scatter(
                        x=t_ds,
                        y=p_ds,
                        mode="lines",
                        name=f"Predicted {ch_label} (Simulated)",
                        line=dict(color=PALETTE["warning"], width=1.5),
                    )
                )
                fig_ov.update_xaxes(title_text="Time (s)")
                fig_ov.update_yaxes(title_text=y_label)
                st.plotly_chart(
                    plotly_dark_layout(fig_ov, title=f"{ch_label} — Actual vs Predicted ({fs_hz:.0f} Hz)", height=240),
                    use_container_width=True,
                )
            with col_er:
                fig_er = go.Figure()
                fig_er.add_trace(
                    go.Scatter(
                        x=t_ds,
                        y=e_ds,
                        mode="lines",
                        name="Error (Predicted − Actual)",
                        line=dict(color=PALETTE["critical"], width=1.25),
                    )
                )
                fig_er.update_xaxes(title_text="Time (s)")
                fig_er.update_yaxes(title_text="Error")
                st.plotly_chart(
                    plotly_dark_layout(fig_er, title=f"{ch_label} — Prediction Error", height=240),
                    use_container_width=True,
                )

        # Build evaluation entries for all 5 channels: ECG, PPG, ACC X, ACC Y, ACC Z
        eval_entries: List[tuple[str, str, str, float, Optional[Dict[str, Any]]]] = []
        ref_cache = {m: _get_preprocessed_reference(live_g_win, m) for m in ("ecg", "ppg", "acc")}

        for ch_name, mod_key, ax_idx, y_unit in [
            ("ECG", "ecg", None, "Amplitude (mV)"),
            ("PPG", "ppg", None, "BVP (a.u.)"),
            ("ACC X", "acc", 0, "Acceleration (raw/g)"),
            ("ACC Y", "acc", 1, "Acceleration (raw/g)"),
            ("ACC Z", "acc", 2, "Acceleration (raw/g)"),
        ]:
            out_item = demo_res.outputs[mod_key]
            ref_full = ref_cache[mod_key]
            if out_item.signal is None or ref_full is None:
                eval_entries.append((ch_name, mod_key, "No Reference", out_item.fs, None))
                continue
            if ax_idx is not None:
                if ref_full.ndim == 2 and ref_full.shape[1] > ax_idx and out_item.signal.ndim == 2 and out_item.signal.shape[1] > ax_idx:
                    r_1d, p_1d = ref_full[:, ax_idx], out_item.signal[:, ax_idx]
                else:
                    eval_entries.append((ch_name, mod_key, "Unavailable", out_item.fs, None))
                    continue
            else:
                r_1d, p_1d = ref_full, out_item.signal

            ev = _eval_channel(r_1d, p_1d, out_item.fs)
            status_lbl = (
                "Measured (Genuine)"
                if out_item.status == "GENUINE"
                else "Evaluated (Simulated)"
            )
            eval_entries.append((ch_name, mod_key, status_lbl, out_item.fs, ev))
            if out_item.status != "GENUINE":
                _plot_overlay_and_error(ch_name, out_item.fs, live_g_win.start_sec, y_unit, ev)

        reconstructed_evals = [e for e in eval_entries if e[2] == "Evaluated (Simulated)" and e[4] is not None]
        if not reconstructed_evals:
            st.info("All three modalities are currently measured directly (genuine). Disable a modality above to inspect reconstructed Actual vs Predicted overlays.")

        # 5. Reconstruction Performance Metrics
        if reconstructed_evals:
            st.divider()
            st.subheader("Reconstruction Performance Metrics")
            sel_ch_names = [e[0] for e in reconstructed_evals]
            metric_ch = st.selectbox("Inspect Channel Metrics", sel_ch_names, index=0, key="sim_metric_ch")
            chosen_ev = next(e[4] for e in reconstructed_evals if e[0] == metric_ch)
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            with mc1:
                render_card("MAE", f"{chosen_ev['mae']:.4f}", "Lower is better")
            with mc2:
                render_card("RMSE", f"{chosen_ev['rmse']:.4f}", "Lower is better")
            with mc3:
                render_card("Pearson r", f"{chosen_ev['pearson_r']:+.4f}", "Closer to +1 better")
            with mc4:
                render_card("R²", f"{chosen_ev['r2']:+.4f}", "Variance explained")
            with mc5:
                render_card("Std Ratio", f"{chosen_ev['std_ratio']:.3f}", "Pred std / Ref std")

        # 6. Results Summary Table (ECG, PPG, ACC X, ACC Y, ACC Z)
        st.divider()
        st.subheader("Results Summary")
        summary_rows = []
        for ch_name, _, status_lbl, _, ev in eval_entries:
            if ev is None:
                summary_rows.append(
                    {
                        "Modality": ch_name,
                        "MAE": "—",
                        "RMSE": "—",
                        "Pearson Correlation": "—",
                        "R²": "—",
                        "Status": status_lbl,
                    }
                )
            else:
                summary_rows.append(
                    {
                        "Modality": ch_name,
                        "MAE": f"{ev['mae']:.4f}",
                        "RMSE": f"{ev['rmse']:.4f}",
                        "Pearson Correlation": f"{ev['pearson_r']:+.4f}",
                        "R²": f"{ev['r2']:+.4f}",
                        "Status": status_lbl,
                    }
                )
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Note: Genuine modalities compare directly to themselves (error = 0, r = +1.0000). "
            "Simulated modalities are evaluated against the separate WESAD reference strictly after generation "
            "and represent illustrative demonstration outputs, not validated ML model accuracy."
        )
