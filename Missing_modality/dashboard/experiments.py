"""Page 5: ML Laboratory — Subject-Independent Missing-Modality Benchmarking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import render_explanation_box
from dashboard.theme import PALETTE, plotly_dark_layout, render_card
from src.data_loader import WESAD_LABEL_NAMES, discover_wesad_subjects, load_wesad_subject
from src.evaluation import EVAL_SCENARIOS, run_subject_independent_benchmark
from src.feature_extraction import ALL_FEATURE_NAMES, extract_feature_vector
from src.history_db import log_event
from src.missing_modality import (
    DegradationType,
    ModalitySimulationConfig,
    SimulationConfig,
    simulate_missing_and_degradation,
)
from src.preprocessing import SynchronisedWindow, segment_multimodal_recording
from src.reconstruction import load_reconstruction_bundle, reconstruct_window
from src.evaluation import compute_classification_metrics, mask_feature_matrix
from src.model import ModalityDropoutModel
from sklearn.model_selection import LeaveOneGroupOut


RESULTS_JSON = Path("experiments/results/benchmark_results.json")


def _load_saved_results():
    if st.session_state.get("benchmark_results") is not None:
        return st.session_state["benchmark_results"]
    if RESULTS_JSON.is_file():
        with RESULTS_JSON.open("r", encoding="utf-8") as f:
            data = json.load(f)
        st.session_state["benchmark_results"] = data
        return data
    return None


def render_experiments_page() -> None:
    st.title("ML Laboratory")
    st.caption(
        "Subject-independent evaluation (Leave-One-Subject-Out / GroupKFold) comparing "
        "Complete Baseline, Modality-Dropout, and Late-Fusion classifiers across missing and degraded conditions."
    )

    render_explanation_box(
        "Label Scope & Zero-Leakage Protocol",
        "Included WESAD labels: <strong>1 (Baseline)</strong>, <strong>2 (Stress)</strong>, <strong>3 (Amusement)</strong>. "
        "Excluded labels: <strong>0 (Transient)</strong>, <strong>4 (Meditation)</strong>, and undefined protocol transitions. "
        "Evaluation enforces strict subject-level separation (no subject overlap between train/test folds, "
        "train-only imputation/scaling, and unseen test subjects).",
    )

    subjects = discover_wesad_subjects("data/raw/WESAD")
    if len(subjects) < 2:
        st.warning(
            f"Found {len(subjects)} WESAD subject(s) in `data/raw/WESAD/`. "
            "At least 2 subjects are required for subject-independent validation."
        )
    else:
        with st.expander("Configure & Run Subject-Independent Benchmark", expanded=True):
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                backbone = st.selectbox("Classifier", ["random_forest", "logistic_regression"])
            with c2:
                cv_mode = st.selectbox("Validation Protocol", ["loso", "group_kfold"])
            with c3:
                max_dur = st.number_input("Max Sec / Subject", min_value=120, max_value=3600, value=600, step=120)
            with c4:
                win_sec = st.number_input("Window (s)", min_value=5.0, max_value=30.0, value=10.0, step=5.0)
            with c5:
                seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42)

            sel_subjects = st.multiselect("Subjects to Include", subjects, default=subjects[:5] if len(subjects) >= 5 else subjects)
            include_degraded = st.checkbox(
                "Include Degraded Signals Comparison (Gaussian Noise σ=0.6 on ECG & PPG in test folds)",
                value=True,
            )

            if st.button("Execute Subject-Independent Experiment", type="primary"):
                if len(sel_subjects) < 2:
                    st.error("Select at least 2 subjects for subject-independent validation.")
                else:
                    with st.spinner("Extracting features and running subject-independent CV..."):
                        X_rows, X_deg_rows, y_rows, g_rows = [], [], [], []
                        deg_cfg = SimulationConfig(
                            ecg=ModalitySimulationConfig(enabled=True, degradation=DegradationType.GAUSSIAN_NOISE, severity=0.6),
                            ppg=ModalitySimulationConfig(enabled=True, degradation=DegradationType.GAUSSIAN_NOISE, severity=0.6),
                            acc=ModalitySimulationConfig(enabled=True, degradation=DegradationType.NONE, severity=0.0),
                            seed=int(seed),
                        )
                        for sid in sel_subjects:
                            rec = load_wesad_subject(Path("data/raw/WESAD") / sid, max_duration_sec=float(max_dur))
                            wins = segment_multimodal_recording(
                                rec, window_sec=float(win_sec), overlap=0.0, valid_labels=(1, 2, 3)
                            )
                            for w in wins:
                                if w.label is not None:
                                    X_rows.append(extract_feature_vector(w, ALL_FEATURE_NAMES))
                                    if include_degraded:
                                        w_deg = simulate_missing_and_degradation(w, deg_cfg).window
                                        X_deg_rows.append(extract_feature_vector(w_deg, ALL_FEATURE_NAMES))
                                    y_rows.append(int(w.label))
                                    g_rows.append(sid)

                        X = np.vstack(X_rows)
                        X_deg = np.vstack(X_deg_rows) if include_degraded and X_deg_rows else None
                        y = np.array(y_rows, dtype=np.int64)
                        groups = np.array(g_rows)

                        bench = run_subject_independent_benchmark(
                            X, y, groups, backbone=backbone, cv_mode=cv_mode, seed=int(seed), X_degraded=X_deg
                        )
                        RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
                        with RESULTS_JSON.open("w", encoding="utf-8") as f:
                            json.dump(bench, f, indent=2)
                        st.session_state["benchmark_results"] = bench

                        complete_m = bench["results"]["CompleteBaseline"]["Complete (ECG+PPG+ACC)"]
                        log_event(
                            event_type="ml_benchmark",
                            dataset_source="WESAD",
                            subject_id=f"{len(sel_subjects)} subjects ({', '.join(sel_subjects[:4])}{'...' if len(sel_subjects) > 4 else ''})",
                            missing_config={"scenarios": bench.get("scenarios", list(EVAL_SCENARIOS.keys())), "seed": int(seed)},
                            model_used=f"{backbone} ({cv_mode})",
                            outcome="COMPLETED",
                            prediction=f"Complete Macro-F1={complete_m['macro_f1']:.3f}, Acc={complete_m['accuracy']:.3f}",
                            metrics={
                                "n_samples": bench["n_samples"],
                                "n_subjects": bench["n_subjects"],
                                "complete_macro_f1": round(complete_m["macro_f1"], 4),
                                "complete_accuracy": round(complete_m["accuracy"], 4),
                            },
                        )
                    st.success("Subject-independent experiment completed and saved.")

    bench = _load_saved_results()
    if bench is None:
        st.info("No saved benchmark results found yet. Configure subjects and run an experiment above.")
        return

    st.divider()
    st.subheader(
        f"Benchmark Results — {bench['backbone']} | {bench['cv_mode'].upper()} | "
        f"{bench['n_subjects']} subjects, {bench['n_samples']} windows"
    )

    # Top KPI cards comparing Complete vs Missing ECG
    comp_base = bench["results"]["CompleteBaseline"].get("Complete (ECG+PPG+ACC)", {})
    miss_base = bench["results"]["CompleteBaseline"].get("Missing ECG (PPG+ACC)", {})
    miss_drop = bench["results"]["ModalityDropout"].get("Missing ECG (PPG+ACC)", {})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_card("Baseline Accuracy (Complete)", f"{comp_base.get('accuracy', 0.0):.3f}", f"Macro F1: {comp_base.get('macro_f1', 0.0):.3f}")
    with k2:
        render_card("Baseline (Missing ECG)", f"{miss_base.get('accuracy', 0.0):.3f}", f"Macro F1: {miss_base.get('macro_f1', 0.0):.3f}")
    with k3:
        render_card("ModalityDropout (Missing ECG)", f"{miss_drop.get('accuracy', 0.0):.3f}", f"Macro F1: {miss_drop.get('macro_f1', 0.0):.3f}")
    with k4:
        render_card("Classes Evaluated", ", ".join(WESAD_LABEL_NAMES.get(c, str(c)) for c in bench["classes"]), f"Seed: {bench.get('seed', 42)}")

    rows = []
    for model_name, scen_dict in bench["results"].items():
        for scen_name, m in scen_dict.items():
            rows.append(
                {
                    "Model": model_name,
                    "Scenario": scen_name,
                    "Accuracy": round(m["accuracy"], 4),
                    "Balanced Acc": round(m["balanced_accuracy"], 4),
                    "Macro F1": round(m["macro_f1"], 4),
                    "Precision": round(m["precision_macro"], 4),
                    "Recall": round(m["recall_macro"], 4),
                    "AUROC": round(m["auroc"], 4) if m["auroc"] is not None else None,
                }
            )
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    fig = px.bar(
        df,
        x="Scenario",
        y="Macro F1",
        color="Model",
        barmode="group",
        color_discrete_sequence=[PALETTE["accent"], PALETTE["healthy"], PALETTE["accent_secondary"]],
    )
    st.plotly_chart(
        plotly_dark_layout(fig, title="Macro F1-Score Across Complete, Missing & Degraded Scenarios", height=360),
        use_container_width=True,
    )

    # Confusion Matrix & Per-Class Metrics
    avail_scenarios = list(bench["results"]["CompleteBaseline"].keys())
    c1, c2 = st.columns(2)
    with c1:
        cm_model = st.selectbox("Inspect Model", list(bench["results"].keys()))
    with c2:
        cm_scen = st.selectbox("Inspect Scenario", avail_scenarios)

    sel_metrics = bench["results"][cm_model][cm_scen]
    col_cm, col_pc = st.columns(2)
    with col_cm:
        cm = np.array(sel_metrics["confusion_matrix"])
        lbls = [f"{c} ({WESAD_LABEL_NAMES.get(c, str(c))})" for c in sel_metrics["labels"]]
        fig_cm = go.Figure(
            data=go.Heatmap(z=cm, x=lbls, y=lbls, colorscale="Teal", text=cm, texttemplate="%{text}")
        )
        fig_cm.update_xaxes(title_text="Predicted Label")
        fig_cm.update_yaxes(title_text="True Label")
        st.plotly_chart(
            plotly_dark_layout(fig_cm, title=f"Confusion Matrix — {cm_model}", height=320),
            use_container_width=True,
        )
    with col_pc:
        per_class = sel_metrics.get("per_class", {})
        if per_class:
            pc_rows = [
                {
                    "Class": f"{lbl} ({WESAD_LABEL_NAMES.get(int(lbl), lbl)})",
                    "Precision": round(vals["precision"], 4),
                    "Recall": round(vals["recall"], 4),
                    "F1-Score": round(vals["f1"], 4),
                    "Support": vals["support"],
                }
                for lbl, vals in per_class.items()
            ]
            st.markdown("**Per-Class Metrics**")
            st.dataframe(pd.DataFrame(pc_rows), use_container_width=True, hide_index=True)

    # Subject-wise results
    subj_res = bench.get("subject_results", [])
    if subj_res:
        st.subheader("Subject-Wise Out-of-Fold Results")
        st.dataframe(pd.DataFrame(subj_res).round(4), use_container_width=True, hide_index=True)

    # Export metrics
    st.download_button(
        label="Export Benchmark Metrics (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"pulse_ml_benchmark_{bench['backbone']}_{bench['cv_mode']}.csv",
        mime="text/csv",
    )

    # ── A / B / C / D Reconstruction Impact Comparison ────────────────────
    st.divider()
    st.subheader("Reconstruction Impact Comparison (A vs B vs C vs D)")
    st.caption(
        "Evaluates whether cross-modal ECG reconstruction actually improves downstream stress/affect "
        "classification on identical subject-independent LOSO splits."
    )
    ecg_bundle = load_reconstruction_bundle("ecg", "ridge_temporal_conv")
    if ecg_bundle is None:
        st.error("**MODEL NOT TRAINED:** Train an ECG reconstruction model in **Reconstruction Laboratory** first.")
    elif len(subjects) >= 2:
        abcd_subjs = st.multiselect(
            "Subjects for A/B/C/D Comparison",
            subjects,
            default=subjects[:4] if len(subjects) >= 4 else subjects,
            key="abcd_subjs",
        )
        if st.button("Run A/B/C/D Reconstruction Impact Comparison"):
            if len(abcd_subjs) < 2:
                st.error("Select at least 2 subjects.")
            else:
                with st.spinner("Running A/B/C/D subject-independent comparison..."):
                    deg_cfg = SimulationConfig(
                        ecg=ModalitySimulationConfig(enabled=False),
                        ppg=ModalitySimulationConfig(enabled=True, degradation=DegradationType.GAUSSIAN_NOISE, severity=0.5),
                        acc=ModalitySimulationConfig(enabled=True, degradation=DegradationType.GAUSSIAN_NOISE, severity=0.5),
                        seed=42,
                    )
                    XA, XC, XD, y_list, g_list = [], [], [], [], []
                    for sid in abcd_subjs:
                        rec = load_wesad_subject(Path("data/raw/WESAD") / sid, max_duration_sec=1200.0)
                        wins = segment_multimodal_recording(rec, window_sec=10.0, overlap=0.0, valid_labels=(1, 2, 3))
                        for w in wins:
                            if w.label is None or w.ecg is None or w.ppg is None or w.acc is None:
                                continue
                            # A: All genuine
                            XA.append(extract_feature_vector(w, ALL_FEATURE_NAMES))
                            # C: ECG masked -> reconstructed strictly from PPG+ACC
                            w_masked = SynchronisedWindow(
                                subject_id=w.subject_id, window_idx=w.window_idx,
                                start_sec=w.start_sec, end_sec=w.end_sec,
                                ecg=None, ppg=w.ppg, acc=w.acc, fs=dict(w.fs), label=w.label,
                            )
                            r_clean = reconstruct_window(w_masked, ecg_bundle)
                            w_recon = SynchronisedWindow(
                                subject_id=w.subject_id, window_idx=w.window_idx,
                                start_sec=w.start_sec, end_sec=w.end_sec,
                                ecg=r_clean.reconstructed_signal, ppg=w.ppg, acc=w.acc, fs=dict(w.fs), label=w.label,
                            )
                            XC.append(extract_feature_vector(w_recon, ALL_FEATURE_NAMES))
                            # D: Degraded PPG+ACC -> ECG reconstructed
                            w_deg_sim = simulate_missing_and_degradation(w, deg_cfg).window
                            r_deg = reconstruct_window(w_deg_sim, ecg_bundle)
                            w_deg_recon = SynchronisedWindow(
                                subject_id=w.subject_id, window_idx=w.window_idx,
                                start_sec=w.start_sec, end_sec=w.end_sec,
                                ecg=r_deg.reconstructed_signal, ppg=w_deg_sim.ppg, acc=w_deg_sim.acc, fs=dict(w.fs), label=w.label,
                            )
                            XD.append(extract_feature_vector(w_deg_recon, ALL_FEATURE_NAMES))
                            y_list.append(int(w.label))
                            g_list.append(sid)

                    XA_arr, XC_arr, XD_arr = np.vstack(XA), np.vstack(XC), np.vstack(XD)
                    XB_arr = mask_feature_matrix(XA_arr, keep_ecg=False, keep_ppg=True, keep_acc=True)
                    y_arr = np.array(y_list, dtype=np.int64)
                    g_arr = np.array(g_list)
                    classes = sorted(np.unique(y_arr).tolist())

                    preds = {"A. All Genuine": [], "B. Missing ECG (No Recon)": [], "C. Missing ECG + Recon": [], "D. Degraded + Recon": []}
                    probas = {k: [] for k in preds}
                    y_true_oof = []

                    logo = LeaveOneGroupOut()
                    for tr_i, te_i in logo.split(XA_arr, y_arr, g_arr):
                        mdl = ModalityDropoutModel(backbone="random_forest", seed=42).fit(XA_arr[tr_i], y_arr[tr_i])
                        y_true_oof.append(y_arr[te_i])
                        for label_k, X_te in [
                            ("A. All Genuine", XA_arr[te_i]),
                            ("B. Missing ECG (No Recon)", XB_arr[te_i]),
                            ("C. Missing ECG + Recon", XC_arr[te_i]),
                            ("D. Degraded + Recon", XD_arr[te_i]),
                        ]:
                            pr = mdl.predict_proba(X_te)
                            al = np.zeros((len(X_te), len(classes)))
                            for ci, cv in enumerate(mdl.classes_):
                                al[:, classes.index(int(cv))] = pr[:, ci]
                            preds[label_k].append(np.array([classes[idx] for idx in np.argmax(al, axis=1)]))
                            probas[label_k].append(al)

                    yt_all = np.concatenate(y_true_oof)
                    abcd_rows = []
                    for label_k in preds:
                        yp_all = np.concatenate(preds[label_k])
                        pr_all = np.vstack(probas[label_k])
                        m = compute_classification_metrics(yt_all, yp_all, y_proba=pr_all, labels=classes)
                        max_conf = np.max(pr_all, axis=1)
                        cov = float(np.mean(max_conf >= 0.55))
                        abcd_rows.append(
                            {
                                "Condition": label_k,
                                "Accuracy": round(m["accuracy"], 4),
                                "Precision": round(m["precision_macro"], 4),
                                "Recall": round(m["recall_macro"], 4),
                                "Macro F1": round(m["macro_f1"], 4),
                                "Coverage (@0.55)": round(cov, 4),
                                "Abstention Rate": round(1.0 - cov, 4),
                            }
                        )
                    st.session_state["abcd_results"] = abcd_rows
                st.success("A/B/C/D comparison completed!")

        abcd_rows = st.session_state.get("abcd_results")
        if abcd_rows:
            st.dataframe(pd.DataFrame(abcd_rows), use_container_width=True, hide_index=True)
            f1_b = abcd_rows[1]["Macro F1"]
            f1_c = abcd_rows[2]["Macro F1"]
            if f1_c > f1_b:
                st.info(f"In this run, ECG reconstruction improved Macro F1 from {f1_b:.4f} (B) to {f1_c:.4f} (C).")
            else:
                st.warning(f"In this run, ECG reconstruction did NOT improve Macro F1 ({f1_c:.4f} vs {f1_b:.4f} without reconstruction). This honest negative result highlights the limitation of linear cross-subject PPG→ECG reconstruction.")
