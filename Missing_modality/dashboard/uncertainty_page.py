"""Page 6: Trust & Uncertainty — Calibration, Selective Prediction & Safe Abstention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import render_explanation_box
from dashboard.experiments import _load_saved_results
from dashboard.state import get_effective_assessment_context
from dashboard.theme import PALETTE, plotly_dark_layout, render_card
from src.data_loader import WESAD_LABEL_NAMES
from src.selective_prediction import calibrate_abstention_threshold
from src.uncertainty import (
    apply_temperature_scaling,
    compute_calibration_metrics,
    fit_temperature_scaler,
    predictive_entropy,
)


def render_uncertainty_page() -> None:
    st.title("Trust & Uncertainty")
    st.caption(
        "Held-out calibration analysis, predictive uncertainty, and risk-coverage selective prediction. "
        "High model confidence must never override insufficient sensor evidence."
    )

    render_explanation_box(
        "Technical Quality vs. Model Confidence",
        "A classifier can emit high probability (e.g. 0.90) on imputed or corrupted inputs. "
        "PULSE enforces a two-stage gate: (1) Technical Signal Quality & Evidence Sufficiency (Reliability Engine), "
        "followed by (2) Calibrated Predictive Confidence & Entropy (this page). Neither alone is sufficient for clinical safety.",
    )

    bench = _load_saved_results()
    if bench is None:
        st.info("No ML benchmark results available yet. Run an experiment in **ML Laboratory** to inspect held-out predictions, calibration, and selective risk.")
        return

    avail_scenarios = list(bench["oof_probas"]["CompleteBaseline"].keys())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        model_name = st.selectbox("Model", list(bench["oof_probas"].keys()))
    with c2:
        scen_name = st.selectbox("Evaluation Scenario", avail_scenarios)
    with c3:
        cal_method = st.selectbox("Calibration Method", ["Raw Probabilities", "Temperature Scaling (Val Split)"])
    with c4:
        target_risk = st.slider("Target Selective Risk", 0.05, 0.50, 0.20, 0.05)

    y_true = np.array(bench["oof_y_true"], dtype=np.int64)
    raw_probs = np.array(bench["oof_probas"][model_name][scen_name], dtype=np.float64)
    classes = [int(c) for c in bench["classes"]]
    oof_groups = np.array(bench.get("oof_groups", ["S?"] * len(y_true)))

    # Held-out calibration split (subject-grouped when >=2 subjects)
    unique_subjs = sorted(np.unique(oof_groups).tolist())
    temp_val = 1.0
    if cal_method == "Temperature Scaling (Val Split)" and len(unique_subjs) >= 2:
        split_k = max(1, len(unique_subjs) // 2)
        val_subjs = set(unique_subjs[:split_k])
        val_mask = np.isin(oof_groups, list(val_subjs))
        eval_mask = ~val_mask
        if np.any(val_mask) and np.any(eval_mask):
            temp_val = fit_temperature_scaler(y_true[val_mask], raw_probs[val_mask], classes)
            eval_probs = apply_temperature_scaling(raw_probs[eval_mask], temp_val)
            eval_y = y_true[eval_mask]
            eval_groups = oof_groups[eval_mask]
            cal_note = f"Temperature T={temp_val:.3f} fitted on {len(val_subjs)} validation subject(s) and evaluated on {len(unique_subjs)-len(val_subjs)} held-out subject(s)."
        else:
            eval_probs, eval_y, eval_groups = raw_probs, y_true, oof_groups
            cal_note = "Insufficient split diversity; showing raw OOF probabilities."
    else:
        eval_probs, eval_y, eval_groups = raw_probs, y_true, oof_groups
        cal_note = "Evaluating uncalibrated held-out OOF probabilities."

    cal = compute_calibration_metrics(eval_y, eval_probs, classes)
    ent = predictive_entropy(eval_probs, normalise=True)
    cal_thr = calibrate_abstention_threshold(eval_y, eval_probs, classes, target_risk=target_risk)
    curve_df = pd.DataFrame(cal_thr["curve"])

    # Check active sensor reliability gate from session state
    eff_ctx = get_effective_assessment_context(prefer_simulation=True)
    rel = eff_ctx.get("reliability")
    sensor_permitted = rel.prediction_permitted if rel is not None else True

    confidences = np.max(eval_probs, axis=1)
    pred_indices = np.argmax(eval_probs, axis=1)
    pred_classes = np.array([classes[i] for i in pred_indices])
    thr = float(cal_thr["threshold"])

    accepted_mask = (confidences >= thr) & sensor_permitted
    n_total = len(eval_y)
    n_accepted = int(np.sum(accepted_mask))
    n_abstained = n_total - n_accepted
    coverage = n_accepted / n_total if n_total > 0 else 0.0
    sel_risk = (
        1.0 - float(np.mean(pred_classes[accepted_mask] == eval_y[accepted_mask]))
        if n_accepted > 0
        else float("nan")
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_card("ECE (10 bins)", f"{cal.ece:.4f}", f"NLL: {cal.nll:.4f}")
    with m2:
        render_card("Brier Score", f"{cal.brier_score:.4f}", cal_method.split(" ")[0])
    with m3:
        render_card("Prediction Coverage", f"{coverage * 100:.1f}%", f"Accepted: {n_accepted} / {n_total}")
    with m4:
        risk_str = f"{sel_risk:.3f}" if np.isfinite(sel_risk) else "N/A (0 accepted)"
        render_card("Selective Risk", risk_str, f"Abstained: {n_abstained}")
    with m5:
        render_card("Confidence Threshold", f"{thr:.2f}", f"Mean Entropy: {float(np.mean(ent)):.3f}")

    st.caption(f"{cal_note} {cal_thr['note']}")
    if not sensor_permitted and rel is not None:
        st.error(
            f"Active Sensor Reliability Gate is **ABSTAINED** ({rel.outcome.value}): "
            + " ".join(rel.abstention_reasons)
            + " All predictions are currently rejected regardless of model confidence."
        )

    # Plots: Risk-Coverage & Reliability Diagram
    col_left, col_right = st.columns(2)
    with col_left:
        fig_rc = go.Figure()
        fig_rc.add_trace(
            go.Scatter(
                x=curve_df["coverage"],
                y=curve_df["selective_risk"],
                mode="lines+markers",
                name="Selective Risk",
                line=dict(color=PALETTE["accent"], width=2),
            )
        )
        fig_rc.update_xaxes(title_text="Prediction Coverage")
        fig_rc.update_yaxes(title_text="Selective Risk (1 - Accuracy)")
        st.plotly_chart(plotly_dark_layout(fig_rc, title="Risk–Coverage Curve", height=320), use_container_width=True)

    with col_right:
        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(dash="dash", color=PALETTE["text_secondary"]))
        )
        fig_rel.add_trace(
            go.Bar(
                x=cal.bin_confidences,
                y=cal.bin_accuracies,
                name="Empirical Accuracy",
                marker_color=PALETTE["healthy"],
                width=0.07,
            )
        )
        fig_rel.update_xaxes(title_text="Mean Predicted Confidence")
        fig_rel.update_yaxes(title_text="Empirical Accuracy")
        st.plotly_chart(plotly_dark_layout(fig_rel, title="Reliability Diagram", height=320), use_container_width=True)

    # Sample-Level Predictions & Abstention Reasons
    st.subheader("Held-Out Predictions & Selective Abstention Log")
    sample_rows = []
    for i in range(min(200, n_total)):
        c_val = float(confidences[i])
        e_val = float(ent[i])
        p_cls = int(pred_classes[i])
        t_cls = int(eval_y[i])
        if not sensor_permitted:
            status_str = "REJECTED"
            reason_str = "Insufficient sensor evidence (Reliability Engine gate)"
        elif c_val < thr:
            status_str = "REJECTED"
            reason_str = f"Confidence {c_val:.3f} < threshold {thr:.2f}"
        else:
            status_str = "ACCEPTED"
            reason_str = "Passed sensor & confidence gates"

        sample_rows.append(
            {
                "Sample": i,
                "Subject": str(eval_groups[i]),
                "True Class": WESAD_LABEL_NAMES.get(t_cls, str(t_cls)),
                "Predicted Class": WESAD_LABEL_NAMES.get(p_cls, str(p_cls)),
                "Probability": round(c_val, 4),
                "Uncertainty (Entropy)": round(e_val, 4),
                "Status": status_str,
                "Decision Reason": reason_str,
            }
        )
    st.dataframe(pd.DataFrame(sample_rows), use_container_width=True, hide_index=True)

    st.subheader("Threshold Sweep: Coverage, Selective Risk & Abstention Rate")
    st.dataframe(curve_df.round(4), use_container_width=True, hide_index=True)
