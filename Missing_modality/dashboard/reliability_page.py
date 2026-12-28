"""Page 4: Reliability Engine — Evidence Sufficiency & Decision Gating."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import streamlit as st

from dashboard.components import render_explanation_box, render_modality_card
from dashboard.state import get_effective_assessment_context
from dashboard.theme import reliability_badge_html, render_card
from src.reliability import ReliabilityAssessment, ReliabilityPolicy
from src.signal_quality import ModalityQualityReport, QualityStatus


def _build_reliability_explanation(
    sqa: Dict[str, ModalityQualityReport],
    rel: ReliabilityAssessment,
    pol: ReliabilityPolicy,
) -> str:
    usable = [m.upper() for m, r in sqa.items() if r.status != QualityStatus.UNAVAILABLE]
    unavail = [m.upper() for m, r in sqa.items() if r.status == QualityStatus.UNAVAILABLE]
    degraded = [m.upper() for m, r in sqa.items() if r.status == QualityStatus.DEGRADED]

    parts = []
    if unavail:
        parts.append(f"{', '.join(unavail)} {'is' if len(unavail) == 1 else 'are'} unavailable.")
    if degraded:
        parts.append(f"{', '.join(degraded)} {'is' if len(degraded) == 1 else 'are'} degraded.")
    if usable:
        parts.append(f"{', '.join(usable)} remain{'s' if len(usable) == 1 else ''} usable ({len(usable)}/3).")
    else:
        parts.append("No usable modalities remain (0/3).")

    if rel.prediction_permitted:
        parts.append(
            f"The configured evidence policy (min_usable={pol.min_usable_modalities}, "
            f"require_cardiac={pol.require_cardiac_modality}) permits {rel.outcome.value.lower()}."
        )
    else:
        parts.append(
            f"Experimental prediction is WITHHELD ({rel.outcome.value}): "
            + " ".join(rel.abstention_reasons)
        )
    return " ".join(parts)


def render_reliability_page() -> None:
    st.title("Reliability Engine")
    st.caption(
        "Evaluates modality availability, technical signal quality (SQI), and data completeness "
        "against configurable evidence policies. High model confidence never overrides insufficient sensor evidence."
    )

    sim_exec = st.session_state.get("sim_execution", {})
    has_sim = sim_exec.get("status") == "Completed"

    src_col1, src_col2 = st.columns([2, 3])
    with src_col1:
        source_choice = st.radio(
            "Assessment Input Source",
            ["Latest Executed Simulation", "Genuine Baseline Window"] if has_sim else ["Genuine Baseline Window"],
            horizontal=True,
        )
    with src_col2:
        if has_sim and source_choice == "Latest Executed Simulation":
            st.info(f"Evaluating executed simulation `{sim_exec['sim_id']}` ({sim_exec['scenario_name']}).")
        else:
            st.info("Evaluating genuine baseline recording window (no simulated degradation).")

    # Policy Configuration
    with st.expander("Configure Reliability Policy Thresholds (with Defaults & Validation)", expanded=False):
        pol: ReliabilityPolicy = st.session_state["reliability_policy"]
        c1, c2, c3 = st.columns(3)
        with c1:
            min_mods = st.slider("Min Usable Modalities (default: 1)", 1, 3, int(pol.min_usable_modalities))
            req_cardiac = st.checkbox(
                "Require Cardiac Modality — ECG or PPG (default: True)",
                value=pol.require_cardiac_modality,
            )
        with c2:
            min_comp = st.slider("Min Data Completeness (default: 0.50)", 0.10, 1.00, float(pol.min_completeness), 0.05)
            min_sqi = st.slider("Min Usable SQI Score (default: 0.35)", 0.10, 0.90, float(pol.min_quality_score), 0.05)
        with c3:
            conf_thr = st.slider("Confidence Threshold (default: 0.55)", 0.30, 0.95, float(pol.confidence_threshold), 0.05)
            ent_thr = st.slider("Max Normalised Entropy (default: 0.95)", 0.20, 1.00, float(pol.max_entropy_threshold), 0.05)
            min_recon_r = st.slider("Min Reconstruction Pearson r (default: 0.20)", -0.50, 0.95, float(pol.min_reconstruction_r), 0.05)
            allow_recon = st.checkbox(
                "Allow Reconstructed Signals as Assisted Evidence (default: True)",
                value=pol.allow_reconstructed_for_analysis,
            )

        b_reset, _ = st.columns([1, 4])
        with b_reset:
            if st.button("Reset Policy to Defaults"):
                st.session_state["reliability_policy"] = ReliabilityPolicy()
                st.rerun()

        st.session_state["reliability_policy"] = ReliabilityPolicy(
            min_usable_modalities=min_mods,
            require_cardiac_modality=req_cardiac,
            min_completeness=min_comp,
            min_quality_score=min_sqi,
            confidence_threshold=conf_thr,
            max_entropy_threshold=ent_thr,
            min_reconstruction_r=min_recon_r,
            allow_reconstructed_for_analysis=allow_recon,
        )

    prefer_sim = has_sim and source_choice == "Latest Executed Simulation"
    ctx = get_effective_assessment_context(prefer_simulation=prefer_sim)
    if not ctx["windows"]:
        st.warning("No dataset loaded. Please place WESAD in `data/raw/WESAD/`.")
        return

    sqa = ctx["quality_reports"]
    rel = ctx["reliability"]
    win = ctx["active_window"]
    pol = st.session_state["reliability_policy"]

    # Top Summary Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="pulse-card"><div class="pulse-card-label">Reliability Decision</div>'
            f'<div style="margin-top:8px;">{reliability_badge_html(rel.outcome)}</div>'
            f'<div class="pulse-card-sub">Source: {ctx["source_mode"]}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        render_card(
            "Prediction Permission",
            "PERMITTED" if rel.prediction_permitted else "ABSTAINED",
            "Evidence sufficient" if rel.prediction_permitted else "Withheld by reliability gate",
        )
    with c3:
        render_card(
            "Usable Modalities",
            f"{rel.usable_count} / 3",
            f"Required min: {pol.min_usable_modalities} | Cardiac req: {'Yes' if pol.require_cardiac_modality else 'No'}",
        )
    with c4:
        render_card(
            "Data Completeness",
            f"{rel.completeness * 100:.1f}%",
            f"Mean SQI: {rel.mean_quality_score:.2f} (Min usable SQI: {pol.min_quality_score:.2f})",
        )

    # Decision Explanation Panel
    render_explanation_box(
        "Reliability Decision Explanation",
        _build_reliability_explanation(sqa, rel, pol),
    )

    # Per-modality cards + table
    st.subheader("Per-Modality Technical Evidence")
    m_cols = st.columns(3)
    for col, mod in zip(m_cols, ("ecg", "ppg", "acc")):
        with col:
            render_modality_card(mod=mod, fs_hz=win.fs.get(mod) if win else None, report=sqa[mod])

    rows = []
    for mod in ("ecg", "ppg", "acc"):
        rep = sqa[mod]
        prov = rel.modality_provenance.get(mod, "UNKNOWN")
        rows.append(
            {
                "Modality": mod.upper(),
                "Provenance": prov,
                "Availability": "Available" if (rep.status.value != "UNAVAILABLE" or prov == "RECONSTRUCTED") else "Unavailable",
                "Quality Status": rep.status.value,
                "SQI [0–1]": round(rep.score, 3),
                "Missing (%)": round(rep.missing_ratio * 100.0, 1),
                "Diagnostic Explanation": "; ".join(rep.reasons),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if rel.reconstructed_modalities:
        st.info(
            f"**Reconstructed Modalities:** {', '.join(m.upper() for m in rel.reconstructed_modalities)} — "
            f"Suitable for assisted analysis: **{'Yes' if rel.reconstruction_suitable else 'No'}**. "
            "Reconstructed signals are NEVER automatically treated as equivalent to genuine sensor measurements."
        )

    # Evidence Requirements Checklist
    st.subheader("Evidence Policy Checklist")
    has_cardiac = any(m in (rel.available_modalities + rel.degraded_modalities) for m in ("ecg", "ppg"))
    checklist = [
        {"Requirement": f"Usable modalities >= {pol.min_usable_modalities}", "Observed": f"{rel.usable_count}/3", "Satisfied": rel.usable_count >= pol.min_usable_modalities},
        {"Requirement": "Cardiac modality (ECG or PPG) usable", "Observed": "Yes" if has_cardiac else "No", "Satisfied": (not pol.require_cardiac_modality) or has_cardiac},
        {"Requirement": f"Usable SQI >= {pol.min_quality_score:.2f}", "Observed": f"{rel.mean_quality_score:.2f}", "Satisfied": rel.usable_count > 0 and rel.mean_quality_score >= pol.min_quality_score},
        {"Requirement": f"Data completeness >= {pol.min_completeness*100:.0f}%", "Observed": f"{rel.completeness*100:.1f}%", "Satisfied": rel.completeness >= pol.min_completeness},
    ]
    st.dataframe(pd.DataFrame(checklist), use_container_width=True, hide_index=True)

    if rel.warnings:
        st.subheader("Technical Quality Warnings")
        for w in rel.warnings:
            st.warning(w)
    if rel.abstention_reasons:
        st.subheader("Abstention Triggers")
        for r in rel.abstention_reasons:
            st.error(r)
