"""Reusable UI components for the PULSE research platform."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from dashboard.theme import quality_badge_html, reliability_badge_html, render_card
from src.signal_quality import ModalityQualityReport, QualityStatus


RESEARCH_DISCLAIMER = (
    "Academic research prototype. This application investigates physiological signal quality, "
    "missing-modality resilience and reliability-aware decision making. "
    "It is not a clinically validated diagnostic or treatment system."
)


def render_sidebar_brand(version: str = "v1.0.0") -> None:
    st.markdown(
        f"""
        <div class="pulse-brand">
            <div class="pulse-brand-name">PULSE</div>
            <div class="pulse-brand-sub">Physiological Intelligence &amp; Reliability Platform &bull; {version}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_global_header(
    page_name: str,
    active_subject: str,
    dataset_status_text: str,
    window_text: str,
) -> None:
    st.markdown(
        f"""
        <div class="pulse-global-header">
            <div class="pulse-header-title">{page_name}</div>
            <div class="pulse-header-meta">
                <span>Subject: <strong>{active_subject}</strong></span>
                <span>Dataset: <strong>{dataset_status_text}</strong></span>
                <span>Window: <strong>{window_text}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        f'<div class="disclaimer-bar"><strong>Research Disclaimer:</strong> {RESEARCH_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def render_explanation_box(title: str, body: str) -> None:
    st.markdown(
        f'<div class="pulse-explain"><strong>{title}:</strong> {body}</div>',
        unsafe_allow_html=True,
    )


def render_modality_card(
    mod: str,
    fs_hz: Optional[float],
    report: ModalityQualityReport,
    extra_note: str = "",
) -> None:
    avail_txt = "Available" if report.status != QualityStatus.UNAVAILABLE else "Unavailable"
    fs_txt = f"{fs_hz:.0f} Hz" if fs_hz else "—"
    reasons_txt = "; ".join(report.reasons) if report.reasons else "No issues detected."
    extra_html = f"<br><strong>Note:</strong> {extra_note}" if extra_note else ""
    st.markdown(
        f"""
        <div class="pulse-card">
            <div class="pulse-card-label">{mod.upper()} &bull; {fs_txt} &bull; {avail_txt}</div>
            <div style="margin:6px 0 8px 0;">
                {quality_badge_html(report.status)}
                <span style="margin-left:8px; font-weight:600; color:#F8FAFC;">SQI: {report.score:.2f}</span>
                <span style="margin-left:8px; font-size:0.82rem; color:#94A3B8;">Missing: {report.missing_ratio * 100:.1f}%</span>
            </div>
            <div class="pulse-card-sub">{reasons_txt}{extra_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
