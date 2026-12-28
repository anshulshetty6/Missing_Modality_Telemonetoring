"""PULSE design system: dark-mode biomedical research palette, typography, and Plotly theme."""

from __future__ import annotations

import streamlit as st

from src.reliability import ReliabilityOutcome
from src.signal_quality import QualityStatus

PALETTE = {
    "bg": "#0B1220",
    "bg_secondary": "#0F172A",
    "card": "#111E30",
    "border": "#243449",
    "accent": "#38BDF8",
    "accent_secondary": "#818CF8",
    "healthy": "#34D399",
    "warning": "#FBBF24",
    "critical": "#F87171",
    "text": "#F8FAFC",
    "text_secondary": "#94A3B8",
}

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background-color: #0B1220;
        color: #F8FAFC;
    }

    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #243449;
    }

    /* Typography restraint */
    h1 { font-size: 1.65rem !important; font-weight: 700 !important; color: #F8FAFC !important; letter-spacing: -0.02em; }
    h2 { font-size: 1.25rem !important; font-weight: 600 !important; color: #F8FAFC !important; }
    h3 { font-size: 1.05rem !important; font-weight: 600 !important; color: #F8FAFC !important; }

    /* PULSE Cards */
    .pulse-card {
        background-color: #111E30;
        border: 1px solid #243449;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 12px;
        transition: border-color 0.15s ease;
    }
    .pulse-card:hover {
        border-color: #334A66;
    }
    .pulse-card-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 6px;
    }
    .pulse-card-value {
        font-size: 1.40rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.25;
    }
    .pulse-card-sub {
        font-size: 0.80rem;
        color: #94A3B8;
        margin-top: 6px;
        line-height: 1.4;
    }

    /* Global Header Bar */
    .pulse-global-header {
        background-color: #0F172A;
        border: 1px solid #243449;
        border-radius: 10px;
        padding: 12px 18px;
        margin-bottom: 12px;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
    }
    .pulse-header-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #F8FAFC;
    }
    .pulse-header-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
        font-size: 0.82rem;
        color: #94A3B8;
    }
    .pulse-header-meta strong {
        color: #F8FAFC;
        font-weight: 600;
    }

    /* Sidebar Brand */
    .pulse-brand {
        padding: 4px 0 10px 0;
        border-bottom: 1px solid #243449;
        margin-bottom: 12px;
    }
    .pulse-brand-name {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #38BDF8;
        line-height: 1.1;
    }
    .pulse-brand-sub {
        font-size: 0.75rem;
        color: #94A3B8;
        margin-top: 3px;
    }

    /* Badges */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .badge-good {
        background-color: rgba(52, 211, 153, 0.14);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.35);
    }
    .badge-degraded {
        background-color: rgba(251, 191, 36, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.35);
    }
    .badge-unavailable {
        background-color: rgba(248, 113, 113, 0.14);
        color: #F87171;
        border: 1px solid rgba(248, 113, 113, 0.35);
    }
    .badge-info {
        background-color: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .badge-neutral {
        background-color: rgba(148, 163, 184, 0.14);
        color: #94A3B8;
        border: 1px solid rgba(148, 163, 184, 0.30);
    }

    /* Disclaimer */
    .disclaimer-bar {
        background-color: #0F172A;
        border: 1px solid #243449;
        border-left: 3px solid #38BDF8;
        padding: 9px 14px;
        border-radius: 6px;
        font-size: 0.81rem;
        color: #94A3B8;
        margin-bottom: 16px;
    }
    .disclaimer-bar strong {
        color: #F8FAFC;
    }

    /* Explanation Box */
    .pulse-explain {
        background-color: #111E30;
        border: 1px solid #243449;
        border-left: 3px solid #818CF8;
        border-radius: 8px;
        padding: 12px 16px;
        font-size: 0.86rem;
        color: #F8FAFC;
        line-height: 1.5;
        margin-bottom: 12px;
    }

    /* Dividers & Buttons */
    hr {
        border-color: #243449 !important;
    }
    .stButton > button[kind="primary"] {
        background-color: #38BDF8;
        color: #0B1220;
        font-weight: 600;
        border: none;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #7DD3FC;
        color: #0B1220;
    }
</style>
"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def quality_badge_html(status: QualityStatus) -> str:
    if status == QualityStatus.GOOD:
        return '<span class="badge badge-good">GOOD</span>'
    if status == QualityStatus.DEGRADED:
        return '<span class="badge badge-degraded">DEGRADED</span>'
    return '<span class="badge badge-unavailable">UNAVAILABLE</span>'


def reliability_badge_html(outcome: ReliabilityOutcome) -> str:
    if outcome == ReliabilityOutcome.RELIABLE_ANALYSIS:
        return '<span class="badge badge-good">RELIABLE ANALYSIS</span>'
    if outcome == ReliabilityOutcome.DEGRADED_ANALYSIS:
        return '<span class="badge badge-degraded">DEGRADED ANALYSIS</span>'
    if outcome == ReliabilityOutcome.INSUFFICIENT_INFORMATION:
        return '<span class="badge badge-info">INSUFFICIENT INFORMATION</span>'
    return '<span class="badge badge-unavailable">SYSTEM UNAVAILABLE</span>'


def execution_status_badge_html(status: str) -> str:
    s = status.lower()
    if s == "completed":
        return '<span class="badge badge-good">COMPLETED</span>'
    if s == "running":
        return '<span class="badge badge-info">RUNNING</span>'
    if s == "failed":
        return '<span class="badge badge-unavailable">FAILED</span>'
    return '<span class="badge badge-neutral">NOT EXECUTED</span>'


def render_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="pulse-card-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="pulse-card">
            <div class="pulse-card-label">{label}</div>
            <div class="pulse-card-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def plotly_dark_layout(fig, title: str = "", height: int = 280):
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F8FAFC", size=14)),
        height=height,
        template="plotly_dark",
        paper_bgcolor="#111E30",
        plot_bgcolor="#0B1220",
        margin=dict(l=46, r=20, t=42, b=36),
        font=dict(family="Inter, sans-serif", color="#94A3B8", size=12),
        xaxis=dict(gridcolor="#1B293D", zerolinecolor="#243449"),
        yaxis=dict(gridcolor="#1B293D", zerolinecolor="#243449"),
        legend=dict(bgcolor="rgba(17,30,48,0.7)", bordercolor="#243449", borderwidth=1),
    )
    return fig
