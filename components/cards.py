# =============================================================================
# components/cards.py
# Reusable HTML card components rendered via st.markdown
# =============================================================================

import streamlit as st
from config import Colors


def metric_card(label: str, value: str, delta: str = "") -> str:
    """Return HTML for a single metric card (render with unsafe_allow_html)."""
    delta_html = f"<div class='m-delta'>{delta}</div>" if delta else ""
    return f"""
    <div class='metric-card'>
        <div class='m-label'>{label}</div>
        <div class='m-value'>{value}</div>
        {delta_html}
    </div>"""


def metric_row(items: list[tuple]) -> None:
    """
    Render a row of metric cards.
    items: list of (label, value, delta) tuples — delta is optional.
    """
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        label = item[0]
        value = item[1]
        delta = item[2] if len(item) > 2 else ""
        col.markdown(metric_card(label, value, delta), unsafe_allow_html=True)


def prediction_hero(pred: int, lo: int, hi: int) -> None:
    """Render the large CTC prediction hero card."""
    st.markdown(f"""
    <div class='predict-hero'>
        <div class='ph-label'>Expected CTC</div>
        <div class='ph-value'>₹{pred:,}</div>
        <div class='ph-range'>₹{lo:,} &nbsp;—&nbsp; ₹{hi:,}</div>
        <div class='ph-band-note'>RECOMMENDED SALARY BAND  ·  ±10%</div>
    </div>
    """, unsafe_allow_html=True)


def section_header(title: str) -> None:
    """Render a styled section divider with title."""
    st.markdown(f"<div class='section-header'>{title}</div>",
                unsafe_allow_html=True)


def info_box(message: str) -> None:
    """Green-accented info / success message box."""
    st.markdown(f"<div class='info-box'>✅  {message}</div>",
                unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    """Render page title + subtitle block."""
    st.markdown(f"<div class='page-title'>{title}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-subtitle'>{subtitle}</div>", unsafe_allow_html=True)
