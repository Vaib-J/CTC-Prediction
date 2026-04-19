# =============================================================================
# app.py
# Entry point — run with:  streamlit run app.py
# =============================================================================

import sys, os

# Make sure project root is on the path so all imports resolve cleanly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from components.styles import inject_css
from src.loader import load_bundle

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title  = "CTC Predictor · HR Dashboard",
    page_icon   = "💼",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
inject_css()

# ── Load model (cached) ───────────────────────────────────────────────────────
bundle = load_bundle()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class='sidebar-logo'>
        <div class='logo-icon'>💼</div>
        <div class='logo-title'>CTC Predictor</div>
        <div class='logo-sub'>HR Analytics · Company X</div>
    </div>
    <hr class='sidebar-divider'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        options=[
            "🎯  Quick Predict",
            "🔬  Advanced Predict",
            "📊  Model Performance",
            "📈  Data Insights",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr class='sidebar-divider'>", unsafe_allow_html=True)

    tm = bundle["test_metrics"]
    st.markdown(f"""
    <div class='sidebar-stat'>
        <div>Model · HistGradientBoosting</div>
        <div>Dataset · {bundle['n_rows']:,} records</div>
        <div>Test R² · <span class='stat-hi'>{tm['R2']:.4f}</span></div>
        <div>MAPE &nbsp;· <span class='stat-hi'>{tm['MAPE']:.2f}%</span></div>
    </div>
    """, unsafe_allow_html=True)

# ── Page routing ──────────────────────────────────────────────────────────────
if "Quick" in page:
    from pages.quick_predict import render
elif "Advanced" in page:
    from pages.advanced_predict import render
elif "Performance" in page:
    from pages.model_performance import render
else:
    from pages.data_insights import render

render(bundle)
