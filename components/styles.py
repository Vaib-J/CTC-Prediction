# =============================================================================
# components/styles.py
# Global CSS — injected once from app.py via inject_css()
# =============================================================================

import streamlit as st


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700;800&family=DM+Mono:wght@400;500&display=swap');

/* ── Root & layout ──────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

.stApp {
    background-color: #0f1117;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141722 0%, #0f1117 100%);
    border-right: 1px solid #1e2235;
}

/* ── Typography ─────────────────────────────────────────────────────────── */
h1, h2, h3 { font-family: 'DM Sans', sans-serif; }

.page-title {
    font-size: 26px;
    font-weight: 800;
    color: #e2e5f1;
    margin-bottom: 4px;
    letter-spacing: -0.3px;
}
.page-subtitle {
    font-size: 13px;
    color: #5b6180;
    margin-bottom: 28px;
    font-weight: 400;
}
.section-header {
    font-size: 15px;
    font-weight: 700;
    color: #c4c9e2;
    margin: 28px 0 14px;
    padding-bottom: 8px;
    border-bottom: 1px solid #1e2235;
    letter-spacing: 0.2px;
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 1.4px;
}

/* ── Metric cards ───────────────────────────────────────────────────────── */
.metric-card {
    background: #141722;
    border: 1px solid #1e2235;
    border-radius: 10px;
    padding: 18px 20px;
    text-align: center;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #2d3147; }
.metric-card .m-label {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #4b5280;
    margin-bottom: 6px;
}
.metric-card .m-value {
    font-size: 24px;
    font-weight: 700;
    color: #e2e5f1;
    font-family: 'DM Mono', monospace;
    line-height: 1;
}
.metric-card .m-delta {
    font-size: 11px;
    color: #22c55e;
    margin-top: 5px;
    font-weight: 500;
}

/* ── Prediction hero card ───────────────────────────────────────────────── */
.predict-hero {
    background: linear-gradient(135deg, #0d1f3c 0%, #0a1628 100%);
    border: 1px solid #1d3a6b;
    border-radius: 14px;
    padding: 32px 28px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.predict-hero::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(59,130,246,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.predict-hero .ph-label {
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #3b82f6;
    margin-bottom: 10px;
    font-weight: 600;
}
.predict-hero .ph-value {
    font-size: 46px;
    font-weight: 800;
    color: #ffffff;
    font-family: 'DM Mono', monospace;
    line-height: 1;
    letter-spacing: -1px;
}
.predict-hero .ph-range {
    font-size: 14px;
    color: #60a5fa;
    margin-top: 10px;
    font-family: 'DM Mono', monospace;
}
.predict-hero .ph-band-note {
    font-size: 10px;
    color: #2d4a7a;
    margin-top: 5px;
    letter-spacing: 0.5px;
}

/* ── Sidebar nav ────────────────────────────────────────────────────────── */
.sidebar-logo {
    text-align: center;
    padding: 20px 0 8px;
}
.sidebar-logo .logo-icon { font-size: 36px; }
.sidebar-logo .logo-title {
    font-size: 16px;
    font-weight: 700;
    color: #e2e5f1;
    margin-top: 6px;
}
.sidebar-logo .logo-sub {
    font-size: 11px;
    color: #3b4266;
    margin-top: 2px;
}
.sidebar-stat {
    font-size: 11px;
    color: #3b4266;
    text-align: center;
    line-height: 1.8;
}
.sidebar-stat .stat-hi { color: #22c55e; font-family: 'DM Mono', monospace; }
.sidebar-divider {
    border: none;
    border-top: 1px solid #1e2235;
    margin: 14px 0;
}

/* ── Streamlit widget overrides ─────────────────────────────────────────── */
.stSelectbox label, .stSlider label, .stNumberInput label,
.stRadio label, .stCheckbox label, .stTextInput label {
    color: #8b92b3 !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    letter-spacing: 0.3px !important;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background-color: #141722;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #4b5280;
    font-size: 13px;
    font-weight: 500;
    border-radius: 6px;
    padding: 6px 14px;
}
.stTabs [aria-selected="true"] {
    background-color: #1e2235 !important;
    color: #60a5fa !important;
}

/* Dataframe */
.stDataFrame { border: 1px solid #1e2235 !important; border-radius: 8px; }

/* Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    border: none;
    border-radius: 8px;
    font-weight: 600;
    letter-spacing: 0.3px;
    color: white;
    padding: 12px 24px;
    transition: all 0.2s;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
    box-shadow: 0 4px 20px rgba(59,130,246,0.35);
    transform: translateY(-1px);
}

/* Form styling */
[data-testid="stForm"] {
    background: #141722;
    border: 1px solid #1e2235;
    border-radius: 12px;
    padding: 20px;
}

/* Info/success box */
.info-box {
    background: #0f2417;
    border-left: 3px solid #22c55e;
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 12px;
    color: #6ee7b7;
    margin: 12px 0;
}
</style>
"""


def inject_css() -> None:
    """Call once in app.py to apply global styles."""
    st.markdown(CSS, unsafe_allow_html=True)
