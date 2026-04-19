# =============================================================================
# config.py
# Central configuration — paths, constants, and Plotly theme
# =============================================================================

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data", "expected_ctc.csv")
MODEL_PATH  = os.path.join(BASE_DIR, "outputs", "ctc_model.pkl")

# ── Domain constants ──────────────────────────────────────────────────────────
CURRENT_YEAR = 2024
SEED         = 42

EDUCATION_LEVELS = ["Under Grad", "Grad", "PG", "Doctorate"]
RATING_ORDER     = ["D", "C", "B", "A", "Key_Performer"]
SALARY_BINS      = [0, 1_000_000, 2_000_000, 3_000_000, 4_000_000, float("inf")]
SALARY_LABELS    = ["< 10L", "10–20L", "20–30L", "30–40L", "> 40L"]

# ── Color palette ─────────────────────────────────────────────────────────────
class Colors:
    BLUE        = "#3b82f6"
    GREEN       = "#22c55e"
    AMBER       = "#f59e0b"
    RED         = "#ef4444"
    PURPLE      = "#8b5cf6"
    CYAN        = "#06b6d4"
    MUTED       = "#8b92b3"
    TEXT        = "#e2e5f1"
    TEXT_DIM    = "#c4c9e2"
    BG          = "#0f1117"
    BG_CARD     = "#1e2235"
    BG_SIDEBAR  = "#1a1d29"
    BORDER      = "#2d3147"
    BORDER_BLUE = "#2563eb"

# ── Plotly layout defaults ────────────────────────────────────────────────────
PLOTLY_BASE = dict(
    paper_bgcolor = Colors.BG,
    plot_bgcolor  = Colors.BG,
    font          = dict(color=Colors.TEXT_DIM, family="DM Sans, sans-serif", size=12),
    margin        = dict(l=10, r=10, t=44, b=10),
    colorway      = [Colors.BLUE, Colors.GREEN, Colors.AMBER,
                     Colors.RED, Colors.PURPLE, Colors.CYAN],
    xaxis         = dict(gridcolor="#1e2235", zerolinecolor="#1e2235",
                         tickfont=dict(color=Colors.MUTED)),
    yaxis         = dict(gridcolor="#1e2235", zerolinecolor="#1e2235",
                         tickfont=dict(color=Colors.MUTED)),
    legend        = dict(bgcolor="rgba(0,0,0,0)", bordercolor=Colors.BORDER,
                         font=dict(color=Colors.TEXT_DIM)),
)

def plotly_title(text: str) -> dict:
    return dict(text=text, font=dict(size=14, color=Colors.TEXT), pad=dict(b=8))
