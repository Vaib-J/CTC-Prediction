# =============================================================================
# components/charts.py
# All Plotly chart builders — each returns a go.Figure, ready to render
# =============================================================================

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from config import Colors, PLOTLY_BASE, plotly_title


def _base(fig: go.Figure, title: str = "", height: int = 320) -> go.Figure:
    """Apply shared layout defaults to any figure."""
    fig.update_layout(**PLOTLY_BASE, title=plotly_title(title), height=height)
    return fig


# ── Prediction charts ─────────────────────────────────────────────────────────

def gauge_chart(pred_lakh: float, current_lakh: float, max_val: float = None) -> go.Figure:
    """Gauge showing predicted CTC in Lakhs vs current."""
    axis_max = max_val or max(80, pred_lakh * 1.5)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pred_lakh,
        delta={
            "reference": current_lakh,
            "valueformat": ".1f",
            "suffix": "L",
            "prefix": "Current: ",
        },
        number={"suffix": "L", "valueformat": ".1f",
                "font": {"size": 36, "color": Colors.TEXT}},
        gauge={
            "axis": {"range": [0, axis_max],
                     "tickcolor": Colors.MUTED,
                     "tickfont": {"color": Colors.MUTED, "size": 10}},
            "bar":  {"color": Colors.BLUE, "thickness": 0.22},
            "bgcolor": Colors.BG_CARD,
            "bordercolor": Colors.BORDER,
            "steps": [
                {"range": [0,         axis_max * 0.25], "color": "#131826"},
                {"range": [axis_max * 0.25, axis_max * 0.60], "color": "#141a2b"},
                {"range": [axis_max * 0.60, axis_max],  "color": "#111928"},
            ],
            "threshold": {
                "line": {"color": Colors.GREEN, "width": 3},
                "thickness": 0.8,
                "value": pred_lakh,
            },
        },
        title={"text": "Predicted CTC (₹ Lakhs)",
               "font": {"color": Colors.MUTED, "size": 12}},
    ))
    fig.update_layout(**PLOTLY_BASE, height=230,
                      margin=dict(l=20, r=20, t=55, b=0))
    return fig


def salary_position_histogram(hist_data: dict, pred: int,
                               lo: int, hi: int) -> go.Figure:
    """Histogram of all salaries with prediction marker and band overlay."""
    bins = hist_data["bins"]
    mids = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=mids, y=hist_data["counts"],
        marker_color=Colors.BLUE, marker_opacity=0.65,
        hovertemplate="₹%{x:,.0f}<br>Count: %{y}<extra></extra>",
    ))
    fig.add_vline(x=pred, line_color=Colors.GREEN, line_width=2.5,
                  annotation_text=f"  Prediction ₹{pred:,.0f}",
                  annotation_font_color=Colors.GREEN, annotation_font_size=11)
    fig.add_vrect(x0=lo, x1=hi, fillcolor=Colors.GREEN,
                  opacity=0.07, line_width=0)

    _base(fig, "Where Your Prediction Falls in the Dataset", height=290)
    fig.update_layout(xaxis_title="Expected CTC (₹)", yaxis_title="Candidates",
                      showlegend=False, bargap=0.02)
    return fig


def waterfall_breakdown(current_ctc: int, pred: int) -> go.Figure:
    """Salary composition waterfall: Current → Predicted."""
    diff = pred - current_ctc
    # Heuristic attribution weights
    weights = {"Experience Boost": 0.38, "Education Premium": 0.24,
               "Appraisal Premium": 0.22, "Market Adjustment": 0.16}
    cats   = ["Current CTC"] + list(weights.keys()) + ["Expected CTC"]
    values = [current_ctc / 1e5] + [diff * w / 1e5 for w in weights.values()] + [pred / 1e5]
    measures = ["absolute"] + ["relative"] * len(weights) + ["total"]

    fig = go.Figure(go.Waterfall(
        x=cats, y=values, measure=measures,
        text=[f"₹{v*1e5:,.0f}" for v in values],
        textposition="outside",
        connector={"line": {"color": Colors.BORDER}},
        increasing={"marker": {"color": Colors.GREEN}},
        decreasing={"marker": {"color": Colors.RED}},
        totals={"marker": {"color": Colors.BLUE}},
        hovertemplate="%{x}<br>₹%{y:.2f}L<extra></extra>",
    ))
    _base(fig, "Salary Composition Breakdown", height=330)
    fig.update_layout(showlegend=False, yaxis_title="CTC (₹ Lakhs)")
    return fig


# ── Model performance charts ──────────────────────────────────────────────────

def model_comparison_bar(cdf: pd.DataFrame, metric: str,
                          best_name: str, title: str) -> go.Figure:
    """Horizontal bar chart comparing models on a given metric."""
    colors = [Colors.GREEN if "★" in m else Colors.BLUE for m in cdf["Model"]]
    is_rupee = metric in ("RMSE", "MAE")
    text = [f"₹{v:,.0f}" if is_rupee else f"{v:.4f}" for v in cdf[metric]]

    fig = go.Figure(go.Bar(
        x=cdf[metric], y=cdf["Model"],
        orientation="h",
        marker_color=colors,
        text=text, textposition="outside",
        hovertemplate="%{y}<br>" + metric + ": %{x:,.2f}<extra></extra>",
    ))
    _base(fig, title, height=310)
    fig.update_layout(xaxis_title=metric, yaxis=dict(autorange="reversed"))
    return fig


def cv_bar(cv_r2: list, mean_r2: float) -> go.Figure:
    """Bar chart of cross-validation R² per fold."""
    folds  = [f"Fold {i+1}" for i in range(len(cv_r2))]
    colors = [Colors.GREEN if v == max(cv_r2) else Colors.BLUE for v in cv_r2]

    fig = go.Figure(go.Bar(
        x=folds, y=cv_r2,
        marker_color=colors,
        text=[f"{v:.4f}" for v in cv_r2],
        textposition="outside",
        hovertemplate="%{x}<br>R²: %{y:.4f}<extra></extra>",
    ))
    fig.add_hline(y=mean_r2, line_dash="dash", line_color=Colors.AMBER,
                  annotation_text=f"Mean = {mean_r2:.4f}",
                  annotation_font_color=Colors.AMBER, annotation_font_size=11)
    _base(fig, "5-Fold Cross-Validation R²", height=300)
    fig.update_layout(yaxis_title="R²",
                      yaxis_range=[min(cv_r2) * 0.998, 1.001])
    return fig


def actual_vs_predicted(scatter_data: dict) -> go.Figure:
    """Scatter plot of actual vs predicted CTC on test set."""
    actual    = scatter_data["Actual"]
    predicted = scatter_data["Predicted"]
    max_val   = max(max(actual), max(predicted))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=actual, y=predicted, mode="markers",
        marker=dict(color=Colors.BLUE, size=4, opacity=0.35),
        hovertemplate="Actual: ₹%{x:,.0f}<br>Predicted: ₹%{y:,.0f}<extra></extra>",
        name="Predictions",
    ))
    fig.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val], mode="lines",
        line=dict(color=Colors.RED, dash="dash", width=1.8),
        name="Perfect Prediction",
    ))
    _base(fig, "Actual vs Predicted CTC (Test Set Sample)", height=300)
    fig.update_layout(xaxis_title="Actual CTC (₹)", yaxis_title="Predicted CTC (₹)")
    return fig


def band_accuracy_bar(band: pd.DataFrame, metric: str, title: str) -> go.Figure:
    """Bar chart of salary-band accuracy (error % or MAE)."""
    is_error = metric == "Mean_Error_Pct"
    vals = band[metric]
    if is_error:
        bar_colors = [
            Colors.GREEN  if abs(v) < 1 else
            Colors.AMBER  if abs(v) < 2 else
            Colors.RED    for v in vals
        ]
        text = [f"{v:+.2f}%" for v in vals]
    else:
        bar_colors = Colors.BLUE
        text = [f"₹{v:,.0f}" for v in vals]

    fig = go.Figure(go.Bar(
        x=band["Band"].astype(str), y=vals,
        marker_color=bar_colors,
        text=text, textposition="outside",
    ))
    if is_error:
        fig.add_hline(y=0, line_color="#ffffff", line_width=1, line_dash="dot")
    _base(fig, title, height=290)
    fig.update_layout(xaxis_title="Salary Band",
                      yaxis_title="Mean Error %" if is_error else "MAE (₹)")
    return fig


def feature_importance_bar(feat_imp: pd.Series, top_n: int = 20) -> go.Figure:
    """Horizontal bar chart of top-N permutation feature importances."""
    fi = feat_imp.head(top_n).sort_values()
    opacity_vals = [max(0.4, v / fi.max()) for v in fi.values]
    bar_colors = [f"rgba(59,130,246,{op:.2f})" for op in opacity_vals]

    fig = go.Figure(go.Bar(
        x=fi.values, y=fi.index,
        orientation="h",
        marker_color=bar_colors,
        text=[f"{v:.4f}" for v in fi.values],
        textposition="outside",
        hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
    ))
    _base(fig, f"Top {top_n} Features — Permutation Importance", height=490)
    fig.update_layout(xaxis_title="Mean Decrease in R²",
                      yaxis=dict(autorange="reversed"))
    return fig


# ── Data insight charts ───────────────────────────────────────────────────────

def salary_histogram(hist_data: dict, color: str, title: str,
                     x_label: str) -> go.Figure:
    """Generic salary histogram (raw or log)."""
    bins = hist_data["bins"]
    mids = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)]
    fig  = go.Figure(go.Bar(
        x=mids, y=hist_data["counts"],
        marker_color=color, marker_opacity=0.8,
        hovertemplate=f"{x_label}: %{{x:,.2f}}<br>Count: %{{y}}<extra></extra>",
    ))
    _base(fig, title, height=270)
    fig.update_layout(xaxis_title=x_label, yaxis_title="Count", bargap=0.02)
    return fig


def experience_trend(exp_ctc: pd.DataFrame) -> go.Figure:
    """Line chart of Experience vs Mean/Median CTC with confidence band."""
    fig = go.Figure()

    # Confidence band
    upper = (exp_ctc["Mean_CTC"] + exp_ctc["Std_CTC"]) / 1e5
    lower = (exp_ctc["Mean_CTC"] - exp_ctc["Std_CTC"]) / 1e5
    x_band = pd.concat([exp_ctc["Experience"],
                        exp_ctc["Experience"][::-1]]).reset_index(drop=True)
    y_band = pd.concat([upper, lower[::-1]]).reset_index(drop=True)

    fig.add_trace(go.Scatter(
        x=x_band, y=y_band, fill="toself",
        fillcolor="rgba(59,130,246,0.07)",
        line=dict(color="rgba(59,130,246,0)"),
        name="±1 Std Dev",
    ))
    fig.add_trace(go.Scatter(
        x=exp_ctc["Experience"], y=exp_ctc["Mean_CTC"] / 1e5,
        mode="lines+markers",
        name="Mean CTC",
        line=dict(color=Colors.BLUE, width=2.5),
        marker=dict(size=5),
        customdata=exp_ctc["Mean_CTC"],
        hovertemplate="Exp: %{x} yrs<br>Mean: ₹%{customdata:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=exp_ctc["Experience"], y=exp_ctc["Median_CTC"] / 1e5,
        mode="lines+markers",
        name="Median CTC",
        line=dict(color=Colors.GREEN, width=2.5, dash="dot"),
        marker=dict(size=5),
        customdata=exp_ctc["Median_CTC"],
        hovertemplate="Exp: %{x} yrs<br>Median: ₹%{customdata:,.0f}<extra></extra>",
    ))

    _base(fig, "Years of Experience vs Expected CTC (₹ Lakhs)", height=310)
    fig.update_layout(xaxis_title="Years of Experience",
                      yaxis_title="CTC (₹ Lakhs)")
    return fig


def education_bar(edu_ctc: pd.DataFrame) -> go.Figure:
    """Bar chart of education level vs median CTC."""
    edu = edu_ctc.dropna()
    palette = [Colors.BLUE, Colors.GREEN, Colors.AMBER, Colors.PURPLE]
    fig = go.Figure(go.Bar(
        x=edu["Education"], y=edu["median"] / 1e5,
        marker_color=palette[:len(edu)],
        text=[f"₹{v/1e5:.1f}L" for v in edu["median"]],
        textposition="outside",
        customdata=edu["median"],
        hovertemplate="%{x}<br>Median CTC: ₹%{customdata:,.0f}<extra></extra>",
    ))
    _base(fig, "Education Level vs Median Expected CTC", height=290)
    fig.update_layout(xaxis_title="Education Level",
                      yaxis_title="Median CTC (₹ Lakhs)",
                      showlegend=False)
    return fig


def appraisal_bar(rating_ctc: pd.DataFrame) -> go.Figure:
    """Bar chart of appraisal rating vs median CTC."""
    rat     = rating_ctc.dropna()
    palette = [Colors.RED, Colors.AMBER, Colors.BLUE,
               Colors.GREEN, Colors.PURPLE]
    fig = go.Figure(go.Bar(
        x=rat["Last_Appraisal_Rating"], y=rat["median"] / 1e5,
        marker_color=palette[:len(rat)],
        text=[f"₹{v/1e5:.1f}L" for v in rat["median"]],
        textposition="outside",
        customdata=rat["median"],
        hovertemplate="%{x}<br>Median CTC: ₹%{customdata:,.0f}<extra></extra>",
    ))
    _base(fig, "Appraisal Rating vs Median Expected CTC", height=290)
    fig.update_layout(xaxis_title="Appraisal Rating",
                      yaxis_title="Median CTC (₹ Lakhs)",
                      showlegend=False)
    return fig


def department_bar(dept_ctc: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of top departments by median CTC."""
    n = len(dept_ctc)
    opacities = [0.5 + 0.5 * i / n for i in range(n)]
    colors    = [f"rgba(59,130,246,{op:.2f})" for op in opacities]

    fig = go.Figure(go.Bar(
        x=dept_ctc["median"] / 1e5, y=dept_ctc["Department"],
        orientation="h",
        marker_color=colors,
        text=[f"₹{v/1e5:.1f}L  ({c:,})" for v, c
              in zip(dept_ctc["median"], dept_ctc["count"])],
        textposition="outside",
        customdata=dept_ctc["median"],
        hovertemplate="%{y}<br>Median: ₹%{customdata:,.0f}<extra></extra>",
    ))
    _base(fig, "Top Departments — Median Expected CTC (₹ Lakhs)", height=390)
    fig.update_layout(xaxis_title="Median CTC (₹ Lakhs)",
                      yaxis=dict(autorange="reversed"))
    return fig


def correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    """Annotated heatmap of numeric feature correlations."""
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdBu", reversescale=True,
        zmin=-1, zmax=1,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont={"size": 10, "color": "white"},
        hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
    ))
    _base(fig, "Numeric Feature Correlation Matrix", height=400)
    return fig
