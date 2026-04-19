# =============================================================================
# pages/model_performance.py
# Model Performance page — metrics, comparison charts, CV, feature importance
# =============================================================================

import pandas as pd
import streamlit as st
from components.cards import page_header, section_header, metric_row, info_box
from components.charts import (
    model_comparison_bar, cv_bar, actual_vs_predicted,
    band_accuracy_bar, feature_importance_bar,
)


def render(bundle: dict) -> None:
    page_header(
        "📊 Model Performance",
        "Full evaluation metrics, cross-validation results, and model comparison.",
    )

    tm  = bundle["test_metrics"]
    cdf = bundle["model_comparison"]
    best_name = cdf.loc[cdf["RMSE"].idxmin(), "Model"]

    # ── KPI row ───────────────────────────────────────────────────────────────
    metric_row([
        ("Test R²",      f"{tm['R2']:.4f}",           "Variance explained"),
        ("RMSE",         f"₹{tm['RMSE']:>,.0f}",       "Avg prediction error"),
        ("MAE",          f"₹{tm['MAE']:>,.0f}",        "Median salary error"),
        ("MAPE",         f"{tm['MAPE']:.2f}%",          "Avg percentage error"),
        ("CV R² Mean",   f"{bundle['cv_r2_mean']:.4f}", f"± {bundle['cv_r2_std']:.4f} std"),
    ])

    # ── Model comparison ──────────────────────────────────────────────────────
    section_header("Model Comparison (Validation Set)")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(
            model_comparison_bar(cdf, "RMSE", best_name, "RMSE — Lower is Better"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            model_comparison_bar(cdf, "R2", best_name, "R² — Higher is Better"),
            use_container_width=True,
        )

    # Comparison table
    disp = cdf.copy()
    disp["RMSE"] = disp["RMSE"].apply(lambda x: f"₹{x:>12,.0f}")
    disp["MAE"]  = disp["MAE"].apply(lambda x: f"₹{x:>12,.0f}")
    disp["R2"]   = disp["R2"].apply(lambda x: f"{x:.4f}")
    disp["MAPE"] = disp["MAPE"].apply(lambda x: f"{x:.2f}%")
    st.dataframe(disp, use_container_width=True, hide_index=True)

    # ── CV + Actual vs Predicted ──────────────────────────────────────────────
    section_header("Cross-Validation & Prediction Quality")
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        st.plotly_chart(
            cv_bar(bundle["cv_r2"].tolist(), bundle["cv_r2_mean"]),
            use_container_width=True,
        )
    with c4:
        st.plotly_chart(
            actual_vs_predicted(bundle["scatter_data"]),
            use_container_width=True,
        )

    # ── Salary band accuracy ──────────────────────────────────────────────────
    section_header("Accuracy by Salary Band")
    band = bundle["band_accuracy"]
    c5, c6 = st.columns(2, gap="medium")
    with c5:
        st.plotly_chart(
            band_accuracy_bar(band, "Mean_Error_Pct",
                              "Mean Error % (+ = over-predict)"),
            use_container_width=True,
        )
    with c6:
        st.plotly_chart(
            band_accuracy_bar(band, "MAE", "MAE (₹) by Salary Band"),
            use_container_width=True,
        )

    # ── Feature importance ────────────────────────────────────────────────────
    section_header("Feature Importance — Permutation Method")
    st.plotly_chart(
        feature_importance_bar(bundle["feat_importances"]),
        use_container_width=True,
    )

    # ── Model info footer ─────────────────────────────────────────────────────
    info_box(
        f"Best Model: HistGradientBoostingRegressor (sklearn)  |  "
        f"Params: {bundle['best_params']}"
    )
