# =============================================================================
# pages/data_insights.py
# Data Insights page — EDA charts, distributions, and salary drivers
# =============================================================================

import streamlit as st
from config import Colors
from components.cards import page_header, section_header, metric_row
from components.charts import (
    salary_histogram, experience_trend,
    education_bar, appraisal_bar,
    department_bar, correlation_heatmap,
)


def render(bundle: dict) -> None:
    page_header(
        "📈 Data Insights",
        "Explore patterns in the 25,000-candidate training dataset.",
    )

    stats = bundle["target_stats"]

    # ── Dataset overview KPIs ─────────────────────────────────────────────────
    metric_row([
        ("Total Records", f"{int(bundle['n_rows']):,}",   "training candidates"),
        ("Min CTC",       f"₹{stats['min']:,.0f}",         "lowest salary"),
        ("Median CTC",    f"₹{stats['50%']:,.0f}",         "50th percentile"),
        ("Mean CTC",      f"₹{stats['mean']:,.0f}",        "average salary"),
        ("Max CTC",       f"₹{stats['max']:,.0f}",         "highest salary"),
    ])

    # ── Salary distributions ──────────────────────────────────────────────────
    section_header("Salary Distributions")
    d1, d2 = st.columns(2, gap="medium")
    with d1:
        st.plotly_chart(
            salary_histogram(bundle["salary_hist"], Colors.BLUE,
                             "Expected CTC — Raw Distribution",
                             "Expected CTC (₹)"),
            use_container_width=True,
        )
    with d2:
        st.plotly_chart(
            salary_histogram(bundle["log_hist"], Colors.GREEN,
                             "Expected CTC — Log Transformed (Approx. Normal)",
                             "log(Expected CTC + 1)"),
            use_container_width=True,
        )

    # ── Experience trend ──────────────────────────────────────────────────────
    section_header("Experience vs Expected CTC")
    st.plotly_chart(
        experience_trend(bundle["exp_ctc"]),
        use_container_width=True,
    )

    # ── Education & Appraisal ─────────────────────────────────────────────────
    section_header("Education & Appraisal Impact")
    e1, e2 = st.columns(2, gap="medium")
    with e1:
        st.plotly_chart(education_bar(bundle["edu_ctc"]), use_container_width=True)
    with e2:
        st.plotly_chart(appraisal_bar(bundle["rating_ctc"]), use_container_width=True)

    # ── Department breakdown ──────────────────────────────────────────────────
    section_header("Top Departments by Median CTC")
    st.plotly_chart(department_bar(bundle["dept_ctc"]), use_container_width=True)

    # ── Correlation heatmap ───────────────────────────────────────────────────
    section_header("Feature Correlation Matrix")
    st.plotly_chart(correlation_heatmap(bundle["corr_matrix"]), use_container_width=True)
