# =============================================================================
# pages/quick_predict.py
# Quick Predict page — minimal inputs for fast salary estimation
# =============================================================================

import streamlit as st
from components.cards import page_header, prediction_hero, metric_row, section_header
from components.charts import gauge_chart, salary_position_histogram
from src.predictor import predict_ctc, build_candidate_quick


def render(bundle: dict) -> None:
    page_header(
        "🎯 Quick CTC Predictor",
        "Enter the key candidate factors to get an instant salary recommendation.",
    )

    unique_vals = bundle["unique_vals"]
    dept_choices = ["NA"] + sorted(
        [x for x in unique_vals["Department"] if x not in ("NA", "Unknown")]
    )

    # ── Input + Result columns ────────────────────────────────────────────────
    col_inputs, col_result = st.columns([1.15, 1], gap="large")

    with col_inputs:
        section_header("Candidate Profile")

        r1a, r1b = st.columns(2)
        with r1a:
            total_exp   = st.slider("Total Experience (years)", 0, 30, 8)
            current_ctc = st.number_input("Current CTC (₹)", 0, 10_000_000,
                                           1_500_000, 50_000, format="%d")
        with r1b:
            exp_field   = st.slider("Experience in Field (years)",
                                    0, 30, min(total_exp, 5))
            education   = st.selectbox("Education Level",
                                       ["Under Grad", "Grad", "PG", "Doctorate"],
                                       index=2)

        r2a, r2b = st.columns(2)
        with r2a:
            appraisal   = st.selectbox("Last Appraisal Rating",
                                       ["NA (Fresher)", "D", "C", "B", "A", "Key_Performer"],
                                       index=4)
            department  = st.selectbox("Department", dept_choices, index=1)
        with r2b:
            inhand      = st.radio("Has Inhand Offer?", ["No", "Yes"], horizontal=True)
            has_phd     = st.radio("Has PhD?", ["No", "Yes"], horizontal=True) == "Yes"

        r3a, r3b = st.columns(2)
        with r3a:
            no_companies   = st.slider("Companies Worked At", 0, 10, 3)
        with r3b:
            certifications = st.slider("Certifications", 0, 10, 1)

    # ── Build candidate + predict ─────────────────────────────────────────────
    candidate = build_candidate_quick(
        total_exp, exp_field, int(current_ctc), education,
        appraisal, department, inhand, has_phd,
        no_companies, certifications,
    )
    r = predict_ctc(candidate, bundle)

    with col_result:
        section_header("Prediction")

        prediction_hero(r["pred"], r["lo"], r["hi"])
        st.markdown("<br>", unsafe_allow_html=True)

        # Gauge
        st.plotly_chart(
            gauge_chart(r["pred_lakh"], current_ctc / 1e5),
            use_container_width=True,
        )

        # Mini KPI row
        hike_str = f"{r['hike_pct']:+.1f}%"
        metric_row([
            ("Salary Hike",   hike_str,              "vs current CTC"),
            ("Monthly",       f"₹{r['monthly']:,}",  "per month"),
            ("Band Width",    f"₹{r['band_width']:,}", "±10% range"),
        ])

    # ── Dataset position chart ────────────────────────────────────────────────
    section_header("How This Compares to the Full Dataset")
    st.plotly_chart(
        salary_position_histogram(bundle["salary_hist"], r["pred"], r["lo"], r["hi"]),
        use_container_width=True,
    )
