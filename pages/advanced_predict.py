# =============================================================================
# pages/advanced_predict.py
# Advanced Predict page — all 20+ inputs for maximum accuracy
# =============================================================================

import pandas as pd
import streamlit as st
from config import CURRENT_YEAR
from components.cards import page_header, prediction_hero, metric_row, section_header
from components.charts import gauge_chart, waterfall_breakdown
from src.predictor import predict_ctc


def render(bundle: dict) -> None:
    page_header(
        "🔬 Advanced CTC Predictor",
        "Fill in all candidate attributes for the most precise salary recommendation.",
    )

    uv = bundle["unique_vals"]

    def _choices(key: str) -> list[str]:
        return ["Unknown"] + [x for x in uv[key] if x not in ("NA", "Unknown")]

    # ── Form ──────────────────────────────────────────────────────────────────
    with st.form("advanced_form", border=False):

        # -- Experience & Pay --
        section_header("Experience & Compensation")
        ea, eb, ec = st.columns(3)
        with ea:
            total_exp   = st.slider("Total Experience (years)", 0, 30, 8)
            current_ctc = st.number_input("Current CTC (₹)", 0, 10_000_000,
                                           1_500_000, 50_000, format="%d")
        with eb:
            exp_field    = st.slider("Experience in Field (years)", 0, 30, 5)
            no_companies = st.slider("Companies Worked At", 0, 10, 3)
        with ec:
            inhand     = st.radio("Inhand Offer?",         ["No", "Yes"], horizontal=True)
            int_degree = st.radio("International Degree?", ["No", "Yes"], horizontal=True)

        # -- Role & Department --
        section_header("Role & Department")
        ra, rb, rc, rd = st.columns(4)
        with ra: department  = st.selectbox("Department",   _choices("Department"))
        with rb: role        = st.selectbox("Role",         _choices("Role"))
        with rc: industry    = st.selectbox("Industry",     _choices("Industry"))
        with rd: org         = st.selectbox("Organization", _choices("Organization"))

        re, rf = st.columns(2)
        with re: designation = st.selectbox("Designation", _choices("Designation"))
        with rf: appraisal   = st.selectbox("Appraisal Rating",
                                            ["NA (Fresher)", "D", "C", "B", "A", "Key_Performer"],
                                            index=4)

        # -- Education --
        section_header("Education")
        ga, gb, gc = st.columns(3)
        with ga:
            education  = st.selectbox("Education Level",
                                      ["Under Grad", "Grad", "PG", "Doctorate"], index=2)
            grad_spec  = st.selectbox("Graduation Specialization",
                                      _choices("Graduation_Specialization"))
            grad_year  = st.number_input("Graduation Year",
                                          1970, CURRENT_YEAR, CURRENT_YEAR - 10)
        with gb:
            has_pg   = st.checkbox("Has Post-Graduation", value=True)
            pg_year  = st.number_input("PG Year", 1970, CURRENT_YEAR,
                                        CURRENT_YEAR - 8, disabled=not has_pg)
        with gc:
            has_phd  = st.checkbox("Has PhD", value=False)
            phd_year = st.number_input("PhD Year", 1970, CURRENT_YEAR,
                                        CURRENT_YEAR - 4, disabled=not has_phd)

        # -- Location & Skills --
        section_header("Location & Skills")
        la, lb, lc, ld = st.columns(4)
        with la: curr_loc      = st.selectbox("Current Location",   sorted(uv["Curent_Location"]))
        with lb: pref_loc      = st.selectbox("Preferred Location", sorted(uv["Preferred_location"]))
        with lc: publications  = st.slider("Publications",  0, 15, 0)
        with ld: certifications = st.slider("Certifications", 0, 10, 1)

        submitted = st.form_submit_button(
            "🔮  Predict Expected CTC",
            use_container_width=True,
            type="primary",
        )

    # ── Prediction ────────────────────────────────────────────────────────────
    if not submitted:
        st.info("Fill in the form above and click **Predict** to see the result.", icon="💡")
        return

    appraisal_clean = "NA" if "Fresher" in appraisal else appraisal

    candidate = {
        "Total_Experience":                  total_exp,
        "Total_Experience_in_field_applied": exp_field,
        "Department":                        department,
        "Role":                              role,
        "Industry":                          industry,
        "Organization":                      org,
        "Designation":                       designation,
        "Education":                         education,
        "Graduation_Specialization":         grad_spec,
        "Passing_Year_Of_Graduation":        int(grad_year),
        "PG_Specialization":   "Unknown" if has_pg  else None,
        "Passing_Year_Of_PG":  int(pg_year)  if has_pg  else None,
        "PHD_Specialization":  "Unknown" if has_phd else None,
        "Passing_Year_Of_PHD": int(phd_year) if has_phd else None,
        "Curent_Location":                   curr_loc,
        "Preferred_location":                pref_loc,
        "Current_CTC":                       int(current_ctc),
        "Inhand_Offer":                      "Y" if inhand == "Yes" else "N",
        "Last_Appraisal_Rating":             appraisal_clean,
        "No_Of_Companies_worked":            no_companies,
        "Number_of_Publications":            publications,
        "Certifications":                    certifications,
        "International_degree_any":          1 if int_degree == "Yes" else 0,
    }

    r = predict_ctc(candidate, bundle)

    # ── Results layout ────────────────────────────────────────────────────────
    res_col, chart_col = st.columns(2, gap="large")

    with res_col:
        section_header("Prediction Result")
        prediction_hero(r["pred"], r["lo"], r["hi"])
        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(gauge_chart(r["pred_lakh"], int(current_ctc) / 1e5),
                        use_container_width=True)

        metric_row([
            ("Hike %",      f"{r['hike_pct']:+.1f}%",   "vs current CTC"),
            ("In Lakhs",    f"₹{r['pred_lakh']:.1f}L",  "annual"),
            ("Monthly",     f"₹{r['monthly']:,}",        "per month"),
            ("Band Width",  f"₹{r['band_width']:,}",     "salary range"),
        ])

    with chart_col:
        section_header("Salary Breakdown")
        st.plotly_chart(
            waterfall_breakdown(int(current_ctc), r["pred"]),
            use_container_width=True,
        )

    # ── Input summary table ───────────────────────────────────────────────────
    section_header("Input Summary")
    summary = pd.DataFrame({
        "Attribute": [
            "Total Experience", "Field Experience", "Current CTC",
            "Education", "Department", "Role", "Industry",
            "Appraisal Rating", "Inhand Offer", "Certifications",
            "Publications", "Location Match",
        ],
        "Value": [
            f"{total_exp} yrs", f"{exp_field} yrs", f"₹{int(current_ctc):,}",
            education, department, role, industry,
            appraisal_clean, inhand, str(certifications),
            str(publications), "Yes" if curr_loc == pref_loc else "No",
        ],
    })
    st.dataframe(
        summary, use_container_width=True, hide_index=True,
        column_config={
            "Attribute": st.column_config.TextColumn(width="medium"),
            "Value":     st.column_config.TextColumn(width="medium"),
        },
    )
