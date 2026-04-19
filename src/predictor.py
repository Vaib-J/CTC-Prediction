# =============================================================================
# src/predictor.py
# Single-candidate CTC prediction using the loaded model bundle
# =============================================================================

import numpy as np
import pandas as pd
from config import CURRENT_YEAR


def predict_ctc(candidate: dict, bundle: dict) -> dict:
    """
    Predict the expected CTC for a single candidate.

    Parameters
    ----------
    candidate : dict
        Raw candidate profile matching the original CSV column names.
        IDX / Applicant_ID are optional and will be ignored.
    bundle : dict
        Loaded model bundle from src/loader.load_bundle().

    Returns
    -------
    dict
        pred         — point estimate in ₹
        lo           — lower band (−10 %)
        hi           — upper band (+10 %)
        pred_lakh    — pred in Lakhs (÷ 1e5)
        lo_lakh      — lo in Lakhs
        hi_lakh      — hi in Lakhs
        hike_pct     — % change vs current_ctc
        monthly      — pred ÷ 12
        band_width   — hi − lo
    """
    preprocess = bundle["preprocess_fn"]

    df_in = pd.DataFrame([candidate])
    df_in = preprocess(df_in)
    df_in = df_in.reindex(
        columns=bundle["num_cols"] + bundle["cat_cols"],
        fill_value=0,
    )

    log_pred = bundle["model"].predict(df_in)[0]
    pred     = int(np.expm1(log_pred))
    lo       = int(pred * 0.90)
    hi       = int(pred * 1.10)

    current_ctc = int(candidate.get("Current_CTC", 0))
    hike_pct    = ((pred - current_ctc) / max(current_ctc, 1)) * 100

    return {
        "pred":       pred,
        "lo":         lo,
        "hi":         hi,
        "pred_lakh":  pred / 1e5,
        "lo_lakh":    lo  / 1e5,
        "hi_lakh":    hi  / 1e5,
        "hike_pct":   hike_pct,
        "monthly":    pred // 12,
        "band_width": hi - lo,
    }


def build_candidate_quick(
    total_exp: int,
    exp_field: int,
    current_ctc: int,
    education: str,
    appraisal: str,
    department: str,
    inhand_offer: str,
    has_phd: bool,
    no_companies: int,
    certifications: int,
) -> dict:
    """Build a minimal candidate dict for the Quick Predict page."""
    appraisal_clean = "NA" if "Fresher" in appraisal else appraisal
    passing_year    = CURRENT_YEAR - max(total_exp, 1)

    return {
        "Total_Experience":                  total_exp,
        "Total_Experience_in_field_applied": exp_field,
        "Department":                        department,
        "Role":                              "Unknown",
        "Industry":                          "Unknown",
        "Organization":                      "Unknown",
        "Designation":                       "Unknown",
        "Education":                         education,
        "Graduation_Specialization":         "Unknown",
        "Passing_Year_Of_Graduation":        passing_year,
        "PG_Specialization":  "Unknown" if education in ("PG", "Doctorate") else None,
        "Passing_Year_Of_PG": passing_year - 2 if education in ("PG", "Doctorate") else None,
        "PHD_Specialization":  "Unknown" if has_phd else None,
        "Passing_Year_Of_PHD": passing_year - 4 if has_phd else None,
        "Curent_Location":                   "Bangalore",
        "Preferred_location":                "Bangalore",
        "Current_CTC":                       current_ctc,
        "Inhand_Offer":                      "Y" if inhand_offer == "Yes" else "N",
        "Last_Appraisal_Rating":             appraisal_clean,
        "No_Of_Companies_worked":            no_companies,
        "Number_of_Publications":            0,
        "Certifications":                    certifications,
        "International_degree_any":          0,
    }
