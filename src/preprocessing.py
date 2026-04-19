# =============================================================================
# src/preprocessing.py
# Feature engineering applied identically during training and inference
# =============================================================================

import numpy as np
import pandas as pd
from config import CURRENT_YEAR


def preprocess(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw candidate data into model-ready features.
    Safe to call on both full training data and single-row inference DataFrames.
    """
    df = df_raw.copy()

    # ── Drop identifiers & high-cardinality university columns ────────────────
    drop_ids = ["IDX", "Applicant_ID",
                "University_Grad", "University_PG", "University_PHD"]
    df.drop(columns=drop_ids, inplace=True, errors="ignore")

    # ── Binary flags ──────────────────────────────────────────────────────────
    df["is_fresher"]        = (df["Total_Experience"] == 0).astype(int)
    df["has_PG"]            = df["PG_Specialization"].notna().astype(int)
    df["has_PHD"]           = df["PHD_Specialization"].notna().astype(int)
    df["international_deg"] = df["International_degree_any"].fillna(0).astype(int)
    df["inhand_offer"]      = (
        df["Inhand_Offer"].astype(str).str.upper() == "Y"
    ).astype(int)
    df["location_match"]    = (
        df["Curent_Location"].str.strip().str.lower() ==
        df["Preferred_location"].str.strip().str.lower()
    ).astype(int)

    # ── Ordinal encodings ─────────────────────────────────────────────────────
    edu_map    = {"Under Grad": 1, "Grad": 2, "PG": 3, "Doctorate": 4}
    rating_map = {"D": 1, "C": 2, "B": 3, "A": 4, "Key_Performer": 5, "NA": 0}

    df["education_level"] = df["Education"].map(edu_map).fillna(2).astype(int)
    df["appraisal_score"] = (
        df["Last_Appraisal_Rating"].astype(str).map(rating_map).fillna(0).astype(int)
    )

    # ── Years since education ─────────────────────────────────────────────────
    df["years_since_grad"] = (
        CURRENT_YEAR - df["Passing_Year_Of_Graduation"]
    ).clip(0, 50)
    df["years_since_PG"]  = np.where(
        df["Passing_Year_Of_PG"].notna(),
        (CURRENT_YEAR - df["Passing_Year_Of_PG"]).clip(0, 50),
        0,
    )
    df["years_since_PHD"] = np.where(
        df["Passing_Year_Of_PHD"].notna(),
        (CURRENT_YEAR - df["Passing_Year_Of_PHD"]).clip(0, 50),
        0,
    )

    # ── Fill categorical NA strings ───────────────────────────────────────────
    cat_fill = [
        "Department", "Role", "Industry", "Organization", "Designation",
        "Graduation_Specialization", "PG_Specialization", "PHD_Specialization",
        "Curent_Location", "Preferred_location",
    ]
    for col in cat_fill:
        if col in df.columns:
            df[col] = (
                df[col].fillna("Unknown").astype(str).str.strip().replace("NA", "Unknown")
            )

    # ── Drop raw columns now superseded by engineered features ────────────────
    raw_drop = [
        "Education", "Inhand_Offer", "Last_Appraisal_Rating",
        "Passing_Year_Of_Graduation", "Passing_Year_Of_PG", "Passing_Year_Of_PHD",
        "PG_Specialization", "PHD_Specialization", "International_degree_any",
    ]
    df.drop(columns=raw_drop, inplace=True, errors="ignore")

    return df
