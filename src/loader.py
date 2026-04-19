# =============================================================================
# src/loader.py
# Model bundle loading — cached so it runs only once per Streamlit session
# =============================================================================

import pickle
import streamlit as st
from config import MODEL_PATH


@st.cache_resource(show_spinner="Loading model …")
def load_bundle(path: str = MODEL_PATH) -> dict:
    """
    Load the trained model bundle from disk.
    Cached by Streamlit so subsequent calls are instant.

    Returns
    -------
    dict with keys:
        model, preprocess_fn, num_cols, cat_cols,
        best_params, model_comparison, test_metrics,
        cv_r2, cv_rmse, feat_importances, and all EDA data.
    """
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle
