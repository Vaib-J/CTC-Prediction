# =============================================================================
# train_model.py
# Trains all models and saves the complete bundle (outputs/ctc_model.pkl).
# Run once before starting the dashboard:  python train_model.py
# =============================================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import warnings, pickle
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               HistGradientBoostingRegressor)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance

from config import DATA_PATH, MODEL_PATH, SEED, CURRENT_YEAR, SALARY_BINS, SALARY_LABELS
from src.preprocessing import preprocess

print("=" * 60)
print("  CTC Predictor — Model Training")
print("=" * 60)

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"\n[1]  Loaded  {df.shape[0]:,} rows × {df.shape[1]} cols")

# ── 2. Preprocess ─────────────────────────────────────────────────────────────
df_proc = preprocess(df)
print(f"[2]  After engineering:  {df_proc.shape}")

# ── 3. Split ──────────────────────────────────────────────────────────────────
TARGET = "Expected_CTC"
X = df_proc.drop(columns=[TARGET])
y = np.log1p(df_proc[TARGET])

X_tr_full, X_test,  y_tr_full, y_test  = train_test_split(X, y, test_size=0.15, random_state=SEED)
X_train,   X_val,   y_train,   y_val   = train_test_split(X_tr_full, y_tr_full,
                                                            test_size=0.1765, random_state=SEED)
print(f"[3]  Train={len(X_train):,}  Val={len(X_val):,}  Test={len(X_test):,}")

# ── 4. Build pipelines ────────────────────────────────────────────────────────
num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()

num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("scl", StandardScaler())])
cat_ohe  = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                     ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
cat_ord  = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                     ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))])

pre_ohe = ColumnTransformer([("num", num_pipe, num_cols),
                               ("cat", cat_ohe,  cat_cols)], remainder="drop")
pre_ord = ColumnTransformer([("num", num_pipe, num_cols),
                               ("cat", cat_ord,  cat_cols)], remainder="drop")


def _metrics(yt_log, yp_log) -> dict:
    yt, yp = np.expm1(yt_log), np.expm1(yp_log)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE":  float(mean_absolute_error(yt, yp)),
        "R2":   float(r2_score(yt, yp)),
        "MAPE": float(np.mean(np.abs((yt - yp) / (yt + 1))) * 100),
    }


# ── 5. Train & compare all models ────────────────────────────────────────────
print("\n[4]  Training models …")
model_results = []

# Baseline
model_results.append({"Model": "Median Baseline",
                       **_metrics(y_val, np.full(len(y_val), y_train.median()))})

for name, mdl in [("Linear Regression", LinearRegression()),
                  ("Ridge Regression",  Ridge(alpha=10))]:
    p = Pipeline([("pre", pre_ohe), ("model", mdl)])
    p.fit(X_train, y_train)
    model_results.append({"Model": name, **_metrics(y_val, p.predict(X_val))})
    print(f"     ✓ {name}")

rf = Pipeline([("pre", pre_ohe),
               ("model", RandomForestRegressor(n_estimators=200, max_depth=12,
                                                min_samples_leaf=5, n_jobs=-1,
                                                random_state=SEED))])
rf.fit(X_train, y_train)
model_results.append({"Model": "Random Forest", **_metrics(y_val, rf.predict(X_val))})
print("     ✓ Random Forest")

gb = Pipeline([("pre", pre_ohe),
               ("model", GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                    max_depth=5, subsample=0.8,
                                                    random_state=SEED))])
gb.fit(X_train, y_train)
model_results.append({"Model": "Gradient Boosting", **_metrics(y_val, gb.predict(X_val))})
print("     ✓ Gradient Boosting")

best_params = {"max_iter": 500, "learning_rate": 0.03, "max_depth": 7,
               "min_samples_leaf": 20, "l2_regularization": 0.1}
hgb = Pipeline([("pre", pre_ord),
                ("model", HistGradientBoostingRegressor(random_state=SEED, **best_params))])
hgb.fit(X_train, y_train)
model_results.append({"Model": "HistGradientBoosting ★", **_metrics(y_val, hgb.predict(X_val))})
print("     ✓ HistGradientBoosting (best)")

# ── 6. Final model — refit on full train, evaluate on test ───────────────────
print("\n[5]  Fitting final model on full training data …")
final_model = Pipeline([("pre", pre_ord),
                         ("model", HistGradientBoostingRegressor(random_state=SEED, **best_params))])
final_model.fit(X_tr_full, y_tr_full)

test_pred = final_model.predict(X_test)
test_m    = _metrics(y_test, test_pred)
print(f"     RMSE={test_m['RMSE']:>10,.0f}  MAE={test_m['MAE']:>10,.0f}"
      f"  R2={test_m['R2']:.4f}  MAPE={test_m['MAPE']:.2f}%")

# ── 7. Cross-validation ───────────────────────────────────────────────────────
print("\n[6]  5-Fold cross-validation …")
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_r2   = cross_val_score(final_model, X_tr_full, y_tr_full,
                           cv=kf, scoring="r2", n_jobs=-1)
cv_rmse = cross_val_score(final_model, X_tr_full, y_tr_full,
                           cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1)
print(f"     CV R2: {np.round(cv_r2,4)}  mean={cv_r2.mean():.4f}")

# ── 8. Permutation importance ─────────────────────────────────────────────────
print("\n[7]  Permutation importance …")
perm = permutation_importance(final_model, X_test, y_test,
                               n_repeats=10, random_state=SEED,
                               n_jobs=-1, scoring="r2")
feat_imp = pd.Series(perm.importances_mean,
                     index=num_cols + cat_cols).sort_values(ascending=False)

# ── 9. Pre-compute EDA data ───────────────────────────────────────────────────
print("\n[8]  Pre-computing EDA data …")

sal_hist, sal_bins = np.histogram(df["Expected_CTC"], bins=60)
log_hist, log_bins = np.histogram(np.log1p(df["Expected_CTC"]), bins=60)

exp_ctc = (df.groupby("Total_Experience")["Expected_CTC"]
             .agg(["median", "mean", "std"])
             .reset_index()
             .rename(columns={"Total_Experience": "Experience",
                               "median": "Median_CTC",
                               "mean": "Mean_CTC",
                               "std": "Std_CTC"}))

edu_order    = ["Under Grad", "Grad", "PG", "Doctorate"]
rating_order = ["D", "C", "B", "A", "Key_Performer"]

edu_ctc = (df.groupby("Education")["Expected_CTC"]
             .agg(["median","mean","count"])
             .reindex(edu_order)
             .reset_index())

rating_ctc = (df[df["Last_Appraisal_Rating"].isin(rating_order)]
              .groupby("Last_Appraisal_Rating")["Expected_CTC"]
              .agg(["median","count"])
              .reindex(rating_order)
              .reset_index())

dept_ctc = (df[df["Department"].notna() & (df["Department"] != "NA")]
            .groupby("Department")["Expected_CTC"]
            .agg(["median","count"])
            .sort_values("median", ascending=False)
            .head(12)
            .reset_index())

num_c = ["Total_Experience","Total_Experience_in_field_applied",
         "Current_CTC","No_Of_Companies_worked",
         "Number_of_Publications","Certifications","Expected_CTC"]
corr_matrix = df[num_c].corr().round(3)

y_true_t = np.expm1(y_test.values)
y_pred_t = np.expm1(test_pred)
audit = pd.DataFrame({"Actual": y_true_t, "Predicted": y_pred_t,
                       "Error_Pct": (y_pred_t - y_true_t) / (y_true_t + 1) * 100})
audit["Band"] = pd.cut(audit["Actual"], bins=SALARY_BINS, labels=SALARY_LABELS)
band_acc = (audit.groupby("Band", observed=True)
            .agg(Count=("Actual","count"),
                 Mean_Error_Pct=("Error_Pct","mean"),
                 MAE=("Actual",
                      lambda x: (audit.loc[x.index,"Actual"] -
                                 audit.loc[x.index,"Predicted"]).abs().mean()))
            .reset_index())

rng = np.random.default_rng(SEED)
idx = rng.choice(len(y_true_t), size=1500, replace=False)
scatter_data = {"Actual": y_true_t[idx].tolist(),
                "Predicted": y_pred_t[idx].tolist()}

unique_vals = {
    k: sorted(df[c].dropna().unique().tolist())
    for k, c in [
        ("Department",               "Department"),
        ("Role",                     "Role"),
        ("Industry",                 "Industry"),
        ("Organization",             "Organization"),
        ("Designation",              "Designation"),
        ("Graduation_Specialization","Graduation_Specialization"),
        ("Curent_Location",          "Curent_Location"),
        ("Preferred_location",       "Preferred_location"),
    ]
}

# ── 10. Pack and save ─────────────────────────────────────────────────────────
bundle = {
    # Model artifacts
    "model":          final_model,
    "preprocess_fn":  preprocess,
    "num_cols":       num_cols,
    "cat_cols":       cat_cols,
    "best_params":    best_params,

    # Performance
    "model_comparison": pd.DataFrame(model_results),
    "test_metrics":     test_m,
    "cv_r2":            cv_r2,
    "cv_rmse":          -cv_rmse,
    "cv_r2_mean":       float(cv_r2.mean()),
    "cv_r2_std":        float(cv_r2.std()),

    # Interpretability
    "feat_importances": feat_imp,

    # EDA data
    "salary_hist":   {"counts": sal_hist.tolist(), "bins": sal_bins.tolist()},
    "log_hist":      {"counts": log_hist.tolist(), "bins": log_bins.tolist()},
    "exp_ctc":       exp_ctc,
    "edu_ctc":       edu_ctc,
    "rating_ctc":    rating_ctc,
    "dept_ctc":      dept_ctc,
    "corr_matrix":   corr_matrix,
    "band_accuracy": band_acc,
    "scatter_data":  scatter_data,
    "unique_vals":   unique_vals,
    "n_rows":        len(df),
    "target_stats":  df["Expected_CTC"].describe().to_dict(),
}

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
with open(MODEL_PATH, "wb") as f:
    pickle.dump(bundle, f)

size_mb = os.path.getsize(MODEL_PATH) / 1e6
print(f"\n{'='*60}")
print(f"  SAVED  →  {MODEL_PATH}  ({size_mb:.1f} MB)")
print(f"{'='*60}")
print(f"""
  Final Results:
    Test R²   : {test_m['R2']:.4f}
    Test RMSE : ₹{test_m['RMSE']:>12,.0f}
    Test MAE  : ₹{test_m['MAE']:>12,.0f}
    Test MAPE : {test_m['MAPE']:.2f}%
    CV R²     : {cv_r2.mean():.4f} ± {cv_r2.std():.4f}

  Run the dashboard:
    streamlit run app.py
""")
