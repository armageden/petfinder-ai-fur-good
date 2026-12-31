"""Model 1: Leak-free calibrated adoption-risk model and AIPW uplift estimator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from furfund_ml import SCHEMA_VERSION
from furfund_ml.splits import make_rescuer_group_splits

ADOPTION_FEATURES: list[str] = [
    "type_cat",
    "age_months",
    "log1p_age",
    "breed_mixed",
    "gender",
    "maturity_size",
    "fur_length",
    "vaccinated_yes",
    "vaccinated_unknown",
    "dewormed_yes",
    "sterilized_yes",
    "health_injured",
    "quantity",
    "log1p_fee",
    "fee_zero",
    "photo_amt",
    "has_photo",
    "video_amt",
    "desc_char_len",
    "desc_word_count",
    "desc_has_urgent_kw",
    "desc_has_medical_kw",
    "desc_has_friendly_kw",
]


def extract_adoption_features(df: pd.DataFrame) -> np.ndarray:
    """Extract deterministic numeric features matching browser TypeScript logic."""
    n = len(df)
    desc = df.get("Description", pd.Series([""] * n, index=df.index)).fillna("").astype(str)
    desc_lower = desc.str.lower()

    age = pd.to_numeric(df.get("Age", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
    breed1 = pd.to_numeric(df.get("Breed1", 0), errors="coerce").fillna(0.0)
    breed2 = pd.to_numeric(df.get("Breed2", 0), errors="coerce").fillna(0.0)
    fee = pd.to_numeric(df.get("Fee", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
    photo_amt = pd.to_numeric(df.get("PhotoAmt", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
    video_amt = pd.to_numeric(df.get("VideoAmt", 0), errors="coerce").fillna(0.0).clip(lower=0.0)

    vaccinated = pd.to_numeric(df.get("Vaccinated", 3), errors="coerce").fillna(3)
    dewormed = pd.to_numeric(df.get("Dewormed", 3), errors="coerce").fillna(3)
    sterilized = pd.to_numeric(df.get("Sterilized", 3), errors="coerce").fillna(3)
    health = pd.to_numeric(df.get("Health", 1), errors="coerce").fillna(1)

    feats = np.column_stack(
        [
            (pd.to_numeric(df.get("Type", 1), errors="coerce").fillna(1) == 2).astype(float),
            age.to_numpy(dtype=float),
            np.log1p(age.to_numpy(dtype=float)),
            ((breed2 > 0) | (breed1 == 307)).astype(float),
            pd.to_numeric(df.get("Gender", 3), errors="coerce").fillna(3).to_numpy(dtype=float),
            pd.to_numeric(df.get("MaturitySize", 2), errors="coerce").fillna(2).to_numpy(dtype=float),
            pd.to_numeric(df.get("FurLength", 1), errors="coerce").fillna(1).to_numpy(dtype=float),
            (vaccinated == 1).astype(float),
            (vaccinated == 3).astype(float),
            (dewormed == 1).astype(float),
            (sterilized == 1).astype(float),
            (health > 1).astype(float),
            pd.to_numeric(df.get("Quantity", 1), errors="coerce").fillna(1).clip(lower=1).to_numpy(dtype=float),
            np.log1p(fee.to_numpy(dtype=float)),
            (fee == 0).astype(float),
            photo_amt.to_numpy(dtype=float),
            (photo_amt > 0).astype(float),
            video_amt.to_numpy(dtype=float),
            desc.str.len().to_numpy(dtype=float),
            desc.str.split().str.len().to_numpy(dtype=float),
            desc_lower.str.contains(r"\b(?:urgent|emergency|critical|help|save)\b", regex=True).astype(float),
            desc_lower.str.contains(r"\b(?:vet|medical|injur|sick|clinic|surgery|vaccine)\b", regex=True).astype(float),
            desc_lower.str.contains(r"\b(?:friendly|sweet|playful|gentle|loving|calm)\b", regex=True).astype(float),
        ]
    )
    return np.nan_to_num(feats, nan=0.0).astype(np.float64)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def _eval_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_prob = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "ece_10bin": compute_ece(y_true, y_prob, n_bins=10),
    }


def _eval_tree(node: dict[str, Any], row: np.ndarray) -> float:
    while "leaf_value" not in node:
        feat_idx = int(node["split_feature"])
        val = float(row[feat_idx])
        if math.isnan(val):
            go_left = bool(node.get("default_left", True))
        else:
            thresh = float(node["threshold"])
            decision = node.get("decision_type", "<=")
            if decision == "<=":
                go_left = val <= thresh
            elif decision == "==":
                go_left = val == thresh
            else:
                go_left = val <= thresh
        node = node["left_child"] if go_left else node["right_child"]
    return float(node["leaf_value"])


def evaluate_lgbm_trees(trees: list[dict[str, Any]], feature_rows: np.ndarray) -> np.ndarray:
    """Evaluate LightGBM binary raw margins and apply logistic sigmoid."""
    arr = np.atleast_2d(np.asarray(feature_rows, dtype=np.float64))
    probs = np.empty(arr.shape[0], dtype=np.float64)
    for i in range(arr.shape[0]):
        margin = 0.0
        row = arr[i]
        for tree in trees:
            margin += _eval_tree(tree["tree_structure"], row)
        probs[i] = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, margin))))
    return probs


def predict_adoption_from_json(
    model_dict: dict[str, Any],
    feature_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror browser TypeScript inference: return (raw_probs, calibrated_probs)."""
    raw_probs = evaluate_lgbm_trees(model_dict["trees"], feature_rows)
    cal = model_dict["calibrator"]
    x_thr = np.asarray(cal["x_thresholds"], dtype=np.float64)
    y_thr = np.asarray(cal["y_thresholds"], dtype=np.float64)
    calibrated = np.interp(raw_probs, x_thr, y_thr)
    return raw_probs, calibrated


def _compute_aipw_uplift(
    X: np.ndarray,
    y_long: np.ndarray,
    folds: np.ndarray,
    rescuers: np.ndarray,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Estimate Doubly Robust (AIPW) long-stay risk reduction for actionable interventions."""
    photo_idx = ADOPTION_FEATURES.index("photo_amt")
    desc_idx = ADOPTION_FEATURES.index("desc_char_len")
    interventions = [
        ("sterilized_yes", "Sterilization", 60.0, ADOPTION_FEATURES.index("sterilized_yes")),
        ("vaccinated_yes", "Vaccination", 30.0, ADOPTION_FEATURES.index("vaccinated_yes")),
        ("dewormed_yes", "Deworming", 15.0, ADOPTION_FEATURES.index("dewormed_yes")),
        ("has_multiple_photos", "Multi-Photo Upgrade (3+ photos)", 0.0, None),
        ("rich_description", "Rich Profile Story (150+ chars)", 0.0, None),
    ]

    unique_folds = np.unique(folds)
    unique_rescuers = np.unique(rescuers)
    rescuer_to_indices = {r: np.nonzero(rescuers == r)[0] for r in unique_rescuers}
    rng = np.random.default_rng(seed)

    results: list[dict[str, Any]] = []
    for key, label, cost_rm, col_idx in interventions:
        if key == "has_multiple_photos":
            treat = (X[:, photo_idx] >= 3).astype(int)
            drop_cols = {photo_idx, ADOPTION_FEATURES.index("has_photo")}
        elif key == "rich_description":
            treat = (X[:, desc_idx] >= 150).astype(int)
            drop_cols = {desc_idx, ADOPTION_FEATURES.index("desc_word_count")}
        else:
            treat = (X[:, col_idx] > 0.5).astype(int)
            drop_cols = {col_idx}

        keep_cols = [i for i in range(X.shape[1]) if i not in drop_cols]
        X_cov = X[:, keep_cols]

        n = len(y_long)
        n_treat = int(treat.sum())
        if n_treat < 5 or n_treat > n - 5:
            results.append(
                {
                    "intervention": key,
                    "label": label,
                    "treated_rate": float(treat.mean()),
                    "estimated_cost_rm": cost_rm,
                    "risk_reduction": None,
                    "ci95_low": None,
                    "ci95_high": None,
                    "risk_reduction_per_10_rm": None,
                    "confounding_note": (
                        "Insufficient treated/control overlap (<5 samples) to estimate AIPW uplift."
                    ),
                }
            )
            continue

        e_hat = np.full(n, float(np.clip(treat.mean(), 0.05, 0.95)), dtype=np.float64)
        mu0_hat = np.full(n, float(y_long.mean()), dtype=np.float64)
        mu1_hat = np.full(n, float(y_long.mean()), dtype=np.float64)

        for val_fold in unique_folds:
            tr_mask = folds != val_fold
            va_mask = folds == val_fold
            if len(np.unique(treat[tr_mask])) < 2:
                continue
            prop_model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=500, random_state=seed),
            )
            prop_model.fit(X_cov[tr_mask], treat[tr_mask])
            e_hat[va_mask] = np.clip(prop_model.predict_proba(X_cov[va_mask])[:, 1], 0.05, 0.95)

            tr_0 = tr_mask & (treat == 0)
            tr_1 = tr_mask & (treat == 1)
            if len(np.unique(y_long[tr_0])) >= 2:
                m0 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
                m0.fit(X_cov[tr_0], y_long[tr_0])
                mu0_hat[va_mask] = m0.predict_proba(X_cov[va_mask])[:, 1]
            if len(np.unique(y_long[tr_1])) >= 2:
                m1 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
                m1.fit(X_cov[tr_1], y_long[tr_1])
                mu1_hat[va_mask] = m1.predict_proba(X_cov[va_mask])[:, 1]

        psi = (
            (mu1_hat - mu0_hat)
            + treat * (y_long - mu1_hat) / e_hat
            - (1 - treat) * (y_long - mu0_hat) / (1.0 - e_hat)
        )
        # Positive risk_reduction means intervention lowers long-stay (>100d) risk.
        risk_reduction_scores = -psi
        est = float(np.mean(risk_reduction_scores))

        boot_ests: list[float] = []
        for _ in range(200):
            sampled_r = rng.choice(unique_rescuers, size=len(unique_rescuers), replace=True)
            idx = np.concatenate([rescuer_to_indices[r] for r in sampled_r])
            boot_ests.append(float(np.mean(risk_reduction_scores[idx])))
        ci_lo, ci_hi = np.percentile(boot_ests, [2.5, 97.5])

        results.append(
            {
                "intervention": key,
                "label": label,
                "treated_rate": float(treat.mean()),
                "estimated_cost_rm": cost_rm,
                "risk_reduction": est,
                "ci95_low": float(ci_lo),
                "ci95_high": float(ci_hi),
                "risk_reduction_per_10_rm": (
                    float(est / (cost_rm / 10.0)) if cost_rm > 0 else None
                ),
                "confounding_note": (
                    "Observational AIPW estimate grouped by RescuerID; shelter resource capacity "
                    "and baseline health can still confound non-randomized treatments."
                ),
            }
        )
    return results


def train_adoption_model(
    adoption_csv: Path,
    out_path: Path,
    artifact_origin: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Train leak-free adoption-risk models, calibrate probabilities, and export JSON."""
    df = pd.read_csv(adoption_csv)
    if "AdoptionSpeed" not in df.columns or "RescuerID" not in df.columns:
        raise ValueError("Adoption CSV must contain `AdoptionSpeed` and `RescuerID`.")

    X = extract_adoption_features(df)
    y_long = (pd.to_numeric(df["AdoptionSpeed"], errors="coerce").fillna(0) == 4).astype(int).to_numpy()
    rescuers = df["RescuerID"].astype(str).to_numpy()
    folds = make_rescuer_group_splits(df, target_col="AdoptionSpeed", group_col="RescuerID", n_splits=5, seed=seed)

    oof_dummy = np.zeros(len(df), dtype=np.float64)
    oof_logreg = np.zeros(len(df), dtype=np.float64)
    oof_lgbm_raw = np.zeros(len(df), dtype=np.float64)

    lgb_params = {
        "n_estimators": 140,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": max(5, min(20, len(df) // 25)),
        "subsample_for_bin": 50000,
        "colsample_bytree": 0.85,
        "subsample": 0.85,
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 1,
    }

    for val_fold in np.unique(folds):
        tr = folds != val_fold
        va = folds == val_fold

        dummy = DummyClassifier(strategy="prior")
        dummy.fit(X[tr], y_long[tr])
        oof_dummy[va] = dummy.predict_proba(X[va])[:, 1]

        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        lr.fit(X[tr], y_long[tr])
        oof_logreg[va] = lr.predict_proba(X[va])[:, 1]

        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(X[tr], y_long[tr])
        oof_lgbm_raw[va] = clf.predict_proba(X[va])[:, 1]

    # Out-of-fold isotonic calibration so calibration is strictly leak-free.
    oof_lgbm_cal = np.zeros(len(df), dtype=np.float64)
    for val_fold in np.unique(folds):
        tr = folds != val_fold
        va = folds == val_fold
        iso_cv = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        iso_cv.fit(oof_lgbm_raw[tr], y_long[tr])
        oof_lgbm_cal[va] = iso_cv.predict(oof_lgbm_raw[va])

    # Leakage audit: naive StratifiedKFold without RescuerID grouping.
    naive_skf = StratifiedKFold(n_splits=len(np.unique(folds)), shuffle=True, random_state=seed)
    oof_naive = np.zeros(len(df), dtype=np.float64)
    for tr_idx, va_idx in naive_skf.split(X, y_long):
        clf_naive = lgb.LGBMClassifier(**lgb_params)
        clf_naive.fit(X[tr_idx], y_long[tr_idx])
        oof_naive[va_idx] = clf_naive.predict_proba(X[va_idx])[:, 1]

    grouped_metrics = _eval_binary_metrics(y_long, oof_lgbm_cal)
    naive_auc = float(roc_auc_score(y_long, oof_naive))

    # Fit final production model + calibrator on all rows.
    final_clf = lgb.LGBMClassifier(**lgb_params)
    final_clf.fit(X, y_long)
    final_iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
    final_iso.fit(oof_lgbm_raw, y_long)

    uplift = _compute_aipw_uplift(X, y_long, folds, rescuers, seed=seed)

    model_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_origin": artifact_origin,
        "model_name": "adoption_long_stay_risk_v1",
        "target_definition": "AdoptionSpeed == 4 (unadopted > 100 days)",
        "n_rows": int(len(df)),
        "n_unique_rescuers": int(len(np.unique(rescuers))),
        "positive_rate": float(y_long.mean()),
        "feature_names": ADOPTION_FEATURES,
        "trees": final_clf.booster_.dump_model()["tree_info"],
        "calibrator": {
            "x_thresholds": [float(v) for v in final_iso.X_thresholds_],
            "y_thresholds": [float(v) for v in final_iso.y_thresholds_],
        },
        "cv_metrics": {
            "cv_scheme": f"StratifiedGroupKFold(n_splits={len(np.unique(folds))}, group=RescuerID)",
            "dummy": _eval_binary_metrics(y_long, oof_dummy),
            "logistic_regression": _eval_binary_metrics(y_long, oof_logreg),
            "lightgbm_raw": _eval_binary_metrics(y_long, oof_lgbm_raw),
            "lightgbm_isotonic_calibrated": grouped_metrics,
            "naive_leaky_stratified_auc": naive_auc,
            "rescuer_leakage_inflation": float(naive_auc - grouped_metrics["roc_auc"]),
        },
        "aipw_uplift": uplift,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(model_payload, indent=2), encoding="utf-8")
    return model_payload
