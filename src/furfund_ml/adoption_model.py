"""Model 1 v2: Multimodal calibrated adoption-risk, TF-IDF fusion, QWK, and AIPW uplift."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from furfund_ml import SCHEMA_VERSION
from furfund_ml.splits import make_rescuer_group_splits
from furfund_ml.vision_model import (
    VISUAL_DEFAULT_BLUR,
    VISUAL_DEFAULT_EYES,
    VISUAL_DEFAULT_FACE,
    VISUAL_DEFAULT_PAWPULARITY,
)

TABULAR_BASE_FEATURES: list[str] = [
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
    "is_black_coat",
    "is_dark_coat",
    "is_domestic_mixed",
    "age_young",
    "age_senior",
    "photos_per_pet",
    "desc_upper_ratio",
    "desc_exclam_count",
    "desc_has_spay_kw",
    "desc_has_contact_kw",
]

VISION_FEATURE_NAMES: list[str] = [
    "vision_pawpularity",
    "vision_blur_prob",
    "vision_eyes_prob",
    "vision_face_prob",
]

ADOPTION_FEATURES: list[str] = [
    *TABULAR_BASE_FEATURES,
    "text_tfidf_risk",
    *VISION_FEATURE_NAMES,
]

_TOKEN_RE = re.compile(r"\b[a-z]{2,}\b")


def score_tfidf_text(text: str, tfidf_model: dict[str, Any] | None) -> float:
    """Pure-Python sublinear L2-normalized TF-IDF linear score mirroring browser TS."""
    if not tfidf_model:
        return 0.0
    vocab: dict[str, int] = tfidf_model["vocab"]
    idf: list[float] = tfidf_model["idf"]
    weights: list[float] = tfidf_model["weights"]
    bias = float(tfidf_model["bias"])

    tokens = _TOKEN_RE.findall((text or "").lower())
    if not tokens:
        return bias

    counts: dict[int, int] = {}
    for tok in tokens:
        idx = vocab.get(tok)
        if idx is not None:
            counts[idx] = counts.get(idx, 0) + 1
    for i in range(len(tokens) - 1):
        bg = f"{tokens[i]} {tokens[i + 1]}"
        idx = vocab.get(bg)
        if idx is not None:
            counts[idx] = counts.get(idx, 0) + 1

    if not counts:
        return bias

    weighted_vals: list[tuple[int, float]] = []
    sq_sum = 0.0
    for idx, tf in counts.items():
        val = (1.0 + math.log(tf)) * float(idf[idx])
        weighted_vals.append((idx, val))
        sq_sum += val * val
    norm = math.sqrt(sq_sum)
    if norm <= 0.0:
        return bias

    dot = bias
    for idx, val in weighted_vals:
        dot += (val / norm) * float(weights[idx])
    return float(dot)


def _fit_tfidf_linear(texts: list[str], y: np.ndarray, max_features: int = 400) -> dict[str, Any]:
    """Fit compact sublinear TF-IDF + LogisticRegression and return JSON-exportable dict."""
    vec = TfidfVectorizer(
        token_pattern=r"(?u)\b[a-z]{2,}\b",
        lowercase=True,
        ngram_range=(1, 2),
        max_features=max_features,
        sublinear_tf=True,
        norm="l2",
    )
    X_txt = vec.fit_transform(texts)
    clf = LogisticRegression(C=1.5, max_iter=500, random_state=42)
    clf.fit(X_txt, y)
    return {
        "vocab": {str(k): int(v) for k, v in vec.vocabulary_.items()},
        "idf": [float(v) for v in vec.idf_],
        "weights": [float(v) for v in clf.coef_[0]],
        "bias": float(clf.intercept_[0]),
        "sublinear_tf": True,
        "token_pattern": r"\b[a-z]{2,}\b",
        "ngram_range": [1, 2],
    }


def _extract_tabular_base(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    desc = df.get("Description", pd.Series([""] * n, index=df.index)).fillna("").astype(str)
    desc_lower = desc.str.lower()

    age = pd.to_numeric(df.get("Age", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
    breed1 = pd.to_numeric(df.get("Breed1", 0), errors="coerce").fillna(0.0)
    breed2 = pd.to_numeric(df.get("Breed2", 0), errors="coerce").fillna(0.0)
    color1 = pd.to_numeric(df.get("Color1", 0), errors="coerce").fillna(0.0)
    qty = pd.to_numeric(df.get("Quantity", 1), errors="coerce").fillna(1.0).clip(lower=1.0)
    fee = pd.to_numeric(df.get("Fee", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
    photo_amt = pd.to_numeric(df.get("PhotoAmt", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
    video_amt = pd.to_numeric(df.get("VideoAmt", 0), errors="coerce").fillna(0.0).clip(lower=0.0)

    vaccinated = pd.to_numeric(df.get("Vaccinated", 3), errors="coerce").fillna(3)
    dewormed = pd.to_numeric(df.get("Dewormed", 3), errors="coerce").fillna(3)
    sterilized = pd.to_numeric(df.get("Sterilized", 3), errors="coerce").fillna(3)
    health = pd.to_numeric(df.get("Health", 1), errors="coerce").fillna(1)

    upper_ratios = []
    exclam_counts = []
    for txt in desc:
        alpha = sum(1 for ch in txt if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
        upper = sum(1 for ch in txt if "A" <= ch <= "Z")
        upper_ratios.append(upper / alpha if alpha > 0 else 0.0)
        exclam_counts.append(float(txt.count("!")))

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
            qty.to_numpy(dtype=float),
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
            (color1 == 1).astype(float),
            color1.isin([1, 2]).astype(float),
            breed1.isin([307, 266]).astype(float),
            (age <= 4).astype(float),
            (age >= 48).astype(float),
            (photo_amt / qty).to_numpy(dtype=float),
            np.asarray(upper_ratios, dtype=float),
            np.asarray(exclam_counts, dtype=float),
            desc_lower.str.contains(r"\b(?:spay|neuter|steriliz|fixed)\b", regex=True).astype(float),
            desc_lower.str.contains(r"\b(?:whatsapp|call|sms|pm|dm|contact|01\d)\b", regex=True).astype(float),
        ]
    )
    return np.nan_to_num(feats, nan=0.0).astype(np.float64)


def _extract_vision_matrix(df: pd.DataFrame, visual_features: pd.DataFrame | None) -> np.ndarray:
    n = len(df)
    if visual_features is not None and len(visual_features) == n:
        return np.column_stack(
            [
                pd.to_numeric(visual_features["vision_pawpularity"], errors="coerce").fillna(VISUAL_DEFAULT_PAWPULARITY).to_numpy(dtype=float),
                pd.to_numeric(visual_features["vision_blur_prob"], errors="coerce").fillna(VISUAL_DEFAULT_BLUR).to_numpy(dtype=float),
                pd.to_numeric(visual_features["vision_eyes_prob"], errors="coerce").fillna(VISUAL_DEFAULT_EYES).to_numpy(dtype=float),
                pd.to_numeric(visual_features["vision_face_prob"], errors="coerce").fillna(VISUAL_DEFAULT_FACE).to_numpy(dtype=float),
            ]
        )
    def _col(name: str, default: float) -> np.ndarray:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype=float)
        return np.full(n, default, dtype=float)

    return np.column_stack(
        [
            _col("vision_pawpularity", VISUAL_DEFAULT_PAWPULARITY),
            _col("vision_blur_prob", VISUAL_DEFAULT_BLUR),
            _col("vision_eyes_prob", VISUAL_DEFAULT_EYES),
            _col("vision_face_prob", VISUAL_DEFAULT_FACE),
        ]
    )


def extract_adoption_features(
    df: pd.DataFrame,
    tfidf_model: dict[str, Any] | None = None,
    tfidf_scores: np.ndarray | None = None,
    visual_features: pd.DataFrame | None = None,
) -> np.ndarray:
    """Extract deterministic 38 multimodal numeric features matching browser TypeScript."""
    base = _extract_tabular_base(df)
    n = len(df)
    if tfidf_scores is not None:
        t_col = np.asarray(tfidf_scores, dtype=np.float64).reshape(n, 1)
    else:
        desc = df.get("Description", pd.Series([""] * n, index=df.index)).fillna("").astype(str).tolist()
        t_col = np.array([score_tfidf_text(txt, tfidf_model) for txt in desc], dtype=np.float64).reshape(n, 1)
    v_mat = _extract_vision_matrix(df, visual_features)
    return np.nan_to_num(np.hstack([base, t_col, v_mat]), nan=0.0).astype(np.float64)


def _load_sentiment_features(df: pd.DataFrame, sentiment_dir: Path | None) -> tuple[np.ndarray, int]:
    n = len(df)
    sent_mat = np.zeros((n, 2), dtype=np.float64)
    loaded = 0
    if sentiment_dir is None or not sentiment_dir.exists() or "PetID" not in df.columns:
        return sent_mat, 0
    for idx, pid in enumerate(df["PetID"].astype(str)):
        fpath = sentiment_dir / f"{pid}.json"
        if not fpath.exists():
            continue
        try:
            obj = json.loads(fpath.read_text(encoding="utf-8"))
            ds = obj.get("documentSentiment", {})
            sent_mat[idx, 0] = float(ds.get("score", 0.0))
            sent_mat[idx, 1] = float(ds.get("magnitude", 0.0))
            loaded += 1
        except Exception:
            continue
    return sent_mat, loaded


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if idx == n_bins - 1 else y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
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
            go_left = (val == thresh) if decision == "==" else (val <= thresh)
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


def _cv_lgbm_oof(X: np.ndarray, y: np.ndarray, folds: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for val_fold in np.unique(folds):
        tr = folds != val_fold
        va = folds == val_fold
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    return oof


def _compute_qwk_oof(X: np.ndarray, y_speed: np.ndarray, folds: np.ndarray, seed: int) -> float:
    preds = np.zeros(len(y_speed), dtype=np.float64)
    reg_params = {
        "n_estimators": 180,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": max(5, min(20, len(y_speed) // 25)),
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 1,
    }
    for val_fold in np.unique(folds):
        tr = folds != val_fold
        va = folds == val_fold
        reg = lgb.LGBMRegressor(**reg_params)
        reg.fit(X[tr], y_speed[tr].astype(np.float64))
        preds[va] = reg.predict(X[va])
    rounded = np.clip(np.rint(preds), 0, 4).astype(int)
    return float(cohen_kappa_score(y_speed.astype(int), rounded, weights="quadratic"))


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
            drop_cols = {photo_idx, ADOPTION_FEATURES.index("has_photo"), ADOPTION_FEATURES.index("photos_per_pet")}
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
                    "confounding_note": "Insufficient treated/control overlap (<5 samples) to estimate AIPW uplift.",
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
            prop_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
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

        e_hat = np.clip(e_hat, 0.05, 0.95)
        psi = (
            (mu1_hat - mu0_hat)
            + treat * (y_long - mu1_hat) / e_hat
            - (1 - treat) * (y_long - mu0_hat) / (1.0 - e_hat)
        )
        risk_reduction_scores = -psi
        est = float(np.mean(risk_reduction_scores))

        boot_ests = [
            float(np.mean(risk_reduction_scores[np.concatenate([rescuer_to_indices[r] for r in rng.choice(unique_rescuers, size=len(unique_rescuers), replace=True)])]))
            for _ in range(200)
        ]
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
                "risk_reduction_per_10_rm": float(est / (cost_rm / 10.0)) if cost_rm > 0 else None,
                "confounding_note": (
                    "Observational AIPW estimate grouped by RescuerID; shelter resource capacity "
                    "and selection into care can still confound non-randomized treatments."
                ),
            }
        )
    return results


def train_adoption_model(
    adoption_csv: Path,
    out_path: Path,
    artifact_origin: str,
    visual_features: pd.DataFrame | None = None,
    sentiment_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train leak-free multimodal adoption-risk models, modality ablation, QWK, and AIPW."""
    df = pd.read_csv(adoption_csv)
    if "AdoptionSpeed" not in df.columns or "RescuerID" not in df.columns:
        raise ValueError("Adoption CSV must contain `AdoptionSpeed` and `RescuerID`.")

    y_speed = pd.to_numeric(df["AdoptionSpeed"], errors="coerce").fillna(0).to_numpy(dtype=int)
    y_long = (y_speed == 4).astype(int)
    rescuers = df["RescuerID"].astype(str).to_numpy()
    folds = make_rescuer_group_splits(df, target_col="AdoptionSpeed", group_col="RescuerID", n_splits=5, seed=seed)
    texts = df.get("Description", pd.Series([""] * len(df))).fillna("").astype(str).tolist()

    # Out-of-fold compact TF-IDF log-odds risk feature (strictly leak-free).
    oof_tfidf = np.zeros(len(df), dtype=np.float64)
    for val_fold in np.unique(folds):
        tr_idx = np.nonzero(folds != val_fold)[0]
        va_idx = np.nonzero(folds == val_fold)[0]
        if len(np.unique(y_long[tr_idx])) < 2:
            continue
        fold_model = _fit_tfidf_linear([texts[i] for i in tr_idx], y_long[tr_idx], max_features=400)
        for i in va_idx:
            oof_tfidf[i] = score_tfidf_text(texts[i], fold_model)

    X_tab = _extract_tabular_base(df)
    X_tab_tfidf = np.hstack([X_tab, oof_tfidf.reshape(-1, 1)])
    sent_mat, n_sent = _load_sentiment_features(df, sentiment_dir)
    X_tab_tfidf_sent = np.hstack([X_tab_tfidf, sent_mat])
    X = extract_adoption_features(df, tfidf_scores=oof_tfidf, visual_features=visual_features)

    lgb_params = {
        "n_estimators": 220,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "min_child_samples": max(5, min(25, len(df) // 25)),
        "subsample_for_bin": 50000,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 1.0,
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 1,
    }

    oof_dummy = np.zeros(len(df), dtype=np.float64)
    oof_logreg = np.zeros(len(df), dtype=np.float64)
    for val_fold in np.unique(folds):
        tr = folds != val_fold
        va = folds == val_fold
        dummy = DummyClassifier(strategy="prior").fit(X[tr], y_long[tr])
        oof_dummy[va] = dummy.predict_proba(X[va])[:, 1]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)).fit(X[tr], y_long[tr])
        oof_logreg[va] = lr.predict_proba(X[va])[:, 1]

    oof_tab_only = _cv_lgbm_oof(X_tab, y_long, folds, lgb_params)
    oof_tab_tfidf = _cv_lgbm_oof(X_tab_tfidf, y_long, folds, lgb_params)
    oof_tab_tfidf_sent = _cv_lgbm_oof(X_tab_tfidf_sent, y_long, folds, lgb_params) if n_sent > 0 else oof_tab_tfidf
    oof_lgbm_raw = _cv_lgbm_oof(X, y_long, folds, lgb_params)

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
    qwk_5class = _compute_qwk_oof(X, y_speed, folds, seed=seed)

    # Fit final deployable TF-IDF + LightGBM + Isotonic calibrator on all rows.
    final_tfidf = _fit_tfidf_linear(texts, y_long, max_features=400)
    full_tfidf_scores = np.array([score_tfidf_text(txt, final_tfidf) for txt in texts], dtype=np.float64)
    X_final = extract_adoption_features(df, tfidf_scores=full_tfidf_scores, visual_features=visual_features)
    final_clf = lgb.LGBMClassifier(**lgb_params)
    final_clf.fit(X_final, y_long)
    final_iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
    final_iso.fit(oof_lgbm_raw, y_long)

    uplift = _compute_aipw_uplift(X, y_long, folds, rescuers, seed=seed)

    model_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_origin": artifact_origin,
        "model_name": "adoption_long_stay_risk_v2_multimodal",
        "target_definition": "AdoptionSpeed == 4 (unadopted > 100 days)",
        "n_rows": int(len(df)),
        "n_unique_rescuers": int(len(np.unique(rescuers))),
        "n_sentiment_loaded": int(n_sent),
        "positive_rate": float(y_long.mean()),
        "feature_names": ADOPTION_FEATURES,
        "tfidf_model": final_tfidf,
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
            "qwk_5class_adoption_speed": round(qwk_5class, 4),
            "modality_ablation": {
                "tabular_only": _eval_binary_metrics(y_long, oof_tab_only),
                "tabular_plus_tfidf": _eval_binary_metrics(y_long, oof_tab_tfidf),
                "tabular_plus_tfidf_plus_sentiment": _eval_binary_metrics(y_long, oof_tab_tfidf_sent),
                "deployed_multimodal_tabular_tfidf_vision": _eval_binary_metrics(y_long, oof_lgbm_raw),
            },
        },
        "aipw_uplift": uplift,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(model_payload, indent=2), encoding="utf-8")
    return model_payload
