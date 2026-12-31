"""Model 3: Anti-scam listing deduplication and bot/sybil traffic guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from furfund_ml import SCHEMA_VERSION
from furfund_ml.adoption_model import evaluate_lgbm_trees

FRAUD_FEATURES: list[str] = [
    "max_embed_cosine",
    "min_dhash_hamming",
    "pet_ood_prob",
    "species_text_mismatch",
    "goal_cost_ratio",
    "desc_entropy",
    "listings_24h",
    "account_age_days",
    "actions_per_min",
    "inter_event_cv",
    "pow_solve_ms",
    "pointer_entropy",
    "session_burst_ratio",
]

VISUAL_DEDUP_INDICES = [0, 1, 2, 3]
BEHAVIORAL_INDICES = [4, 5, 6, 7, 8, 9, 10, 11, 12]


def generate_adversarial_fraud_dataset(n_rows: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Create reproducible adversarial benchmark covering stolen-photo scams and bot clicks."""
    rng = np.random.default_rng(seed)
    n_fraud = max(60, int(n_rows * 0.14))
    n_legit = n_rows - n_fraud

    # Legitimate rescuers & organic donors.
    legit = pd.DataFrame(
        {
            "max_embed_cosine": np.clip(rng.normal(0.58, 0.14, n_legit), 0.0, 0.94),
            "min_dhash_hamming": np.clip(rng.normal(24.0, 5.5, n_legit), 6.0, 48.0),
            "pet_ood_prob": np.clip(rng.beta(1.2, 12.0, n_legit), 0.0, 0.7),
            "species_text_mismatch": rng.binomial(1, 0.03, n_legit).astype(float),
            "goal_cost_ratio": np.clip(rng.lognormal(0.1, 0.35, n_legit), 0.4, 3.0),
            "desc_entropy": np.clip(rng.normal(4.1, 0.35, n_legit), 2.0, 5.2),
            "listings_24h": rng.poisson(1.4, n_legit).astype(float),
            "account_age_days": np.clip(rng.exponential(180.0, n_legit), 1.0, 1500.0),
            "actions_per_min": np.clip(rng.normal(3.2, 1.6, n_legit), 0.2, 12.0),
            "inter_event_cv": np.clip(rng.normal(0.72, 0.22, n_legit), 0.15, 2.0),
            "pow_solve_ms": np.clip(rng.normal(145.0, 45.0, n_legit), 40.0, 600.0),
            "pointer_entropy": np.clip(rng.normal(3.4, 0.55, n_legit), 0.8, 5.0),
            "session_burst_ratio": np.clip(rng.beta(1.5, 6.0, n_legit), 0.0, 0.8),
            "is_fraud": np.zeros(n_legit, dtype=int),
        }
    )

    # Half listing scams (recycled photos / OOD / inflated ask), half automated bot farms.
    # Realistic behavioral overlap so neither visual nor behavioral alone solves 100%.
    n_scam = n_fraud // 2
    n_bot = n_fraud - n_scam
    scam = pd.DataFrame(
        {
            "max_embed_cosine": np.clip(rng.normal(0.94, 0.05, n_scam), 0.72, 1.0),
            "min_dhash_hamming": np.clip(rng.normal(2.8, 2.6, n_scam), 0.0, 18.0),
            "pet_ood_prob": np.clip(rng.beta(3.2, 3.0, n_scam), 0.05, 1.0),
            "species_text_mismatch": rng.binomial(1, 0.40, n_scam).astype(float),
            "goal_cost_ratio": np.clip(rng.lognormal(0.6, 0.55, n_scam), 0.6, 8.0),
            "desc_entropy": np.clip(rng.normal(3.4, 0.55, n_scam), 1.5, 4.8),
            "listings_24h": np.clip(rng.poisson(3.2, n_scam), 1, 20).astype(float),
            "account_age_days": np.clip(rng.exponential(45.0, n_scam), 0.0, 400.0),
            "actions_per_min": np.clip(rng.normal(4.2, 2.0, n_scam), 0.4, 14.0),
            "inter_event_cv": np.clip(rng.normal(0.66, 0.25, n_scam), 0.1, 1.5),
            "pow_solve_ms": np.clip(rng.normal(135.0, 48.0, n_scam), 20.0, 500.0),
            "pointer_entropy": np.clip(rng.normal(3.1, 0.65, n_scam), 0.6, 4.6),
            "session_burst_ratio": np.clip(rng.beta(2.0, 4.5, n_scam), 0.05, 0.85),
            "is_fraud": np.ones(n_scam, dtype=int),
        }
    )
    bot = pd.DataFrame(
        {
            "max_embed_cosine": np.clip(rng.normal(0.62, 0.16, n_bot), 0.1, 0.98),
            "min_dhash_hamming": np.clip(rng.normal(20.0, 7.0, n_bot), 2.0, 45.0),
            "pet_ood_prob": np.clip(rng.beta(1.5, 8.0, n_bot), 0.0, 0.8),
            "species_text_mismatch": rng.binomial(1, 0.08, n_bot).astype(float),
            "goal_cost_ratio": np.clip(rng.lognormal(0.25, 0.4, n_bot), 0.5, 3.5),
            "desc_entropy": np.clip(rng.normal(3.8, 0.45, n_bot), 1.8, 4.9),
            "listings_24h": np.clip(rng.poisson(3.5, n_bot), 1, 20).astype(float),
            "account_age_days": np.clip(rng.exponential(25.0, n_bot), 0.0, 200.0),
            "actions_per_min": np.clip(rng.normal(18.0, 7.5, n_bot), 4.0, 60.0),
            "inter_event_cv": np.clip(rng.normal(0.22, 0.14, n_bot), 0.02, 0.85),
            "pow_solve_ms": np.clip(rng.normal(48.0, 28.0, n_bot), 5.0, 180.0),
            "pointer_entropy": np.clip(rng.normal(1.4, 0.7, n_bot), 0.1, 3.4),
            "session_burst_ratio": np.clip(rng.beta(4.5, 2.0, n_bot), 0.2, 1.0),
            "is_fraud": np.ones(n_bot, dtype=int),
        }
    )

    combined = pd.concat([legit, scam, bot], ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = np.nonzero(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def _precision_at_top_frac(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.10) -> float:
    k = max(1, int(len(y_true) * frac))
    top_idx = np.argsort(-y_prob)[:k]
    return float(y_true[top_idx].mean())


def _threshold_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, _tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.nonzero(fpr <= target_fpr)[0]
    if len(valid) == 0:
        return 0.95
    thr = float(thresholds[valid[-1]])
    return min(0.99, max(0.05, thr))


def predict_fraud_from_json(model_dict: dict[str, Any], feature_rows: np.ndarray) -> np.ndarray:
    """Pure-Python LightGBM JSON evaluator mirroring browser/edge guard."""
    return evaluate_lgbm_trees(model_dict["trees"], feature_rows)


def train_fraud_model(
    out_path: Path,
    artifact_origin: str,
    fraud_csv: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train anti-scam & bot-defense classifier with low-FPR thresholds and ablations."""
    if fraud_csv is not None and fraud_csv.exists():
        df = pd.read_csv(fraud_csv)
    else:
        df = generate_adversarial_fraud_dataset(n_rows=1500, seed=seed)

    X = df[FRAUD_FEATURES].to_numpy(dtype=np.float64)
    y = df["is_fraud"].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_lr = np.zeros(len(df), dtype=np.float64)
    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_visual = np.zeros(len(df), dtype=np.float64)
    oof_behavior = np.zeros(len(df), dtype=np.float64)

    lgb_params = {
        "n_estimators": 100,
        "learning_rate": 0.06,
        "num_leaves": 15,
        "min_child_samples": 15,
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 1,
    }

    for tr, va in skf.split(X, y):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=800, random_state=seed))
        lr.fit(X[tr], y[tr])
        oof_lr[va] = lr.predict_proba(X[va])[:, 1]

        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(X[tr], y[tr])
        oof_lgb[va] = clf.predict_proba(X[va])[:, 1]

        clf_vis = lgb.LGBMClassifier(**lgb_params)
        clf_vis.fit(X[tr][:, VISUAL_DEDUP_INDICES], y[tr])
        oof_visual[va] = clf_vis.predict_proba(X[va][:, VISUAL_DEDUP_INDICES])[:, 1]

        clf_beh = lgb.LGBMClassifier(**lgb_params)
        clf_beh.fit(X[tr][:, BEHAVIORAL_INDICES], y[tr])
        oof_behavior[va] = clf_beh.predict_proba(X[va][:, BEHAVIORAL_INDICES])[:, 1]

    final_clf = lgb.LGBMClassifier(**lgb_params)
    final_clf.fit(X, y)

    thr_1pct = _threshold_at_fpr(y, oof_lgb, target_fpr=0.01)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_origin": artifact_origin,
        "model_name": "fraud_bot_guard_v1",
        "feature_names": FRAUD_FEATURES,
        "thresholds": {
            "challenge_soft": round(max(0.25, thr_1pct * 0.6), 4),
            "block_1pct_fpr": round(thr_1pct, 4),
        },
        "trees": final_clf.booster_.dump_model()["tree_info"],
        "cv_metrics": {
            "logistic_regression": {
                "roc_auc": round(float(roc_auc_score(y, oof_lr)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_lr)), 4),
                "recall_at_1pct_fpr": round(_recall_at_fpr(y, oof_lr, 0.01), 4),
                "precision_at_10pct": round(_precision_at_top_frac(y, oof_lr, 0.10), 4),
            },
            "lightgbm_combined": {
                "roc_auc": round(float(roc_auc_score(y, oof_lgb)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_lgb)), 4),
                "recall_at_1pct_fpr": round(_recall_at_fpr(y, oof_lgb, 0.01), 4),
                "precision_at_10pct": round(_precision_at_top_frac(y, oof_lgb, 0.10), 4),
            },
            "ablation_visual_dedup_only": {
                "roc_auc": round(float(roc_auc_score(y, oof_visual)), 4),
                "recall_at_1pct_fpr": round(_recall_at_fpr(y, oof_visual, 0.01), 4),
            },
            "ablation_behavioral_only": {
                "roc_auc": round(float(roc_auc_score(y, oof_behavior)), 4),
                "recall_at_1pct_fpr": round(_recall_at_fpr(y, oof_behavior, 0.01), 4),
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
