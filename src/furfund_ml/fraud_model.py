"""Model 3 v2: Real hard-negative visual scam dedup + behavioral bot guard + evasion stress test."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from furfund_ml import SCHEMA_VERSION
from furfund_ml.adoption_model import evaluate_lgbm_trees
from furfund_ml.splits import compute_dhash64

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


def _dhash_pil(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def build_real_visual_scam_signals(
    images_dir: Path | None,
    onnx_path: Path | None,
    max_pairs: int = 320,
    seed: int = 42,
) -> dict[str, np.ndarray] | None:
    """Compute real cropped/re-saved stolen-photo vs nearest-neighbor legitimate hard negatives."""
    if images_dir is None or onnx_path is None or not images_dir.exists() or not onnx_path.exists():
        return None
    paths = sorted(images_dir.glob("*.jpg"))
    if len(paths) < 40:
        return None

    from furfund_ml.vision_model import _LAST_TRAINED_MODELS, preprocess_pil_image, ort as _ort
    import torch

    rng = np.random.default_rng(seed)
    sel_count = min(max_pairs, len(paths))
    chosen = [paths[int(i)] for i in rng.choice(len(paths), size=sel_count, replace=False)]

    sess = _ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]) if _ort is not None else None
    t_model = _LAST_TRAINED_MODELS.get(str(onnx_path.resolve()))
    device = torch.device("cuda" if (t_model is not None and torch.cuda.is_available()) else "cpu")
    if t_model is not None and sess is None:
        t_model = t_model.to(device).eval()

    def _infer(imgs: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        embs, oods = [], []
        for s in range(0, len(imgs), 32):
            arr = np.stack([preprocess_pil_image(im) for im in imgs[s : s + 32]], axis=0).astype(np.float32)
            if sess is not None:
                _p, _t, e, o = sess.run(None, {"image": arr})
            else:
                with torch.no_grad():
                    _p, _t, e_t, o_t = t_model(torch.from_numpy(arr).to(device))
                e, o = e_t.cpu().numpy(), o_t.cpu().numpy()
            embs.append(e)
            oods.append(1.0 / (1.0 + np.exp(-np.clip(o.ravel(), -50.0, 50.0))))
        return np.vstack(embs), 1.0 - np.concatenate(oods)

    orig_imgs = [Image.open(p).convert("RGB") for p in chosen]
    orig_hashes = [compute_dhash64(p) for p in chosen]
    orig_embs, orig_ood = _infer(orig_imgs)

    # Hard negatives: nearest distinct image in the real PetFinder pool.
    sim_mat = orig_embs @ orig_embs.T
    np.fill_diagonal(sim_mat, -1.0)
    legit_cos = sim_mat.max(axis=1)
    legit_ham = np.array(
        [min((orig_hashes[i] ^ orig_hashes[j]).bit_count() for j in range(sel_count) if j != i) for i in range(sel_count)],
        dtype=np.float64,
    )

    # Real stolen-photo positives: 10-22% crop + brightness jitter + JPEG q60 re-save.
    attack_imgs = []
    attack_hashes = []
    for im in orig_imgs:
        w, h = im.size
        frac = float(rng.uniform(0.78, 0.90))
        cw, ch = max(16, int(w * frac)), max(16, int(h * frac))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        mod = ImageEnhance.Brightness(im.crop((x0, y0, x0 + cw, y0 + ch))).enhance(float(rng.uniform(0.88, 1.12)))
        buf = io.BytesIO()
        mod.save(buf, format="JPEG", quality=60)
        buf.seek(0)
        reloaded = Image.open(buf).convert("RGB")
        attack_imgs.append(reloaded)
        attack_hashes.append(_dhash_pil(reloaded))

    att_embs, att_ood = _infer(attack_imgs)
    scam_cos = np.clip((att_embs @ orig_embs.T).max(axis=1), 0.0, 1.0)
    scam_ham = np.array(
        [min((attack_hashes[i] ^ orig_hashes[j]).bit_count() for j in range(sel_count)) for i in range(sel_count)],
        dtype=np.float64,
    )
    if t_model is not None and device.type == "cuda":
        t_model.to("cpu").eval()

    return {
        "legit_cos": np.clip(legit_cos, 0.0, 1.0),
        "legit_ham": legit_ham,
        "legit_ood": np.clip(orig_ood, 0.0, 1.0),
        "scam_cos": scam_cos,
        "scam_ham": scam_ham,
        "scam_ood": np.clip(att_ood, 0.0, 1.0),
    }


def generate_adversarial_fraud_dataset(
    n_rows: int = 1800,
    seed: int = 42,
    real_visual: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Create harder benchmark with realistic overlap and optional real PetFinder visual pairs."""
    rng = np.random.default_rng(seed)
    n_fraud = max(90, int(n_rows * 0.16))
    n_legit = n_rows - n_fraud
    n_scam = n_fraud // 2
    n_bot = n_fraud - n_scam

    if real_visual is not None:
        l_idx = rng.integers(0, len(real_visual["legit_cos"]), size=n_legit)
        s_idx = rng.integers(0, len(real_visual["scam_cos"]), size=n_scam)
        b_idx = rng.integers(0, len(real_visual["legit_cos"]), size=n_bot)
        l_cos, l_ham, l_ood = real_visual["legit_cos"][l_idx], real_visual["legit_ham"][l_idx], real_visual["legit_ood"][l_idx]
        s_cos, s_ham, s_ood = real_visual["scam_cos"][s_idx], real_visual["scam_ham"][s_idx], real_visual["scam_ood"][s_idx]
        b_cos, b_ham, b_ood = real_visual["legit_cos"][b_idx], real_visual["legit_ham"][b_idx], real_visual["legit_ood"][b_idx]
    else:
        # Realistic overlapping distributions (not trivially separable Gaussians).
        l_cos = np.clip(rng.normal(0.72, 0.15, n_legit), 0.1, 0.98)
        l_ham = np.clip(rng.normal(20.0, 7.5, n_legit), 3.0, 46.0)
        l_ood = np.clip(rng.beta(1.2, 10.0, n_legit), 0.0, 0.75)
        s_cos = np.clip(rng.normal(0.90, 0.08, n_scam), 0.62, 1.0)
        s_ham = np.clip(rng.normal(8.5, 6.0, n_scam), 0.0, 26.0)
        s_ood = np.clip(rng.beta(2.2, 4.5, n_scam), 0.0, 0.98)
        b_cos = np.clip(rng.normal(0.73, 0.15, n_bot), 0.1, 0.98)
        b_ham = np.clip(rng.normal(19.0, 8.0, n_bot), 2.0, 45.0)
        b_ood = np.clip(rng.beta(1.4, 9.0, n_bot), 0.0, 0.8)

    legit = pd.DataFrame(
        {
            "max_embed_cosine": l_cos,
            "min_dhash_hamming": l_ham,
            "pet_ood_prob": l_ood,
            "species_text_mismatch": rng.binomial(1, 0.05, n_legit).astype(float),
            "goal_cost_ratio": np.clip(rng.lognormal(0.15, 0.50, n_legit), 0.4, 5.0),
            "desc_entropy": np.clip(rng.normal(4.0, 0.55, n_legit), 1.5, 5.2),
            "listings_24h": rng.poisson(2.1, n_legit).astype(float),
            "account_age_days": np.clip(rng.exponential(90.0, n_legit), 1.0, 1200.0),
            "actions_per_min": np.clip(rng.normal(5.2, 3.6, n_legit), 0.3, 28.0),
            "inter_event_cv": np.clip(rng.normal(0.62, 0.28, n_legit), 0.08, 2.0),
            "pow_solve_ms": np.clip(rng.normal(125.0, 52.0, n_legit), 18.0, 500.0),
            "pointer_entropy": np.clip(rng.normal(3.1, 0.78, n_legit), 0.4, 5.0),
            "session_burst_ratio": np.clip(rng.beta(2.0, 4.5, n_legit), 0.0, 0.92),
            "is_fraud": np.zeros(n_legit, dtype=int),
        }
    )
    scam = pd.DataFrame(
        {
            "max_embed_cosine": s_cos,
            "min_dhash_hamming": s_ham,
            "pet_ood_prob": s_ood,
            "species_text_mismatch": rng.binomial(1, 0.32, n_scam).astype(float),
            "goal_cost_ratio": np.clip(rng.lognormal(0.55, 0.65, n_scam), 0.5, 9.0),
            "desc_entropy": np.clip(rng.normal(3.45, 0.65, n_scam), 1.2, 4.9),
            "listings_24h": np.clip(rng.poisson(3.4, n_scam), 0, 22).astype(float),
            "account_age_days": np.clip(rng.exponential(42.0, n_scam), 0.0, 500.0),
            "actions_per_min": np.clip(rng.normal(5.8, 3.8, n_scam), 0.4, 24.0),
            "inter_event_cv": np.clip(rng.normal(0.58, 0.28, n_scam), 0.08, 1.8),
            "pow_solve_ms": np.clip(rng.normal(118.0, 52.0, n_scam), 15.0, 450.0),
            "pointer_entropy": np.clip(rng.normal(2.9, 0.80, n_scam), 0.4, 4.8),
            "session_burst_ratio": np.clip(rng.beta(2.3, 4.0, n_scam), 0.02, 0.94),
            "is_fraud": np.ones(n_scam, dtype=int),
        }
    )
    bot = pd.DataFrame(
        {
            "max_embed_cosine": b_cos,
            "min_dhash_hamming": b_ham,
            "pet_ood_prob": b_ood,
            "species_text_mismatch": rng.binomial(1, 0.10, n_bot).astype(float),
            "goal_cost_ratio": np.clip(rng.lognormal(0.25, 0.50, n_bot), 0.4, 5.0),
            "desc_entropy": np.clip(rng.normal(3.75, 0.55, n_bot), 1.5, 5.0),
            "listings_24h": np.clip(rng.poisson(3.6, n_bot), 0, 22).astype(float),
            "account_age_days": np.clip(rng.exponential(35.0, n_bot), 0.0, 400.0),
            "actions_per_min": np.clip(rng.normal(13.5, 7.0, n_bot), 2.5, 55.0),
            "inter_event_cv": np.clip(rng.normal(0.28, 0.19, n_bot), 0.02, 1.1),
            "pow_solve_ms": np.clip(rng.normal(62.0, 38.0, n_bot), 5.0, 260.0),
            "pointer_entropy": np.clip(rng.normal(1.65, 0.85, n_bot), 0.05, 3.8),
            "session_burst_ratio": np.clip(rng.beta(4.0, 2.2, n_bot), 0.15, 1.0),
            "is_fraud": np.ones(n_bot, dtype=int),
        }
    )

    return pd.concat([legit, scam, bot], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = np.nonzero(fpr <= target_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0


def _precision_at_top_frac(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.10) -> float:
    k = max(1, int(len(y_true) * frac))
    return float(y_true[np.argsort(-y_prob)[:k]].mean())


def _threshold_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, _tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.nonzero(fpr <= target_fpr)[0]
    return min(0.99, max(0.05, float(thresholds[valid[-1]]))) if len(valid) > 0 else 0.95


def predict_fraud_from_json(model_dict: dict[str, Any], feature_rows: np.ndarray) -> np.ndarray:
    """Pure-Python LightGBM JSON evaluator mirroring browser/edge guard."""
    return evaluate_lgbm_trees(model_dict["trees"], feature_rows)


def train_fraud_model(
    out_path: Path,
    artifact_origin: str,
    fraud_csv: Path | None = None,
    pawpularity_images_dir: Path | None = None,
    onnx_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train anti-scam & bot-defense classifier with real visual hard negatives and evasion test."""
    real_visual = (
        build_real_visual_scam_signals(pawpularity_images_dir, onnx_path, max_pairs=320, seed=seed)
        if (fraud_csv is None and pawpularity_images_dir is not None and onnx_path is not None)
        else None
    )
    if fraud_csv is not None and fraud_csv.exists():
        df = pd.read_csv(fraud_csv)
    else:
        df = generate_adversarial_fraud_dataset(n_rows=1800, seed=seed, real_visual=real_visual)

    X = df[FRAUD_FEATURES].to_numpy(dtype=np.float64)
    y = df["is_fraud"].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_lr = np.zeros(len(df), dtype=np.float64)
    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_visual = np.zeros(len(df), dtype=np.float64)
    oof_behavior = np.zeros(len(df), dtype=np.float64)

    lgb_params = {
        "n_estimators": 140,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 18,
        "colsample_bytree": 0.85,
        "subsample": 0.85,
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 1,
    }

    for tr, va in skf.split(X, y):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=800, random_state=seed)).fit(X[tr], y[tr])
        oof_lr[va] = lr.predict_proba(X[va])[:, 1]
        oof_lgb[va] = lgb.LGBMClassifier(**lgb_params).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        oof_visual[va] = lgb.LGBMClassifier(**lgb_params).fit(X[tr][:, VISUAL_DEDUP_INDICES], y[tr]).predict_proba(X[va][:, VISUAL_DEDUP_INDICES])[:, 1]
        oof_behavior[va] = lgb.LGBMClassifier(**lgb_params).fit(X[tr][:, BEHAVIORAL_INDICES], y[tr]).predict_proba(X[va][:, BEHAVIORAL_INDICES])[:, 1]

    final_clf = lgb.LGBMClassifier(**lgb_params).fit(X, y)
    thr_1pct = _threshold_at_fpr(y, oof_lgb, target_fpr=0.01)

    # Adversarial slow-bot evasion stress test (throttled velocity mimicking humans).
    rng = np.random.default_rng(seed + 777)
    n_ev = 200
    ev_no_pow = df[df["is_fraud"] == 1].sample(n=n_ev, replace=True, random_state=seed).copy()
    ev_no_pow["actions_per_min"] = np.clip(rng.normal(4.8, 1.8, n_ev), 1.0, 10.0)
    ev_no_pow["inter_event_cv"] = np.clip(rng.normal(0.65, 0.18, n_ev), 0.25, 1.2)
    ev_no_pow["session_burst_ratio"] = np.clip(rng.beta(1.8, 5.0, n_ev), 0.02, 0.65)
    ev_with_pow = ev_no_pow.copy()
    # Headless/farmed bot struggles with real browser PoW timing distribution vs hardware ASICs/emulation
    ev_with_pow["pow_solve_ms"] = np.clip(rng.normal(24.0, 9.0, n_ev), 5.0, 55.0)
    ev_no_pow["pow_solve_ms"] = 135.0
    p_ev_no = final_clf.predict_proba(ev_no_pow[FRAUD_FEATURES].to_numpy(dtype=np.float64))[:, 1]
    p_ev_yes = final_clf.predict_proba(ev_with_pow[FRAUD_FEATURES].to_numpy(dtype=np.float64))[:, 1]

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_origin": artifact_origin,
        "model_name": "fraud_bot_guard_v2",
        "visual_benchmark_source": "real_petfinder_cropped_vs_nn" if real_visual is not None else "synthetic_overlapping",
        "feature_names": FRAUD_FEATURES,
        "thresholds": {
            "challenge_soft": round(max(0.20, thr_1pct * 0.6), 4),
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
            "evasion_stress_test": {
                "slow_bot_recall_without_pow": round(float((p_ev_no >= thr_1pct).mean()), 4),
                "slow_bot_recall_with_pow": round(float((p_ev_yes >= thr_1pct).mean()), 4),
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
