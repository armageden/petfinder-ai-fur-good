"""End-to-end smoke pipeline, JSON/LightGBM parity, ONNX, and notebook checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import lightgbm as lgb
import nbformat as nbf
import numpy as np
import onnxruntime as ort
from sklearn.isotonic import IsotonicRegression

from furfund_ml.adoption_model import (
    ADOPTION_FEATURES,
    _fit_tfidf_linear,
    evaluate_lgbm_trees,
    extract_adoption_features,
    predict_adoption_from_json,
    score_tfidf_text,
)
from furfund_ml.data_discovery import generate_smoke_dataset
from furfund_ml.fraud_model import FRAUD_FEATURES, generate_adversarial_fraud_dataset, predict_fraud_from_json
from furfund_ml.pipeline import BROWSER_BUNDLE_FILES, MAX_BROWSER_BUNDLE_MB, run_pipeline


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_full_smoke_pipeline_and_onnx_and_parity(tmp_path: Path) -> None:
    manifest = run_pipeline(out_dir=tmp_path, smoke=True, epochs=1, seed=42)

    manifest_path = tmp_path / "manifest.json"
    assert manifest_path.exists()
    assert manifest["artifact_origin"] == "smoke_test_synthetic"
    assert manifest["browser_bundle_total_mb"] < MAX_BROWSER_BUNDLE_MB

    for fname in (*BROWSER_BUNDLE_FILES, "unit_economics.json"):
        fpath = tmp_path / fname
        assert fpath.exists()
        assert manifest["artifacts"][fname]["sha256"] == _sha256(fpath)

    # Verify ONNX Runtime execution on fresh random [1, 3, 224, 224] float32 input.
    sess = ort.InferenceSession(str(tmp_path / "pawpularity_multitask.onnx"), providers=["CPUExecutionProvider"])
    probe = np.random.default_rng(9).uniform(-1.0, 1.0, size=(1, 3, 224, 224)).astype(np.float32)
    paw, traits, emb, ood = sess.run(None, {"image": probe})

    assert paw.shape == (1, 1) and np.all(np.isfinite(paw))
    assert traits.shape == (1, 12) and np.all(np.isfinite(traits))
    assert emb.shape == (1, 128) and np.all(np.isfinite(emb))
    assert ood.shape == (1, 1) and np.all(np.isfinite(ood))
    assert abs(float(np.linalg.norm(emb[0])) - 1.0) < 1e-4

    # Verify exported adoption JSON runs cleanly on synthetic rows (including TF-IDF).
    adopt_json = json.loads((tmp_path / "adoption_risk_model.json").read_text(encoding="utf-8"))
    assert adopt_json["feature_names"] == ADOPTION_FEATURES
    assert len(ADOPTION_FEATURES) == 38
    assert "tfidf_model" in adopt_json
    assert "qwk_5class_adoption_speed" in adopt_json["cv_metrics"]
    assert "modality_ablation" in adopt_json["cv_metrics"]
    smoke_ds = generate_smoke_dataset(tmp_path / "_parity_smoke", n_adoption=40, n_pawpularity=16, seed=99)
    import pandas as pd

    df_adopt = pd.read_csv(smoke_ds.adoption_csv)
    X_adopt = extract_adoption_features(df_adopt, tfidf_model=adopt_json["tfidf_model"])
    raw_p, cal_p = predict_adoption_from_json(adopt_json, X_adopt)
    assert raw_p.shape == (len(df_adopt),)
    assert cal_p.shape == (len(df_adopt),)
    assert np.all((cal_p >= 0.0) & (cal_p <= 1.0))

    # Verify TF-IDF linear parity vs sklearn TfidfVectorizer + LogisticRegression.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts = df_adopt["Description"].fillna("").astype(str).tolist()
    y_adopt = (df_adopt["AdoptionSpeed"] == 4).astype(int).to_numpy()
    tfidf_dict = _fit_tfidf_linear(texts, y_adopt, max_features=400)
    vec = TfidfVectorizer(
        token_pattern=r"(?u)\b[a-z]{2,}\b",
        lowercase=True,
        ngram_range=(1, 2),
        max_features=400,
        sublinear_tf=True,
        norm="l2",
    )
    X_txt = vec.fit_transform(texts)
    lr_txt = LogisticRegression(C=1.5, max_iter=500, random_state=42).fit(X_txt, y_adopt)
    expected_txt = lr_txt.decision_function(X_txt)
    got_txt = np.array([score_tfidf_text(t, tfidf_dict) for t in texts])
    np.testing.assert_allclose(got_txt, expected_txt, atol=1e-6)

    # Verify exact LightGBM + IsotonicRegression numerical parity against pure-JSON evaluator.
    clf = lgb.LGBMClassifier(n_estimators=25, num_leaves=7, min_child_samples=5, random_state=42, verbosity=-1, n_jobs=1)
    clf.fit(X_adopt, y_adopt)
    lgb_probs = clf.predict_proba(X_adopt)[:, 1]
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(lgb_probs, y_adopt)
    expected_cal = iso.predict(lgb_probs)

    parity_dict = {
        "trees": clf.booster_.dump_model()["tree_info"],
        "calibrator": {
            "x_thresholds": [float(v) for v in iso.X_thresholds_],
            "y_thresholds": [float(v) for v in iso.y_thresholds_],
        },
    }
    json_raw, json_cal = predict_adoption_from_json(parity_dict, X_adopt)
    np.testing.assert_allclose(json_raw, lgb_probs, atol=1e-5)
    np.testing.assert_allclose(json_cal, expected_cal, atol=1e-5)

    # Verify fraud JSON parity against LightGBM.
    fraud_df = generate_adversarial_fraud_dataset(n_rows=120, seed=11)
    X_fraud = fraud_df[FRAUD_FEATURES].to_numpy(dtype=np.float64)
    y_fraud = fraud_df["is_fraud"].to_numpy(dtype=int)
    f_clf = lgb.LGBMClassifier(n_estimators=20, num_leaves=7, min_child_samples=5, random_state=11, verbosity=-1, n_jobs=1)
    f_clf.fit(X_fraud, y_fraud)
    f_expected = f_clf.predict_proba(X_fraud)[:, 1]
    f_json_probs = predict_fraud_from_json({"trees": f_clf.booster_.dump_model()["tree_info"]}, X_fraud)
    np.testing.assert_allclose(f_json_probs, f_expected, atol=1e-5)
    np.testing.assert_allclose(
        evaluate_lgbm_trees(f_clf.booster_.dump_model()["tree_info"], X_fraud), f_expected, atol=1e-5
    )


def test_kaggle_notebook_is_valid() -> None:
    import ast

    repo_root = Path(__file__).resolve().parent.parent
    nb_path = repo_root / "notebooks" / "petfinder_ai_fur_good_pipeline.ipynb"
    assert nb_path.exists(), "Run `uv run python scripts/build_notebook.py` to generate notebook."
    nb = nbf.read(nb_path, as_version=4)
    nbf.validate(nb)
    assert len(nb.cells) >= 10
    combined_code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"{nb_path.name}:cell_{idx}")
    for mod in sorted((repo_root / "src" / "furfund_ml").glob("*.py")):
        assert mod.name in combined_code, f"Notebook missing embedded module {mod.name}"
