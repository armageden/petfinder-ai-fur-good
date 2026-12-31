"""End-to-end v2 training, distillation, ONNX export, budget check, and manifest CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
import pandas as pd

from furfund_ml import SCHEMA_VERSION
from furfund_ml.adoption_model import train_adoption_model
from furfund_ml.data_discovery import discover_datasets, generate_smoke_dataset
from furfund_ml.economics import compute_unit_economics
from furfund_ml.fraud_model import train_fraud_model
from furfund_ml.vision_model import (
    build_shelter_twin_index,
    extract_adoption_visual_features,
    train_vision_model,
)

BROWSER_BUNDLE_FILES = (
    "adoption_risk_model.json",
    "pawpularity_multitask.onnx",
    "shelter_twin_index.json",
    "fraud_bot_guard.json",
)
MAX_BROWSER_BUNDLE_MB = 15.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_pipeline(
    out_dir: Path,
    data_dir: Path | None = None,
    smoke: bool = False,
    epochs: int = 2,
    backbone: str = "custom",
    distill_teacher: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Model 2 (Vision) -> Model 1 (Multimodal Adoption) -> Twin Index -> Model 3 -> Economics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        smoke_dir = out_dir / "_smoke_data"
        ds = generate_smoke_dataset(smoke_dir, seed=seed)
        artifact_origin = "smoke_test_synthetic"
    else:
        ds = discover_datasets(data_dir=data_dir)
        if ds.adoption_csv is None or ds.pawpularity_csv is None or ds.pawpularity_images_dir is None:
            raise FileNotFoundError(
                "Real competition datasets not found. Attach PetFinder Adoption Prediction and "
                "Pawpularity datasets via --data-dir (or /kaggle/input), or pass --smoke for "
                "synthetic pipeline verification."
            )
        artifact_origin = "kaggle_trained"

    adoption_path = out_dir / "adoption_risk_model.json"
    onnx_path = out_dir / "pawpularity_multitask.onnx"
    twin_path = out_dir / "shelter_twin_index.json"
    fraud_path = out_dir / "fraud_bot_guard.json"
    econ_path = out_dir / "unit_economics.json"

    # 1. Model 2 first so real visual predictions feed Model 1 & Model 3.
    vision_summary = train_vision_model(
        pawpularity_csv=ds.pawpularity_csv,
        pawpularity_images_dir=ds.pawpularity_images_dir,
        onnx_path=onnx_path,
        artifact_origin=artifact_origin,
        epochs=epochs,
        backbone=backbone,
        distill_teacher=distill_teacher,
        seed=seed,
    )

    adopt_df = pd.read_csv(ds.adoption_csv)
    visual_feats = extract_adoption_visual_features(
        df=adopt_df,
        adoption_images_dir=ds.adoption_images_dir,
        onnx_path=onnx_path,
    )

    # 2. Model 1 Multimodal (Tabular + 400-term TF-IDF + Vision + Sentiment ablation + QWK).
    adoption_payload = train_adoption_model(
        adoption_csv=ds.adoption_csv,
        out_path=adoption_path,
        artifact_origin=artifact_origin,
        visual_features=visual_feats,
        sentiment_dir=ds.adoption_sentiment_dir,
        seed=seed,
    )

    # 3. Shelter Twin Index + up to 24 credited 240x240 JPEG thumbnails.
    twin_payload = build_shelter_twin_index(
        adoption_csv=ds.adoption_csv,
        adoption_model_dict=adoption_payload,
        onnx_path=onnx_path,
        out_path=twin_path,
        artifact_origin=artifact_origin,
        adoption_images_dir=ds.adoption_images_dir,
        fallback_images_dir=ds.pawpularity_images_dir,
        visual_features_df=visual_feats,
    )

    # 4. Model 3 Anti-Scam & Bot Guard with real cropped/NN hard negatives + evasion test.
    fraud_payload = train_fraud_model(
        out_path=fraud_path,
        artifact_origin=artifact_origin,
        pawpularity_images_dir=ds.pawpularity_images_dir,
        onnx_path=onnx_path,
        seed=seed,
    )

    # 5. Unit Economics.
    econ_payload = compute_unit_economics(out_path=econ_path, artifact_origin=artifact_origin)

    artifact_records: dict[str, dict[str, Any]] = {}
    browser_bundle_bytes = 0
    for fname in (*BROWSER_BUNDLE_FILES, "unit_economics.json"):
        fpath = out_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Expected artifact missing: {fpath}")
        size_bytes = fpath.stat().st_size
        if fname in BROWSER_BUNDLE_FILES:
            browser_bundle_bytes += size_bytes
        artifact_records[fname] = {
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 4),
            "sha256": _sha256_file(fpath),
        }

    thumbs_dir = out_dir / "twin_thumbs"
    thumbs_bytes = sum(p.stat().st_size for p in thumbs_dir.glob("*.jpg")) if thumbs_dir.exists() else 0
    browser_bundle_bytes += thumbs_bytes

    browser_bundle_mb = browser_bundle_bytes / (1024 * 1024)
    if browser_bundle_mb >= MAX_BROWSER_BUNDLE_MB:
        raise ValueError(
            f"Browser bundle {browser_bundle_mb:.2f} MB exceeds {MAX_BROWSER_BUNDLE_MB:.2f} MB limit."
        )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "pipeline_version": "2.0",
        "artifact_origin": artifact_origin,
        "browser_bundle_total_mb": round(browser_bundle_mb, 4),
        "browser_bundle_budget_mb": MAX_BROWSER_BUNDLE_MB,
        "twin_thumbs_count": twin_payload.get("thumb_count", 0),
        "twin_thumbs_mb": round(thumbs_bytes / (1024 * 1024), 4),
        "artifacts": artifact_records,
        "summaries": {
            "adoption_cv": adoption_payload["cv_metrics"],
            "vision_val": vision_summary,
            "shelter_twin_count": twin_payload["count"],
            "fraud_cv": fraud_payload["cv_metrics"],
            "unit_economics_per_1k_mau": econ_payload["monthly_cost_per_1k_mau_usd"],
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PawTwin AI / FurFund ML v2 pipeline.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run on synthetic smoke dataset.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--backbone", choices=["custom", "timm_mobilenetv3"], default="custom")
    parser.add_argument("--distill-teacher", action="store_true", help="Train ConvNeXt-Tiny teacher on GPU and distill.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = run_pipeline(
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        smoke=args.smoke,
        epochs=args.epochs,
        backbone=args.backbone,
        distill_teacher=args.distill_teacher,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
