"""Verify/sync ML artifacts into web/public/artifacts, create sample images, and emit TS parity fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from furfund_ml.adoption_model import (
    ADOPTION_FEATURES,
    extract_adoption_features,
    predict_adoption_from_json,
)
from furfund_ml.fraud_model import FRAUD_FEATURES, predict_fraud_from_json
from furfund_ml.pipeline import BROWSER_BUNDLE_FILES, MAX_BROWSER_BUNDLE_MB
from furfund_ml.splits import compute_dhash64

SYNC_FILES = (*BROWSER_BUNDLE_FILES, "unit_economics.json", "manifest.json")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _draw_sample_pet(path: Path, species: str) -> None:
    """Create a deterministic, recognizable synthetic pet illustration for offline demo testing."""
    size = 320
    if species == "dog":
        bg = (232, 240, 235)
        fur = (182, 126, 74)
        ear = (132, 84, 46)
        nose = (34, 28, 24)
        collar = (217, 130, 24)
    else:
        bg = (236, 238, 242)
        fur = (118, 128, 138)
        ear = (88, 96, 108)
        nose = (204, 128, 138)
        collar = (15, 118, 110)

    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)

    # Soft horizon block for visual depth
    draw.rectangle((0, 215, size, size), fill=(bg[0] - 18, bg[1] - 14, bg[2] - 16))
    # Shoulders + collar
    draw.ellipse((74, 200, 246, 338), fill=fur)
    draw.rounded_rectangle((112, 208, 208, 228), radius=8, fill=collar)
    draw.ellipse((150, 222, 170, 242), fill=(245, 222, 168))

    if species == "dog":
        draw.ellipse((60, 74, 118, 190), fill=ear)
        draw.ellipse((202, 74, 260, 190), fill=ear)
    else:
        draw.polygon([(92, 132), (82, 46), (146, 92)], fill=ear)
        draw.polygon([(228, 132), (238, 46), (174, 92)], fill=ear)
        draw.polygon([(102, 120), (96, 66), (138, 98)], fill=(214, 176, 178))
        draw.polygon([(218, 120), (224, 66), (182, 98)], fill=(214, 176, 178))

    # Head + snout
    draw.ellipse((86, 72, 234, 216), fill=fur)
    draw.ellipse((124, 138, 196, 196), fill=(238, 229, 214))

    # Eyes with catchlights
    draw.ellipse((116, 118, 140, 142), fill=(24, 26, 26))
    draw.ellipse((180, 118, 204, 142), fill=(24, 26, 26))
    draw.ellipse((122, 122, 129, 129), fill=(255, 255, 255))
    draw.ellipse((186, 122, 193, 129), fill=(255, 255, 255))

    # Nose + mouth
    draw.ellipse((148, 146, 172, 164), fill=nose)
    draw.arc((134, 158, 160, 182), start=0, end=155, fill=(45, 36, 32), width=3)
    draw.arc((160, 158, 186, 182), start=25, end=180, fill=(45, 36, 32), width=3)

    if species == "cat":
        for dy in (152, 162, 172):
            draw.line((132, dy, 88, dy - 6), fill=(68, 72, 76), width=2)
            draw.line((188, dy, 232, dy - 6), fill=(68, 72, 76), width=2)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=92)


def _draw_nonpet_ood(path: Path) -> None:
    """Create a stark high-contrast checkerboard image to trigger the OOD non-pet gate."""
    size = 320
    tile = 32
    grid = np.indices((size, size)).sum(axis=0) // tile
    bw = ((grid % 2) * 235 + 10).astype(np.uint8)
    rgb = np.stack([bw, bw, np.clip(bw.astype(int) - 10, 0, 255).astype(np.uint8)], axis=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="JPEG", quality=92)


def _find_matching_catalog_image(src_dir: Path, target_dhash: str) -> Path | None:
    """Locate a local image matching the first shelter_twin_index dHash64 if smoke data exists."""
    search_dirs = [
        src_dir / "_smoke_data" / "petfinder-adoption-prediction" / "train_images",
        src_dir / "_smoke_data" / "petfinder-pawpularity-score" / "train",
    ]
    for folder in search_dirs:
        if not folder.exists():
            continue
        for img_path in sorted(folder.glob("*.jpg")):
            if f"{compute_dhash64(img_path):016x}" == target_dhash:
                return img_path
    return None


def _build_parity_fixture(dst_dir: Path, out_fixture: Path) -> None:
    adoption_model = json.loads((dst_dir / "adoption_risk_model.json").read_text(encoding="utf-8"))
    fraud_model = json.loads((dst_dir / "fraud_bot_guard.json").read_text(encoding="utf-8"))

    adoption_inputs: list[dict[str, Any]] = [
        {
            "Type": 1,
            "Age": 2,
            "Breed1": 265,
            "Breed2": 0,
            "Gender": 1,
            "Color1": 1,
            "MaturitySize": 2,
            "FurLength": 2,
            "Vaccinated": 1,
            "Dewormed": 1,
            "Sterilized": 1,
            "Health": 1,
            "Quantity": 1,
            "Fee": 0,
            "PhotoAmt": 5,
            "VideoAmt": 1,
            "Description": "Friendly playful puppy, loving and gentle with kids.",
            "vision_pawpularity": 52.0,
            "vision_blur_prob": 0.04,
            "vision_eyes_prob": 0.88,
            "vision_face_prob": 0.94,
        },
        {
            "Type": 2,
            "Age": 60,
            "Breed1": 307,
            "Breed2": 0,
            "Gender": 2,
            "Color1": 2,
            "MaturitySize": 2,
            "FurLength": 1,
            "Vaccinated": 2,
            "Dewormed": 2,
            "Sterilized": 2,
            "Health": 2,
            "Quantity": 1,
            "Fee": 100,
            "PhotoAmt": 1,
            "VideoAmt": 0,
            "Description": "Urgent vet medical care needed for injured senior cat. Help save her.",
            "vision_pawpularity": 28.5,
            "vision_blur_prob": 0.22,
            "vision_eyes_prob": 0.51,
            "vision_face_prob": 0.67,
        },
        {
            "Type": 1,
            "Age": 18,
            "Breed1": 307,
            "Breed2": 266,
            "Gender": 3,
            "Color1": 5,
            "MaturitySize": 3,
            "FurLength": 1,
            "Vaccinated": 3,
            "Dewormed": 3,
            "Sterilized": 2,
            "Health": 1,
            "Quantity": 2,
            "Fee": 50,
            "PhotoAmt": 0,
            "VideoAmt": 0,
            "Description": "",
            "vision_pawpularity": 38.0,
            "vision_blur_prob": 0.05,
            "vision_eyes_prob": 0.75,
            "vision_face_prob": 0.85,
        },
        {
            "Type": 2,
            "Age": 6,
            "Breed1": 266,
            "Breed2": 0,
            "Gender": 2,
            "Color1": 7,
            "MaturitySize": 1,
            "FurLength": 3,
            "Vaccinated": 1,
            "Dewormed": 2,
            "Sterilized": 3,
            "Health": 1,
            "Quantity": 1,
            "Fee": 0,
            "PhotoAmt": 3,
            "VideoAmt": 0,
            "Description": "Calm sweet kitten recovering at clinic after emergency rescue.",
            "vision_pawpularity": 61.2,
            "vision_blur_prob": 0.02,
            "vision_eyes_prob": 0.93,
            "vision_face_prob": 0.96,
        },
        {
            "Type": 1,
            "Age": 96,
            "Breed1": 109,
            "Breed2": 0,
            "Gender": 1,
            "Color1": 1,
            "MaturitySize": 3,
            "FurLength": 2,
            "Vaccinated": 2,
            "Dewormed": 1,
            "Sterilized": 1,
            "Health": 3,
            "Quantity": 1,
            "Fee": 150,
            "PhotoAmt": 2,
            "VideoAmt": 0,
            "Description": "Senior rescue dog needs surgery and critical sponsor care.",
            "vision_pawpularity": 33.4,
            "vision_blur_prob": 0.14,
            "vision_eyes_prob": 0.62,
            "vision_face_prob": 0.78,
        },
    ]

    df_adopt = pd.DataFrame(adoption_inputs)
    X_adopt = extract_adoption_features(df_adopt, tfidf_model=adoption_model.get("tfidf_model"))
    n_expected = len(adoption_model["feature_names"])
    X_adopt = X_adopt[:, :n_expected]
    raw_p, cal_p = predict_adoption_from_json(adoption_model, X_adopt)

    fraud_rows = np.array(
        [
            [0.45, 26.0, 0.04, 0.0, 1.0, 4.2, 1.0, 240.0, 2.5, 0.85, 160.0, 3.6, 0.12],
            [0.98, 1.0, 0.15, 1.0, 3.8, 2.4, 9.0, 2.0, 4.5, 0.60, 140.0, 2.8, 0.35],
            [0.62, 22.0, 0.08, 0.0, 1.1, 3.7, 6.0, 3.0, 35.0, 0.09, 18.0, 0.6, 0.92],
            [0.72, 14.0, 0.78, 0.0, 2.2, 3.1, 3.0, 15.0, 7.0, 0.45, 95.0, 2.4, 0.40],
            [0.52, 20.0, 0.02, 0.0, 0.9, 4.5, 2.0, 420.0, 1.8, 0.95, 190.0, 3.9, 0.08],
        ],
        dtype=np.float64,
    )
    fraud_probs = predict_fraud_from_json(fraud_model, fraud_rows)

    fixture = {
        "adoption_feature_names": adoption_model["feature_names"],
        "adoption_cases": [
            {
                "input": row_in,
                "features": [float(v) for v in X_adopt[i]],
                "raw_prob": float(raw_p[i]),
                "calibrated_prob": float(cal_p[i]),
            }
            for i, row_in in enumerate(adoption_inputs)
        ],
        "fraud_feature_names": FRAUD_FEATURES,
        "fraud_cases": [
            {
                "features": [float(v) for v in fraud_rows[i]],
                "fraud_prob": float(fraud_probs[i]),
            }
            for i in range(fraud_rows.shape[0])
        ],
    }

    out_fixture.parent.mkdir(parents=True, exist_ok=True)
    out_fixture.write_text(json.dumps(fixture, indent=2), encoding="utf-8")


def sync_artifacts(src_dir: Path, dst_dir: Path, samples_dir: Path, fixture_path: Path) -> dict[str, Any]:
    """Copy verified artifacts, enforce bundle budget, create samples and parity fixture."""
    manifest_src = src_dir / "manifest.json"
    if not manifest_src.exists():
        raise FileNotFoundError(
            f"Missing {manifest_src}. Run `uv run python -m furfund_ml.pipeline --smoke --out-dir artifacts --epochs 1` first."
        )
    manifest = json.loads(manifest_src.read_text(encoding="utf-8"))

    dst_dir.mkdir(parents=True, exist_ok=True)
    bundle_bytes = 0
    for fname in SYNC_FILES:
        src_path = src_dir / fname
        if not src_path.exists():
            raise FileNotFoundError(f"Missing artifact file: {src_path}")
        if fname in manifest.get("artifacts", {}):
            expected_sha = manifest["artifacts"][fname]["sha256"]
            actual_sha = _sha256(src_path)
            if actual_sha != expected_sha:
                raise ValueError(f"SHA256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}")
        if fname in BROWSER_BUNDLE_FILES:
            bundle_bytes += src_path.stat().st_size
        shutil.copy2(src_path, dst_dir / fname)

    thumbs_src = src_dir / "twin_thumbs"
    thumbs_dst = dst_dir / "twin_thumbs"
    thumb_count = 0
    if thumbs_src.exists():
        thumbs_dst.mkdir(parents=True, exist_ok=True)
        for existing in thumbs_dst.glob("*.jpg"):
            existing.unlink()
        for jpg in sorted(thumbs_src.glob("*.jpg")):
            shutil.copy2(jpg, thumbs_dst / jpg.name)
            bundle_bytes += jpg.stat().st_size
            thumb_count += 1

    bundle_mb = bundle_bytes / (1024 * 1024)
    if bundle_mb >= MAX_BROWSER_BUNDLE_MB:
        raise ValueError(f"Synced browser bundle {bundle_mb:.2f} MB exceeds {MAX_BROWSER_BUNDLE_MB:.2f} MB.")

    # Copy real held-out demo samples when available; otherwise synthesize deterministic illustrations.
    samples_dir.mkdir(parents=True, exist_ok=True)
    demo_src_dir = src_dir / "demo_samples"
    for species in ("dog", "cat"):
        demo_src = demo_src_dir / f"sample_{species}.jpg"
        demo_dst = samples_dir / f"sample_{species}.jpg"
        if demo_src.exists():
            shutil.copy2(demo_src, demo_dst)
        else:
            _draw_sample_pet(demo_dst, species)
    _draw_nonpet_ood(samples_dir / "sample_nonpet_ood.jpg")

    twin_index = json.loads((dst_dir / "shelter_twin_index.json").read_text(encoding="utf-8"))
    dup_target = samples_dir / "sample_duplicate_scam.jpg"
    matched_img: Path | None = None
    if thumbs_dst.exists():
        for pet in twin_index.get("pets", []):
            cand = thumbs_dst / f"{pet.get('pet_id', '')}.jpg"
            if cand.exists():
                matched_img = cand
                break
    if matched_img is None:
        first_dhash = twin_index["pets"][0]["dhash64"] if twin_index.get("pets") else ""
        matched_img = _find_matching_catalog_image(src_dir, first_dhash) if first_dhash else None
    if matched_img is not None:
        shutil.copy2(matched_img, dup_target)
    else:
        # Fallback: copy sample_dog if smoke images are absent (real Kaggle runs can supply catalog image).
        shutil.copy2(samples_dir / "sample_dog.jpg", dup_target)

    _build_parity_fixture(dst_dir, fixture_path)
    return {
        "artifact_origin": manifest["artifact_origin"],
        "browser_bundle_mb": round(bundle_mb, 4),
        "twin_thumbs_synced": thumb_count,
        "samples_written": sorted(p.name for p in samples_dir.glob("*.jpg")),
        "duplicate_matched_catalog": matched_img is not None,
        "fixture_path": str(fixture_path),
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Sync verified ML artifacts to web/public/artifacts/.")
    parser.add_argument("--src", type=Path, default=repo_root / "artifacts")
    parser.add_argument("--dst", type=Path, default=repo_root / "web" / "public" / "artifacts")
    parser.add_argument("--samples", type=Path, default=repo_root / "web" / "public" / "samples")
    parser.add_argument(
        "--fixture",
        type=Path,
        default=repo_root / "web" / "src" / "ml" / "__tests__" / "python_parity_fixture.json",
    )
    args = parser.parse_args()
    summary = sync_artifacts(args.src, args.dst, args.samples, args.fixture)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
