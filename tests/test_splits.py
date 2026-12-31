"""Tests for leakage-free RescuerID and perceptual-hash CV splits."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from furfund_ml.splits import (
    compute_dhash64,
    hamming_distance64,
    make_phash_group_splits,
    make_rescuer_group_splits,
)


def test_rescuer_group_splits_have_zero_overlap() -> None:
    rng = np.random.default_rng(7)
    rescuers = [f"r_{i}" for i in range(15)]
    df = pd.DataFrame(
        {
            "RescuerID": [rescuers[int(i)] for i in rng.integers(0, len(rescuers), size=120)],
            "AdoptionSpeed": rng.choice([1, 2, 3, 4], size=120),
        }
    )
    folds = make_rescuer_group_splits(df, n_splits=5, seed=7)
    assert len(folds) == len(df)
    assert set(folds.tolist()).issubset({0, 1, 2, 3, 4})

    for rescuer, grp_df in df.assign(fold=folds).groupby("RescuerID"):
        assert grp_df["fold"].nunique() == 1, f"Rescuer {rescuer} leaked across folds"


def test_phash_group_splits_cluster_near_duplicates(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    img_paths: dict[str, Path] = {}

    # Create 18 distinct patterned images + 2 near-duplicates (exact + resized/recompressed).
    for i in range(18):
        arr = rng.integers(0, 255, size=(96, 96, 3), dtype=np.uint8)
        # Add bold quadrant structure so dHash separates distinct images cleanly.
        arr[:48, :48] = (i * 13) % 255
        arr[48:, 48:] = (255 - i * 11) % 255
        p = tmp_path / f"img_{i:02d}.jpg"
        Image.fromarray(arr).save(p, format="JPEG", quality=92)
        img_paths[f"img_{i:02d}"] = p

    # Exact duplicate of img_00 and resized/brightness-shifted near-duplicate of img_01.
    p_dup_exact = tmp_path / "img_dup_exact.jpg"
    with Image.open(img_paths["img_00"]) as im0:
        im0.save(p_dup_exact, format="JPEG", quality=75)
    img_paths["img_dup_exact"] = p_dup_exact

    p_dup_near = tmp_path / "img_dup_near.jpg"
    with Image.open(img_paths["img_01"]) as im1:
        resized = im1.resize((80, 80), Image.Resampling.BILINEAR)
        ImageEnhance.Brightness(resized).enhance(1.04).save(p_dup_near, format="JPEG", quality=80)
    img_paths["img_dup_near"] = p_dup_near

    assert hamming_distance64(compute_dhash64(img_paths["img_00"]), compute_dhash64(p_dup_exact)) <= 2
    assert hamming_distance64(compute_dhash64(img_paths["img_01"]), compute_dhash64(p_dup_near)) <= 6

    ids = sorted(img_paths.keys())
    df = pd.DataFrame(
        {
            "Id": ids,
            "Pawpularity": np.linspace(15.0, 90.0, len(ids)),
        }
    )
    folds, clusters, _hashes = make_phash_group_splits(df, img_paths, n_splits=5, max_hamming=6)
    id_to_fold = dict(zip(ids, folds.tolist()))

    assert clusters["img_00"] == clusters["img_dup_exact"]
    assert id_to_fold["img_00"] == id_to_fold["img_dup_exact"]
    assert clusters["img_01"] == clusters["img_dup_near"]
    assert id_to_fold["img_01"] == id_to_fold["img_dup_near"]
