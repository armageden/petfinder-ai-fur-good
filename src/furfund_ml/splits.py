"""Leakage-free cross-validation splitters (RescuerID and dHash grouping)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

_POPCOUNT8 = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)


def compute_dhash64(image_path: Path) -> int:
    """Compute a 64-bit horizontal difference hash (9x8 grayscale)."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance64(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (int(a) ^ int(b)).bit_count()


def cluster_near_duplicates(hashes: dict[str, int], max_hamming: int = 6) -> dict[str, int]:
    """Group keys whose 64-bit hashes are within `max_hamming` via union-find."""
    keys = sorted(hashes.keys())
    n = len(keys)
    if n == 0:
        return {}
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    arr = np.array([hashes[k] for k in keys], dtype=np.uint64)
    for i in range(n - 1):
        xor_vals = np.bitwise_xor(arr[i], arr[i + 1 :]).view(np.uint8).reshape(-1, 8)
        dists = _POPCOUNT8[xor_vals].sum(axis=1)
        matches = np.nonzero(dists <= max_hamming)[0]
        for offset in matches:
            union(i, i + 1 + int(offset))

    root_to_cluster: dict[int, int] = {}
    clusters: dict[str, int] = {}
    for idx, key in enumerate(keys):
        root = find(idx)
        cid = root_to_cluster.setdefault(root, len(root_to_cluster))
        clusters[key] = cid
    return clusters


def assert_no_group_leakage(folds: np.ndarray, groups: np.ndarray | pd.Series) -> None:
    """Raise AssertionError if any group appears in more than one fold."""
    group_arr = np.asarray(groups)
    seen_folds_per_group: dict[object, set[int]] = {}
    for fold, grp in zip(folds, group_arr):
        seen_folds_per_group.setdefault(grp, set()).add(int(fold))
    leaked = {g: fs for g, fs in seen_folds_per_group.items() if len(fs) > 1}
    if leaked:
        sample = list(leaked.items())[:5]
        raise AssertionError(f"Group leakage detected across folds: {sample}")


def make_rescuer_group_splits(
    df: pd.DataFrame,
    target_col: str = "AdoptionSpeed",
    group_col: str = "RescuerID",
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Create StratifiedGroupKFold assignments grouped strictly by RescuerID."""
    if group_col not in df.columns:
        raise ValueError(f"Missing group column: {group_col}")
    if target_col not in df.columns:
        raise ValueError(f"Missing target column: {target_col}")

    groups = df[group_col].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    effective_splits = min(n_splits, len(unique_groups))
    if effective_splits < 2:
        raise ValueError("Need at least 2 unique RescuerID groups for CV splitting.")

    y = df[target_col].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    folds = np.full(len(df), -1, dtype=int)
    for fold, (_tr, val) in enumerate(splitter.split(np.zeros(len(df)), y, groups)):
        folds[val] = fold
    assert_no_group_leakage(folds, groups)
    return folds


def make_phash_group_splits(
    df: pd.DataFrame,
    image_paths: dict[str, Path],
    id_col: str = "Id",
    target_col: str = "Pawpularity",
    n_splits: int = 5,
    max_hamming: int = 6,
) -> tuple[np.ndarray, dict[str, int], dict[str, int]]:
    """Cluster near-duplicate images via dHash and assign GroupKFold splits."""
    if id_col not in df.columns:
        raise ValueError(f"Missing id column: {id_col}")
    hashes: dict[str, int] = {}
    for item_id in df[id_col].astype(str):
        img_path = image_paths.get(item_id)
        if img_path is not None and img_path.exists():
            hashes[item_id] = compute_dhash64(img_path)

    clusters = cluster_near_duplicates(hashes, max_hamming=max_hamming)
    next_cid = (max(clusters.values()) + 1) if clusters else 0
    group_ids: list[int] = []
    for item_id in df[id_col].astype(str):
        if item_id in clusters:
            group_ids.append(clusters[item_id])
        else:
            clusters[item_id] = next_cid
            group_ids.append(next_cid)
            next_cid += 1

    groups = np.asarray(group_ids, dtype=int)
    effective_splits = min(n_splits, len(np.unique(groups)))
    if effective_splits < 2:
        raise ValueError("Need at least 2 unique image clusters for CV splitting.")

    if target_col in df.columns and len(df) >= effective_splits * 4:
        bins = pd.qcut(df[target_col].rank(method="first"), q=4, labels=False)
        splitter = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=42)
        split_iter = splitter.split(np.zeros(len(df)), bins, groups)
    else:
        splitter = GroupKFold(n_splits=effective_splits)
        split_iter = splitter.split(np.zeros(len(df)), groups=groups)

    folds = np.full(len(df), -1, dtype=int)
    for fold, (_tr, val) in enumerate(split_iter):
        folds[val] = fold
    assert_no_group_leakage(folds, groups)
    return folds, clusters, hashes
