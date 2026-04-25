"""Generate synthetic datasets for the fuzzy relational DB engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


def _generate_r1(seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    base_count = 100
    a1 = np.random.uniform(0, 100, base_count)
    a2 = np.clip(a1 * 0.55 + np.random.normal(0, 12, base_count), 0, 100)
    a3 = np.clip(1100 + a2 * 65 + np.random.normal(0, 400, base_count), 1000, 8000)

    duplicate_indices = np.random.choice(base_count, 10, replace=False)
    duplicate_a1 = np.clip(a1[duplicate_indices] + np.random.normal(0, 2, 10), 0, 100)
    duplicate_a2 = np.clip(a2[duplicate_indices] + np.random.normal(0, 3, 10), 0, 100)
    duplicate_a3 = np.clip(a3[duplicate_indices] + np.random.normal(0, 120, 10), 1000, 8000)

    all_a1 = np.concatenate([a1, duplicate_a1])
    all_a2 = np.concatenate([a2, duplicate_a2])
    all_a3 = np.concatenate([a3, duplicate_a3])

    return pd.DataFrame(
        {
            "id": np.arange(1, len(all_a1) + 1),
            "a1": np.round(all_a1, 2),
            "a2": np.round(all_a2, 2),
            "a3": np.round(all_a3, 2),
        }
    )


def _generate_r2(r1_a2_values: np.ndarray, seed: int = 99) -> pd.DataFrame:
    np.random.seed(seed)
    sample_count = 70
    random_count = 60

    sampled_a2 = np.random.choice(r1_a2_values, size=sample_count, replace=True)
    sampled_a2 = np.clip(sampled_a2 + np.random.normal(0, 8, sample_count), 0, 100)
    random_a2 = np.random.uniform(0, 100, random_count)
    a2_values = np.clip(np.concatenate([sampled_a2, random_a2]), 0, 100)
    a4_values = np.clip(a2_values * 0.45 + np.random.normal(0, 6, len(a2_values)), 0, 50)

    return pd.DataFrame(
        {
            "id": np.arange(1, len(a2_values) + 1),
            "a2": np.round(a2_values, 2),
            "a4": np.round(a4_values, 2),
        }
    )


def generate_datasets(raw_dir: Path) -> tuple[Path, Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    r1_path = raw_dir / "R1.csv"
    r2_path = raw_dir / "R2.csv"

    if r1_path.exists() and r2_path.exists():
        print("Raw dataset already exists. Skipping generation.")
        return r1_path, r2_path

    print("Generating synthetic dataset for relations R1 and R2...")
    r1 = _generate_r1()
    r2 = _generate_r2(r1["a2"].values)

    r1.to_csv(r1_path, index=False)
    r2.to_csv(r2_path, index=False)

    print(f"Generated R1: {len(r1)} rows, R2: {len(r2)} rows")
    return r1_path, r2_path
