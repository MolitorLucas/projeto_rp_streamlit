"""Chronological match-grouped dataset splitter preventing temporal and match leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from preprocessing.round_builder import ROUND_TARGET_COL


@dataclass(frozen=True)
class TemporalSplitResult:
    """Container holding disjoint train, validation, and test round splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    summary: dict[str, Any]


class TemporalMatchSplitter:
    """Split round-level data chronologically by whole match_id groups."""

    def __init__(
        self,
        train_frac: float = 0.70,
        val_frac: float = 0.15,
        test_frac: float = 0.15,
        max_train_matches: int | None = None,
        train_sample_mode: Literal["recent", "random"] = "recent",
        random_state: int = 42,
    ) -> None:
        if min(train_frac, val_frac, test_frac) <= 0.0:
            raise ValueError("All split fractions must be strictly positive.")
        if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
            raise ValueError("Split fractions must sum to 1.0.")
        if train_sample_mode not in ("recent", "random"):
            raise ValueError("train_sample_mode must be 'recent' or 'random'.")
        self.train_frac = float(train_frac)
        self.val_frac = float(val_frac)
        self.test_frac = float(test_frac)
        self.max_train_matches = max_train_matches
        self.train_sample_mode = train_sample_mode
        self.random_state = int(random_state)

    def split(self, rounds_df: pd.DataFrame) -> TemporalSplitResult:
        """Partition rounds chronologically without splitting any match_id across splits."""
        if not {"match_id", "date"}.issubset(rounds_df.columns):
            raise ValueError("rounds_df must contain 'match_id' and 'date' columns.")

        match_order = (
            rounds_df.groupby("match_id", as_index=False)["date"]
            .min()
            .sort_values(["date", "match_id"])
            .reset_index(drop=True)
        )
        ordered_ids = match_order["match_id"].to_numpy()
        n_matches = len(ordered_ids)
        if n_matches < 3:
            raise ValueError(f"Need at least 3 unique matches to split into train/val/test, got {n_matches}.")

        n_train = max(1, int(round(n_matches * self.train_frac)))
        n_val = max(1, int(round(n_matches * self.val_frac)))
        if n_train + n_val >= n_matches:
            n_train = max(1, n_matches - 2)
            n_val = 1

        train_ids = ordered_ids[:n_train]
        val_ids = ordered_ids[n_train : n_train + n_val]
        test_ids = ordered_ids[n_train + n_val :]

        total_train_matches = len(train_ids)
        if self.max_train_matches is not None and self.max_train_matches < len(train_ids):
            k = max(1, int(self.max_train_matches))
            if self.train_sample_mode == "recent":
                train_ids = train_ids[-k:]
            else:
                rng = np.random.default_rng(self.random_state)
                chosen_idx = np.sort(rng.choice(len(train_ids), size=k, replace=False))
                train_ids = train_ids[chosen_idx]

        train_df = rounds_df.loc[rounds_df["match_id"].isin(train_ids)].reset_index(drop=True)
        val_df = rounds_df.loc[rounds_df["match_id"].isin(val_ids)].reset_index(drop=True)
        test_df = rounds_df.loc[rounds_df["match_id"].isin(test_ids)].reset_index(drop=True)

        summary = {
            "total_matches": int(n_matches),
            "total_rounds": int(len(rounds_df)),
            "train_matches_available": int(total_train_matches),
            "train_matches": int(len(train_ids)),
            "train_rounds": int(len(train_df)),
            "val_matches": int(len(val_ids)),
            "val_rounds": int(len(val_df)),
            "test_matches": int(len(test_ids)),
            "test_rounds": int(len(test_df)),
            "train_date_min": str(pd.to_datetime(train_df["date"]).min().date()),
            "train_date_max": str(pd.to_datetime(train_df["date"]).max().date()),
            "val_date_min": str(pd.to_datetime(val_df["date"]).min().date()),
            "val_date_max": str(pd.to_datetime(val_df["date"]).max().date()),
            "test_date_min": str(pd.to_datetime(test_df["date"]).min().date()),
            "test_date_max": str(pd.to_datetime(test_df["date"]).max().date()),
            "train_pos_rate": float(train_df[ROUND_TARGET_COL].mean()) if ROUND_TARGET_COL in train_df else None,
            "val_pos_rate": float(val_df[ROUND_TARGET_COL].mean()) if ROUND_TARGET_COL in val_df else None,
            "test_pos_rate": float(test_df[ROUND_TARGET_COL].mean()) if ROUND_TARGET_COL in test_df else None,
        }
        return TemporalSplitResult(train=train_df, val=val_df, test=test_df, summary=summary)
