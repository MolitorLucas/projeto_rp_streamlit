"""Base transformer and stateless normalization primitives."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .constants import INVALID_ENTITY_TOKENS, VALID_BEST_OF, VALID_MAPS


class BaseDataTransformer(BaseEstimator, TransformerMixin):
    """Base scikit-learn compatible transformer for DataFrame cleaning and preprocessing."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        """Validate input DataFrame and record feature metadata."""
        df = TextAndTypeNormalizer.ensure_dataframe(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.n_features_in_ = int(df.shape[1])
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform input DataFrame without mutating the original object."""
        raise NotImplementedError("Subclasses must implement transform().")

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convenience alias for transform() on stateless cleaners."""
        return self.transform(df)


class TextAndTypeNormalizer:
    """Stateless, decoupled normalization primitives returning new DataFrames."""

    @staticmethod
    def ensure_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Validate that input is a DataFrame and return a shallow copy."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas.DataFrame, got {type(df).__name__}.")
        return df.copy()

    @staticmethod
    def parse_dates(
        df: pd.DataFrame,
        column: str = "date",
        drop_invalid: bool = True,
    ) -> pd.DataFrame:
        """Parse a date column with coercion and optionally drop invalid dates."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if column not in out.columns:
            return out
        out[column] = pd.to_datetime(out[column], errors="coerce")
        if drop_invalid:
            out = out.dropna(subset=[column]).reset_index(drop=True)
        return out

    @staticmethod
    def normalize_whitespace(
        df: pd.DataFrame,
        columns: Iterable[str],
    ) -> pd.DataFrame:
        """Strip outer whitespace and collapse internal whitespace to single spaces."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        for col in columns:
            if col not in out.columns:
                continue
            series = out[col]
            mask = series.notna()
            cleaned = pd.Series(np.nan, index=out.index, dtype=object)
            if mask.any():
                cleaned.loc[mask] = (
                    series.loc[mask]
                    .astype(str)
                    .str.strip()
                    .str.replace(r"\s+", " ", regex=True)
                )
            out[col] = cleaned
        return out

    @staticmethod
    def replace_sentinels(
        df: pd.DataFrame,
        columns: Iterable[str],
        sentinels: Iterable[str] = INVALID_ENTITY_TOKENS,
    ) -> pd.DataFrame:
        """Replace case-insensitive placeholder tokens with np.nan."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        sentinel_set = {str(token).strip().lower() for token in sentinels}
        for col in columns:
            if col not in out.columns:
                continue
            series = out[col]
            not_na = series.notna()
            if not not_na.any():
                out[col] = pd.Series(np.nan, index=out.index, dtype=object)
                continue
            normalized = series.loc[not_na].astype(str).str.strip().str.lower()
            is_sentinel = normalized.isin(sentinel_set)
            cleaned = series.astype(object).copy()
            cleaned.loc[not_na[not_na].index[is_sentinel.to_numpy()]] = np.nan
            out[col] = cleaned
        return out

    @staticmethod
    def parse_best_of_series(
        series: pd.Series,
        valid_values: Iterable[int] = VALID_BEST_OF,
    ) -> pd.Series:
        """Extract leading integer from noisy best_of strings into nullable Int64."""
        valid_set = set(valid_values)
        extracted = series.astype(str).str.extract(r"^\s*([0-9]+)", expand=False)
        numeric = pd.to_numeric(extracted, errors="coerce")
        numeric = numeric.where(numeric.isin(valid_set))
        return numeric.astype("Int64")

    @staticmethod
    def sanitize_map_columns(
        df: pd.DataFrame,
        columns: Iterable[str],
        valid_maps: Iterable[str] = VALID_MAPS,
    ) -> pd.DataFrame:
        """Normalize map names and replace non-pool tokens with np.nan."""
        out = TextAndTypeNormalizer.normalize_whitespace(df, columns)
        valid_lookup = {m.lower(): m for m in valid_maps}
        for col in columns:
            if col not in out.columns:
                continue
            series = out[col]
            not_na = series.notna()
            cleaned = pd.Series(np.nan, index=out.index, dtype=object)
            if not_na.any():
                lowered = series.loc[not_na].astype(str).str.lower()
                cleaned.loc[not_na] = lowered.map(valid_lookup)
            out[col] = cleaned
        return out

    @staticmethod
    def deduplicate(
        df: pd.DataFrame,
        subset: Sequence[str],
        keep: Literal["first", "last"] = "first",
    ) -> pd.DataFrame:
        """Drop duplicate rows across existing key columns and reset index."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        existing = [col for col in subset if col in out.columns]
        if not existing:
            return out
        return out.drop_duplicates(subset=existing, keep=keep).reset_index(drop=True)
