"""Decoupled feature engineering, imputation, scaling, and aggregation preprocessors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from .base import BaseDataTransformer, TextAndTypeNormalizer
from .constants import ECONOMY_ROUNDS, ECONOMY_T1_COLS, ECONOMY_T2_COLS


def _safe_nanmean(arr: np.ndarray, axis: int = 1) -> np.ndarray:
    """Compute nanmean along an axis without empty-slice warnings."""
    finite = np.isfinite(arr)
    counts = np.sum(finite, axis=axis)
    sums = np.nansum(arr, axis=axis)
    out = np.full(counts.shape, np.nan, dtype=float)
    valid = counts > 0
    out[valid] = sums[valid] / counts[valid]
    return out


class ResultsPreprocessor(BaseDataTransformer):
    """Feature engineering transformer for cleaned results.csv DataFrames."""

    def __init__(
        self,
        add_scores: bool = True,
        add_ranks: bool = True,
        add_targets: bool = True,
    ) -> None:
        self.add_scores = add_scores
        self.add_ranks = add_ranks
        self.add_targets = add_targets

    def add_round_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute total rounds, score margin, overtime flag, and CT round share."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if {"result_1", "result_2"}.issubset(out.columns):
            r1 = pd.to_numeric(out["result_1"], errors="coerce")
            r2 = pd.to_numeric(out["result_2"], errors="coerce")
            out["total_rounds"] = r1 + r2
            out["score_margin"] = (r1 - r2).abs()
            out["is_overtime"] = (out["total_rounds"] > 30).astype(int)

        if {"ct_1", "ct_2", "t_1", "t_2"}.issubset(out.columns):
            ct_total = pd.to_numeric(out["ct_1"], errors="coerce") + pd.to_numeric(out["ct_2"], errors="coerce")
            t_total = pd.to_numeric(out["t_1"], errors="coerce") + pd.to_numeric(out["t_2"], errors="coerce")
            reg_total = ct_total + t_total
            out["ct_rounds_total"] = ct_total
            out["t_rounds_total"] = t_total
            out["ct_round_share"] = np.where(reg_total > 0, ct_total / reg_total, np.nan)
        return out

    def add_rank_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute ranking differential, log-ratio, and favorite indicator."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if {"rank_1", "rank_2"}.issubset(out.columns):
            r1 = pd.to_numeric(out["rank_1"], errors="coerce").astype(float)
            r2 = pd.to_numeric(out["rank_2"], errors="coerce").astype(float)
            valid = (r1 > 0) & (r2 > 0)
            out["rank_diff"] = np.where(valid, r2 - r1, np.nan)
            out["log_rank_ratio"] = np.where(valid, np.log10(np.where(valid, r2 / np.where(r1 > 0, r1, 1.0), 1.0)), np.nan)
            out["t1_is_higher_ranked"] = np.where(valid, (r1 < r2).astype(float), np.nan)
        return out

    def add_binary_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create 0/1 target indicators for team 1 map and match wins."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if "map_winner" in out.columns:
            mw = pd.to_numeric(out["map_winner"], errors="coerce")
            out["t1_map_win"] = np.where(mw.isin([1, 2]), (mw == 1).astype(float), np.nan)
        if "match_winner" in out.columns:
            sw = pd.to_numeric(out["match_winner"], errors="coerce")
            out["t1_match_win"] = np.where(sw.isin([1, 2]), (sw == 1).astype(float), np.nan)
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply enabled feature engineering steps to results DataFrame."""
        out = TextAndTypeNormalizer.ensure_dataframe(X)
        if self.add_scores:
            out = self.add_round_metrics(out)
        if self.add_ranks:
            out = self.add_rank_metrics(out)
        if self.add_targets:
            out = self.add_binary_targets(out)
        return out


class PicksPreprocessor(BaseDataTransformer):
    """Feature engineering and map-pick annotation transformer for picks.csv."""

    def __init__(self, add_veto_counts: bool = True) -> None:
        self.add_veto_counts = add_veto_counts

    def add_veto_summary_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Count valid bans, picks, and decider presence per series."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        t1_bans = [c for c in ("t1_removed_1", "t1_removed_2", "t1_removed_3") if c in out.columns]
        t2_bans = [c for c in ("t2_removed_1", "t2_removed_2", "t2_removed_3") if c in out.columns]
        picks_cols = [c for c in ("t1_picked_1", "t2_picked_1") if c in out.columns]

        if t1_bans:
            out["t1_bans_count"] = out[t1_bans].notna().sum(axis=1)
        if t2_bans:
            out["t2_bans_count"] = out[t2_bans].notna().sum(axis=1)
        if picks_cols:
            out["picks_count"] = out[picks_cols].notna().sum(axis=1)
        if "left_over" in out.columns:
            out["has_decider"] = out["left_over"].notna().astype(int)
        return out

    @staticmethod
    def annotate_map_picks(results_df: pd.DataFrame, picks_df: pd.DataFrame) -> pd.DataFrame:
        """Join results and picks by match_id and label whether each map was t1 pick, t2 pick, or decider."""
        res = TextAndTypeNormalizer.ensure_dataframe(results_df)
        pck = TextAndTypeNormalizer.ensure_dataframe(picks_df)
        needed = ["match_id", "team_1", "t1_picked_1", "t2_picked_1", "left_over"]
        missing = [c for c in needed if c not in pck.columns]
        if missing:
            raise ValueError(f"picks_df is missing required columns: {missing}")

        pck_sub = pck[needed].drop_duplicates(subset=["match_id"]).rename(
            columns={"team_1": "_picks_team_1"}
        )
        merged = res.merge(pck_sub, on="match_id", how="left")

        same_order = merged["team_1"] == merged["_picks_team_1"]
        t1_pick = np.where(same_order, merged["t1_picked_1"], merged["t2_picked_1"])
        t2_pick = np.where(same_order, merged["t2_picked_1"], merged["t1_picked_1"])

        is_t1_pick = merged["_map"].notna() & (merged["_map"] == t1_pick)
        is_t2_pick = merged["_map"].notna() & (merged["_map"] == t2_pick)
        is_decider = merged["_map"].notna() & (merged["_map"] == merged["left_over"])

        merged["map_origin"] = np.select(
            [is_t1_pick, is_t2_pick, is_decider],
            ["t1_pick", "t2_pick", "decider"],
            default="unknown",
        )
        merged["picked_by_t1"] = is_t1_pick.astype(int)
        merged["picked_by_t2"] = is_t2_pick.astype(int)
        merged["is_decider_map"] = is_decider.astype(int)
        return merged.drop(columns=["_picks_team_1", "t1_picked_1", "t2_picked_1", "left_over"])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply enabled veto summary features."""
        out = TextAndTypeNormalizer.ensure_dataframe(X)
        if self.add_veto_counts:
            out = self.add_veto_summary_features(out)
        return out


class EconomyPreprocessor(BaseDataTransformer):
    """Vectorized feature engineering and aggregation transformer for economy.csv."""

    def __init__(
        self,
        include_side_metrics: bool = True,
        include_buy_tiers: bool = True,
        include_pistol_metrics: bool = True,
    ) -> None:
        self.include_side_metrics = include_side_metrics
        self.include_buy_tiers = include_buy_tiers
        self.include_pistol_metrics = include_pistol_metrics

    def add_side_equipment_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute mean equipment per team and per CT/TR side across played rounds."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        eq_t1 = out[list(ECONOMY_T1_COLS)].to_numpy(dtype=float)
        eq_t2 = out[list(ECONOMY_T2_COLS)].to_numpy(dtype=float)

        t1_mean = _safe_nanmean(eq_t1, axis=1)
        t2_mean = _safe_nanmean(eq_t2, axis=1)
        out["t1_equip_mean"] = t1_mean
        out["t2_equip_mean"] = t2_mean
        out["equip_diff_mean"] = t1_mean - t2_mean

        if "t1_start" in out.columns:
            rounds = np.asarray(ECONOMY_ROUNDS)[None, :]
            t1_starts_ct = (out["t1_start"] == "ct").to_numpy()[:, None]
            t1_is_ct = np.where(rounds <= 15, t1_starts_ct, ~t1_starts_ct)
            eq_ct = np.where(t1_is_ct, eq_t1, eq_t2)
            eq_tr = np.where(t1_is_ct, eq_t2, eq_t1)
            out["ct_equip_mean"] = _safe_nanmean(eq_ct, axis=1)
            out["tr_equip_mean"] = _safe_nanmean(eq_tr, axis=1)
        return out

    def add_buy_tier_proportions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute proportions of eco, semi-eco, force-buy, and full-buy on non-pistol rounds."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        non_pistol_idx = np.r_[1:15, 16:30]
        eq_t1 = out[list(ECONOMY_T1_COLS)].to_numpy(dtype=float)[:, non_pistol_idx]
        eq_t2 = out[list(ECONOMY_T2_COLS)].to_numpy(dtype=float)[:, non_pistol_idx]

        for prefix, arr in (("t1", eq_t1), ("t2", eq_t2)):
            valid = np.isfinite(arr)
            denom = np.sum(valid, axis=1)
            for label, cond in (
                ("eco_share", valid & (arr <= 5000.0)),
                ("semi_eco_share", valid & (arr > 5000.0) & (arr <= 10000.0)),
                ("force_share", valid & (arr > 10000.0) & (arr <= 20000.0)),
                ("full_buy_share", valid & (arr > 20000.0)),
            ):
                share = np.full(len(out), np.nan, dtype=float)
                ok = denom > 0
                share[ok] = np.sum(cond[ok], axis=1) / denom[ok]
                out[f"{prefix}_{label}"] = share
        return out

    def add_pistol_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute pistol round wins and 2nd-round follow-up conversions."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        w1 = pd.to_numeric(out["1_winner"], errors="coerce") if "1_winner" in out.columns else pd.Series(np.nan, index=out.index)
        w2 = pd.to_numeric(out["2_winner"], errors="coerce") if "2_winner" in out.columns else pd.Series(np.nan, index=out.index)
        w16 = pd.to_numeric(out["16_winner"], errors="coerce") if "16_winner" in out.columns else pd.Series(np.nan, index=out.index)
        w17 = pd.to_numeric(out["17_winner"], errors="coerce") if "17_winner" in out.columns else pd.Series(np.nan, index=out.index)

        out["t1_pistol_wins"] = (w1 == 1.0).astype(int) + (w16 == 1.0).astype(int)
        out["t2_pistol_wins"] = (w1 == 2.0).astype(int) + (w16 == 2.0).astype(int)
        out["t1_r1_converted"] = ((w1 == 1.0) & (w2 == 1.0)).astype(int)
        out["t1_r16_converted"] = ((w16 == 1.0) & (w17 == 1.0)).astype(int)
        return out

    @staticmethod
    def aggregate_to_match(econ_features_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate map-level economy features to unique match_id level."""
        candidate_cols = [
            "t1_equip_mean",
            "t2_equip_mean",
            "equip_diff_mean",
            "ct_equip_mean",
            "tr_equip_mean",
            "t1_eco_share",
            "t1_force_share",
            "t1_full_buy_share",
            "t2_eco_share",
            "t2_force_share",
            "t2_full_buy_share",
            "t1_pistol_wins",
            "t2_pistol_wins",
        ]
        present = [col for col in candidate_cols if col in econ_features_df.columns]
        if not present:
            raise ValueError("No economy engineered columns found; run EconomyPreprocessor.transform() first.")
        agg_df = econ_features_df.groupby("match_id")[present].mean().reset_index()
        if {"t1_pistol_wins", "t2_pistol_wins"}.issubset(agg_df.columns):
            agg_df["pistol_diff_mean"] = agg_df["t1_pistol_wins"] - agg_df["t2_pistol_wins"]
        return agg_df

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply enabled economy feature engineering steps."""
        out = TextAndTypeNormalizer.ensure_dataframe(X)
        if self.include_side_metrics:
            out = self.add_side_equipment_metrics(out)
        if self.include_buy_tiers:
            out = self.add_buy_tier_proportions(out)
        if self.include_pistol_metrics:
            out = self.add_pistol_metrics(out)
        return out


class PlayersPreprocessor(BaseDataTransformer):
    """Stateful imputation, ratio engineering, and aggregation transformer for players.csv."""

    IMPUTE_COLUMNS: tuple[str, ...] = ("adr", "kast", "flash_assists", "adr_ct", "adr_t", "kast_ct", "kast_t")

    def __init__(
        self,
        missing_strategy: Literal["impute", "drop", "keep"] = "impute",
        add_missing_indicators: bool = True,
        add_ratios: bool = True,
    ) -> None:
        self.missing_strategy = missing_strategy
        self.add_missing_indicators = add_missing_indicators
        self.add_ratios = add_ratios

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        """Learn training-set medians for historical nullable player metrics."""
        super().fit(X, y)
        medians: dict[str, float] = {}
        for col in self.IMPUTE_COLUMNS:
            if col in X.columns:
                vals = pd.to_numeric(X[col], errors="coerce")
                med = vals.median()
                medians[col] = float(med) if pd.notna(med) else 0.0
        self.medians_ = medians
        return self

    def add_individual_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute headshot percentage, K/D ratio, and CT-vs-TR performance deltas."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if {"hs", "kills"}.issubset(out.columns):
            kills = pd.to_numeric(out["kills"], errors="coerce").astype(float)
            hs = pd.to_numeric(out["hs"], errors="coerce").astype(float)
            out["hs_pct"] = np.where(kills > 0, (hs / np.where(kills > 0, kills, 1.0)) * 100.0, np.nan)
        if {"kills", "deaths"}.issubset(out.columns):
            kills = pd.to_numeric(out["kills"], errors="coerce").astype(float)
            deaths = pd.to_numeric(out["deaths"], errors="coerce").astype(float)
            out["kd_ratio"] = np.where(deaths > 0, kills / np.where(deaths > 0, deaths, 1.0), kills)
        if {"rating_ct", "rating_t"}.issubset(out.columns):
            out["side_rating_delta"] = pd.to_numeric(out["rating_ct"], errors="coerce") - pd.to_numeric(out["rating_t"], errors="coerce")
        if {"adr_ct", "adr_t"}.issubset(out.columns):
            out["side_adr_delta"] = pd.to_numeric(out["adr_ct"], errors="coerce") - pd.to_numeric(out["adr_t"], errors="coerce")
        return out

    def handle_missing_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply missingness indicators and configured missing-value handling strategy."""
        if self.missing_strategy not in ("impute", "drop", "keep"):
            raise ValueError(f"Invalid missing_strategy '{self.missing_strategy}'. Expected 'impute', 'drop', or 'keep'.")
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        cols = [col for col in self.IMPUTE_COLUMNS if col in out.columns]

        if self.add_missing_indicators:
            for col in cols:
                out[f"{col}_is_missing"] = out[col].isna().astype(int)

        if self.missing_strategy == "drop":
            core = [c for c in ("adr", "kast") if c in out.columns]
            if core:
                out = out.dropna(subset=core).reset_index(drop=True)
        elif self.missing_strategy == "impute":
            learned = getattr(self, "medians_", None)
            for col in cols:
                if out[col].isna().any():
                    fill_val = learned[col] if learned is not None and col in learned else out[col].median()
                    fill_val = float(fill_val) if pd.notna(fill_val) else 0.0
                    out[col] = out[col].fillna(fill_val)
        return out

    @staticmethod
    def aggregate_to_team_match(players_df: pd.DataFrame, min_players: int = 5) -> pd.DataFrame:
        """Aggregate player rows into team-level match statistics."""
        out = TextAndTypeNormalizer.ensure_dataframe(players_df)
        if "hs_pct" not in out.columns and {"hs", "kills"}.issubset(out.columns):
            kills = pd.to_numeric(out["kills"], errors="coerce").astype(float)
            hs = pd.to_numeric(out["hs"], errors="coerce").astype(float)
            out["hs_pct"] = np.where(kills > 0, (hs / np.where(kills > 0, kills, 1.0)) * 100.0, np.nan)

        agg_spec: dict[str, tuple[str, str]] = {"player_count": ("player_id", "nunique")}
        optional_aggs = {
            "rating_mean": ("rating", "mean"),
            "rating_std": ("rating", "std"),
            "adr_mean": ("adr", "mean"),
            "kast_mean": ("kast", "mean"),
            "hs_pct_mean": ("hs_pct", "mean"),
            "kddiff_sum": ("kddiff", "sum"),
            "fkdiff_sum": ("fkdiff", "sum"),
            "flash_assists_mean": ("flash_assists", "mean"),
        }
        for out_col, (src_col, func) in optional_aggs.items():
            if src_col in out.columns:
                agg_spec[out_col] = (src_col, func)

        grouped = out.groupby(["match_id", "team"]).agg(**agg_spec).reset_index()
        return grouped.loc[grouped["player_count"] >= min_players].reset_index(drop=True)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply missing-value handling and ratio feature engineering."""
        if self.missing_strategy == "impute" and not hasattr(self, "medians_"):
            raise NotFittedError("PlayersPreprocessor must be fitted before transform() when missing_strategy='impute'.")
        out = self.handle_missing_metrics(X)
        if self.add_ratios:
            out = self.add_individual_ratios(out)
        return out


class TabularPreprocessor(BaseDataTransformer):
    """Reusable scikit-learn preprocessor for numeric clipping, imputation, scaling, and encoding."""

    def __init__(
        self,
        numeric_columns: Sequence[str] | None = None,
        categorical_columns: Sequence[str] | None = None,
        impute_strategy: Literal["median", "mean", "most_frequent"] = "median",
        scaler: Literal["standard", "robust", "minmax"] | None = "standard",
        clip_quantiles: tuple[float, float] | None = (0.005, 0.995),
        encode_categoricals: bool = True,
    ) -> None:
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.impute_strategy = impute_strategy
        self.scaler = scaler
        self.clip_quantiles = clip_quantiles
        self.encode_categoricals = encode_categoricals

    def _build_scaler(self) -> StandardScaler | RobustScaler | MinMaxScaler | None:
        if self.scaler is None:
            return None
        if self.scaler == "standard":
            return StandardScaler()
        if self.scaler == "robust":
            return RobustScaler()
        if self.scaler == "minmax":
            return MinMaxScaler()
        raise ValueError(f"Unsupported scaler '{self.scaler}'. Expected 'standard', 'robust', 'minmax', or None.")

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        """Fit quantile bounds, imputer, scaler, and categorical encoder on training data."""
        super().fit(X, y)
        df = TextAndTypeNormalizer.ensure_dataframe(X)

        if self.numeric_columns is not None:
            num_cols = [c for c in self.numeric_columns if c in df.columns]
        else:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if self.categorical_columns is not None:
            cat_cols = [c for c in self.categorical_columns if c in df.columns]
        else:
            cat_cols = [
                c
                for c in df.columns
                if c not in num_cols and not pd.api.types.is_datetime64_any_dtype(df[c])
            ]

        self.numeric_columns_ = num_cols
        self.categorical_columns_ = cat_cols

        clip_bounds: dict[str, tuple[float, float]] = {}
        if num_cols:
            num_arr = df[num_cols].astype(float)
            if self.clip_quantiles is not None:
                low_q, high_q = self.clip_quantiles
                for col in num_cols:
                    s = num_arr[col].dropna()
                    if len(s) > 0:
                        clip_bounds[col] = (float(s.quantile(low_q)), float(s.quantile(high_q)))
            clipped = self.clip_numeric(num_arr, bounds=clip_bounds)
            self.num_imputer_ = SimpleImputer(strategy=self.impute_strategy)
            imputed = self.num_imputer_.fit_transform(clipped.to_numpy(dtype=float))
            self.scaler_ = self._build_scaler()
            if self.scaler_ is not None:
                self.scaler_.fit(imputed)
        else:
            self.num_imputer_ = None
            self.scaler_ = None
        self.clip_bounds_ = clip_bounds

        if self.encode_categoricals and cat_cols:
            cat_df = df[cat_cols].astype(object).where(df[cat_cols].notna(), "__MISSING__").astype(str)
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self.encoder_.fit(cat_df)
            cat_feature_names = self.encoder_.get_feature_names_out(cat_cols).tolist()
        else:
            self.encoder_ = None
            cat_feature_names = []

        self.feature_names_out_ = [*num_cols, *cat_feature_names]
        return self

    def clip_numeric(
        self,
        df: pd.DataFrame,
        bounds: dict[str, tuple[float, float]] | None = None,
    ) -> pd.DataFrame:
        """Clip numeric columns to fitted or supplied lower/upper bounds."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        active_bounds = bounds if bounds is not None else getattr(self, "clip_bounds_", {})
        for col, (low, high) in active_bounds.items():
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").astype(float).clip(lower=low, upper=high)
        return out

    def impute_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute numeric columns using the fitted SimpleImputer."""
        if not hasattr(self, "num_imputer_"):
            raise NotFittedError("TabularPreprocessor must be fitted before impute_numeric().")
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if self.num_imputer_ is None or not self.numeric_columns_:
            return out
        vals = self.num_imputer_.transform(out[self.numeric_columns_].to_numpy(dtype=float))
        out[self.numeric_columns_] = vals
        return out

    def scale_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale numeric columns using the fitted scaler."""
        if not hasattr(self, "scaler_"):
            raise NotFittedError("TabularPreprocessor must be fitted before scale_numeric().")
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if self.scaler_ is None or not self.numeric_columns_:
            return out
        vals = self.scaler_.transform(out[self.numeric_columns_].to_numpy(dtype=float))
        out[self.numeric_columns_] = vals
        return out

    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """One-hot encode categorical columns using the fitted OneHotEncoder."""
        if not hasattr(self, "encoder_"):
            raise NotFittedError("TabularPreprocessor must be fitted before encode_categorical().")
        if self.encoder_ is None or not self.categorical_columns_:
            return pd.DataFrame(index=df.index)
        cat_df = df[self.categorical_columns_].astype(object).where(df[self.categorical_columns_].notna(), "__MISSING__").astype(str)
        encoded = self.encoder_.transform(cat_df)
        names = self.encoder_.get_feature_names_out(self.categorical_columns_).tolist()
        return pd.DataFrame(encoded, columns=names, index=df.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform numeric and categorical features into a clean modeling DataFrame."""
        if not hasattr(self, "feature_names_out_"):
            raise NotFittedError("TabularPreprocessor must be fitted before transform().")
        df = TextAndTypeNormalizer.ensure_dataframe(X)

        parts: list[pd.DataFrame] = []
        if self.numeric_columns_:
            num_df = df[self.numeric_columns_].astype(float)
            num_df = self.clip_numeric(num_df)
            num_df = self.impute_numeric(num_df)
            num_df = self.scale_numeric(num_df)
            parts.append(num_df)

        if self.encoder_ is not None and self.categorical_columns_:
            parts.append(self.encode_categorical(df))

        if not parts:
            return pd.DataFrame(index=df.index)
        return pd.concat(parts, axis=1)
