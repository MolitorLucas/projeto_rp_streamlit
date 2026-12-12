"""Decoupled data cleaning classes for each CS:GO HLTV dataset."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

from .base import BaseDataTransformer, TextAndTypeNormalizer
from .constants import (
    DEFAULT_PISTOL_EQUIPMENT,
    ECONOMY_ROUNDS,
    ECONOMY_T1_COLS,
    ECONOMY_T2_COLS,
    ECONOMY_WINNER_COLS,
    MAX_TEAM_EQUIPMENT,
    PICKS_BAN_T1_COLS,
    PICKS_BAN_T2_COLS,
    PICKS_VETO_COLS,
    VALID_BEST_OF,
    VALID_MAPS,
)


class ResultsCleaner(BaseDataTransformer):
    """Cleaner with decoupled steps for results.csv."""

    def __init__(
        self,
        valid_maps: Sequence[str] | None = None,
        drop_invalid_maps: bool = True,
        drop_incomplete_scores: bool = True,
        min_winning_rounds: int = 16,
        drop_invalid_ranks: bool = True,
        drop_placeholder_teams: bool = True,
        deduplicate_keys: bool = True,
    ) -> None:
        self.valid_maps = valid_maps
        self.drop_invalid_maps = drop_invalid_maps
        self.drop_incomplete_scores = drop_incomplete_scores
        self.min_winning_rounds = min_winning_rounds
        self.drop_invalid_ranks = drop_invalid_ranks
        self.drop_placeholder_teams = drop_placeholder_teams
        self.deduplicate_keys = deduplicate_keys

    def _resolve_valid_maps(self) -> tuple[str, ...]:
        return tuple(self.valid_maps) if self.valid_maps is not None else VALID_MAPS

    def normalize_text_and_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse match dates and normalize whitespace on team and map names."""
        out = TextAndTypeNormalizer.parse_dates(df, column="date", drop_invalid=True)
        return TextAndTypeNormalizer.normalize_whitespace(out, ["team_1", "team_2", "_map"])

    def remove_placeholder_teams(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove sentinel team names and self-play rows."""
        out = TextAndTypeNormalizer.replace_sentinels(df, ["team_1", "team_2"])
        if {"team_1", "team_2"}.issubset(out.columns):
            valid = out["team_1"].notna() & out["team_2"].notna() & (out["team_1"] != out["team_2"])
            out = out.loc[valid].reset_index(drop=True)
        return out

    def filter_valid_maps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sanitize map names against the active vocabulary and drop walkovers."""
        out = TextAndTypeNormalizer.sanitize_map_columns(df, ["_map"], self._resolve_valid_maps())
        if self.drop_invalid_maps and "_map" in out.columns:
            out = out.loc[out["_map"].notna()].reset_index(drop=True)
        return out

    def filter_incomplete_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """Coerce round scores, drop negative scores, and filter unfinished maps."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if not {"result_1", "result_2"}.issubset(out.columns):
            return out
        out["result_1"] = pd.to_numeric(out["result_1"], errors="coerce")
        out["result_2"] = pd.to_numeric(out["result_2"], errors="coerce")
        valid = out["result_1"].notna() & out["result_2"].notna() & (out["result_1"] >= 0) & (out["result_2"] >= 0)
        if self.drop_incomplete_scores:
            valid = valid & (np.maximum(out["result_1"], out["result_2"]) >= self.min_winning_rounds)
        return out.loc[valid].reset_index(drop=True)

    def validate_side_and_winner_codes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate binary winner/side codes and non-negative regulation half scores."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        mask = pd.Series(True, index=out.index)
        for col in ("map_winner", "match_winner", "starting_ct"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")
                mask &= out[col].isin([1, 2])

        half_cols = ("ct_1", "t_1", "ct_2", "t_2")
        for col in half_cols:
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")
                mask &= out[col].notna() & (out[col] >= 0)

        if {"ct_1", "t_1", "result_1"}.issubset(out.columns):
            mask &= (out["ct_1"] + out["t_1"]) <= pd.to_numeric(out["result_1"], errors="coerce")
        if {"ct_2", "t_2", "result_2"}.issubset(out.columns):
            mask &= (out["ct_2"] + out["t_2"]) <= pd.to_numeric(out["result_2"], errors="coerce")

        return out.loc[mask].reset_index(drop=True)

    def filter_valid_ranks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep rows with strictly positive team rankings."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if not {"rank_1", "rank_2"}.issubset(out.columns):
            return out
        out["rank_1"] = pd.to_numeric(out["rank_1"], errors="coerce")
        out["rank_2"] = pd.to_numeric(out["rank_2"], errors="coerce")
        valid = (out["rank_1"] > 0) & (out["rank_2"] > 0)
        return out.loc[valid].reset_index(drop=True)

    def deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deduplicate map results by (match_id, _map)."""
        return TextAndTypeNormalizer.deduplicate(df, ["match_id", "_map"])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Execute all configured cleaning steps for results.csv."""
        out = self.normalize_text_and_dates(X)
        if self.drop_placeholder_teams:
            out = self.remove_placeholder_teams(out)
        out = self.filter_valid_maps(out)
        out = self.filter_incomplete_scores(out)
        out = self.validate_side_and_winner_codes(out)
        if self.drop_invalid_ranks:
            out = self.filter_valid_ranks(out)
        if self.deduplicate_keys:
            out = self.deduplicate(out)
        return out


class PicksCleaner(BaseDataTransformer):
    """Cleaner with decoupled steps for picks.csv."""

    def __init__(
        self,
        valid_maps: Sequence[str] | None = None,
        valid_best_of: Sequence[int] | None = None,
        drop_invalid_best_of: bool = True,
        align_teams: bool = True,
        drop_placeholder_teams: bool = True,
        deduplicate_keys: bool = True,
    ) -> None:
        self.valid_maps = valid_maps
        self.valid_best_of = valid_best_of
        self.drop_invalid_best_of = drop_invalid_best_of
        self.align_teams = align_teams
        self.drop_placeholder_teams = drop_placeholder_teams
        self.deduplicate_keys = deduplicate_keys

    def _resolve_valid_maps(self) -> tuple[str, ...]:
        return tuple(self.valid_maps) if self.valid_maps is not None else VALID_MAPS

    def _resolve_valid_best_of(self) -> tuple[int, ...]:
        return tuple(self.valid_best_of) if self.valid_best_of is not None else VALID_BEST_OF

    def normalize_text_and_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse dates and clean whitespace across team, best_of, and veto columns."""
        out = TextAndTypeNormalizer.parse_dates(df, column="date", drop_invalid=True)
        return TextAndTypeNormalizer.normalize_whitespace(out, ["team_1", "team_2", "best_of", *PICKS_VETO_COLS])

    def remove_placeholder_teams(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove sentinel team names and rows with identical teams."""
        out = TextAndTypeNormalizer.replace_sentinels(df, ["team_1", "team_2"])
        if {"team_1", "team_2"}.issubset(out.columns):
            valid = out["team_1"].notna() & out["team_2"].notna() & (out["team_1"] != out["team_2"])
            out = out.loc[valid].reset_index(drop=True)
        return out

    def clean_best_of(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse noisy best_of values into nullable Int64 and optionally drop invalid rows."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if "best_of" not in out.columns:
            return out
        out["best_of"] = TextAndTypeNormalizer.parse_best_of_series(out["best_of"], self._resolve_valid_best_of())
        if self.drop_invalid_best_of:
            out = out.loc[out["best_of"].notna()].reset_index(drop=True)
        return out

    def sanitize_veto_maps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replace '0.0', 'left)', team names, and other invalid veto tokens with np.nan."""
        return TextAndTypeNormalizer.sanitize_map_columns(df, PICKS_VETO_COLS, self._resolve_valid_maps())

    def align_inverted_teams(self, df: pd.DataFrame) -> pd.DataFrame:
        """Swap team_1/team_2 and t1_*/t2_* veto columns where inverted_teams == 1."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if "inverted_teams" not in out.columns:
            return out
        inv_mask = pd.to_numeric(out["inverted_teams"], errors="coerce") == 1
        if not inv_mask.any():
            return out

        swap_pairs: list[tuple[str, str]] = [
            ("team_1", "team_2"),
            ("t1_picked_1", "t2_picked_1"),
            *zip(PICKS_BAN_T1_COLS, PICKS_BAN_T2_COLS),
        ]
        for col_a, col_b in swap_pairs:
            if col_a in out.columns and col_b in out.columns:
                vals_a = out.loc[inv_mask, col_a].copy()
                vals_b = out.loc[inv_mask, col_b].copy()
                out.loc[inv_mask, col_a] = vals_b
                out.loc[inv_mask, col_b] = vals_a

        out.loc[inv_mask, "inverted_teams"] = 0
        return out

    def deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deduplicate veto records by match_id."""
        return TextAndTypeNormalizer.deduplicate(df, ["match_id"])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Execute all configured cleaning steps for picks.csv."""
        out = self.normalize_text_and_dates(X)
        if self.drop_placeholder_teams:
            out = self.remove_placeholder_teams(out)
        out = self.clean_best_of(out)
        out = self.sanitize_veto_maps(out)
        if self.align_teams:
            out = self.align_inverted_teams(out)
        if self.deduplicate_keys:
            out = self.deduplicate(out)
        return out


class EconomyCleaner(BaseDataTransformer):
    """Cleaner with decoupled steps for economy.csv."""

    def __init__(
        self,
        valid_maps: Sequence[str] | None = None,
        valid_best_of: Sequence[int] | None = None,
        drop_invalid_maps: bool = True,
        drop_invalid_best_of: bool = False,
        drop_placeholder_teams: bool = True,
        max_equipment: float = MAX_TEAM_EQUIPMENT,
        pistol_zero_strategy: Literal["median", "nan", "keep"] = "median",
        deduplicate_keys: bool = True,
    ) -> None:
        self.valid_maps = valid_maps
        self.valid_best_of = valid_best_of
        self.drop_invalid_maps = drop_invalid_maps
        self.drop_invalid_best_of = drop_invalid_best_of
        self.drop_placeholder_teams = drop_placeholder_teams
        self.max_equipment = max_equipment
        self.pistol_zero_strategy = pistol_zero_strategy
        self.deduplicate_keys = deduplicate_keys

    def _resolve_valid_maps(self) -> tuple[str, ...]:
        return tuple(self.valid_maps) if self.valid_maps is not None else VALID_MAPS

    def _resolve_valid_best_of(self) -> tuple[int, ...]:
        return tuple(self.valid_best_of) if self.valid_best_of is not None else VALID_BEST_OF

    def normalize_text_and_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse dates and normalize whitespace/casing on team, map, and side columns."""
        out = TextAndTypeNormalizer.parse_dates(df, column="date", drop_invalid=True)
        out = TextAndTypeNormalizer.normalize_whitespace(out, ["team_1", "team_2", "_map", "t1_start", "t2_start"])
        for col in ("t1_start", "t2_start"):
            if col in out.columns:
                mask = out[col].notna()
                cleaned = pd.Series(np.nan, index=out.index, dtype=object)
                if mask.any():
                    cleaned.loc[mask] = out.loc[mask, col].astype(str).str.lower()
                out[col] = cleaned
        return out

    def remove_placeholder_teams(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove sentinel team names such as 'TBA' and identical-team rows."""
        out = TextAndTypeNormalizer.replace_sentinels(df, ["team_1", "team_2"])
        if {"team_1", "team_2"}.issubset(out.columns):
            valid = out["team_1"].notna() & out["team_2"].notna() & (out["team_1"] != out["team_2"])
            out = out.loc[valid].reset_index(drop=True)
        return out

    def clean_best_of(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse noisy best_of values into nullable Int64."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if "best_of" not in out.columns:
            return out
        out["best_of"] = TextAndTypeNormalizer.parse_best_of_series(out["best_of"], self._resolve_valid_best_of())
        if self.drop_invalid_best_of:
            out = out.loc[out["best_of"].notna()].reset_index(drop=True)
        return out

    def filter_valid_maps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sanitize map names and optionally drop walkover ('Default') rows."""
        out = TextAndTypeNormalizer.sanitize_map_columns(df, ["_map"], self._resolve_valid_maps())
        if self.drop_invalid_maps and "_map" in out.columns:
            out = out.loc[out["_map"].notna()].reset_index(drop=True)
        return out

    def validate_starting_sides(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure starting sides are valid complementary 'ct'/'t' tokens."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if not {"t1_start", "t2_start"}.issubset(out.columns):
            return out
        valid = (
            out["t1_start"].isin(["ct", "t"])
            & out["t2_start"].isin(["ct", "t"])
            & (out["t1_start"] != out["t2_start"])
        )
        return out.loc[valid].reset_index(drop=True)

    def sanitize_round_winners(self, df: pd.DataFrame) -> pd.DataFrame:
        """Restrict round winner flags to {1.0, 2.0} and mask equipment on unplayed rounds."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        for r in ECONOMY_ROUNDS:
            w_col = f"{r}_winner"
            if w_col not in out.columns:
                continue
            vals = pd.to_numeric(out[w_col], errors="coerce").astype(float)
            vals = vals.where(vals.isin([1.0, 2.0]), np.nan)
            out[w_col] = vals
            unplayed = vals.isna()
            if unplayed.any():
                for suffix in ("t1", "t2"):
                    eq_col = f"{r}_{suffix}"
                    if eq_col in out.columns:
                        eq_vals = pd.to_numeric(out[eq_col], errors="coerce").astype(float)
                        eq_vals.loc[unplayed] = np.nan
                        out[eq_col] = eq_vals
        return out

    def sanitize_round_equipment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clip scraper overflow values, drop negative equipment, and repair 0-value pistols."""
        if self.pistol_zero_strategy not in ("median", "nan", "keep"):
            raise ValueError(
                f"Invalid pistol_zero_strategy '{self.pistol_zero_strategy}'. Expected 'median', 'nan', or 'keep'."
            )
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        eq_cols = [col for col in (*ECONOMY_T1_COLS, *ECONOMY_T2_COLS) if col in out.columns]
        if not eq_cols:
            return out

        eq_matrix = out[eq_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        eq_matrix = np.where(eq_matrix < 0, np.nan, eq_matrix)
        if self.max_equipment is not None:
            eq_matrix = np.where(np.isfinite(eq_matrix), np.minimum(eq_matrix, self.max_equipment), np.nan)
        out[eq_cols] = eq_matrix

        if self.pistol_zero_strategy != "keep":
            replacement = DEFAULT_PISTOL_EQUIPMENT if self.pistol_zero_strategy == "median" else np.nan
            for r in (1, 16):
                w_col = f"{r}_winner"
                played = (
                    pd.to_numeric(out[w_col], errors="coerce").isin([1.0, 2.0])
                    if w_col in out.columns
                    else pd.Series(True, index=out.index)
                )
                for suffix in ("t1", "t2"):
                    col = f"{r}_{suffix}"
                    if col in out.columns:
                        zero_pistol = played & (out[col] == 0.0)
                        if zero_pistol.any():
                            out.loc[zero_pistol, col] = replacement
        return out

    def deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deduplicate map economy rows by (match_id, _map)."""
        return TextAndTypeNormalizer.deduplicate(df, ["match_id", "_map"])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Execute all configured cleaning steps for economy.csv."""
        out = self.normalize_text_and_dates(X)
        if self.drop_placeholder_teams:
            out = self.remove_placeholder_teams(out)
        out = self.clean_best_of(out)
        out = self.filter_valid_maps(out)
        out = self.validate_starting_sides(out)
        out = self.sanitize_round_winners(out)
        out = self.sanitize_round_equipment(out)
        if self.deduplicate_keys:
            out = self.deduplicate(out)
        return out


class PlayersCleaner(BaseDataTransformer):
    """Cleaner with decoupled steps for players.csv."""

    def __init__(
        self,
        valid_maps: Sequence[str] | None = None,
        valid_best_of: Sequence[int] | None = None,
        drop_invalid_entities: bool = True,
        drop_forfeit_matches: bool = True,
        require_complete_roster: bool = False,
        expected_roster_size: int = 5,
        deduplicate_keys: bool = True,
    ) -> None:
        self.valid_maps = valid_maps
        self.valid_best_of = valid_best_of
        self.drop_invalid_entities = drop_invalid_entities
        self.drop_forfeit_matches = drop_forfeit_matches
        self.require_complete_roster = require_complete_roster
        self.expected_roster_size = expected_roster_size
        self.deduplicate_keys = deduplicate_keys

    def _resolve_valid_maps(self) -> tuple[str, ...]:
        return tuple(self.valid_maps) if self.valid_maps is not None else VALID_MAPS

    def _resolve_valid_best_of(self) -> tuple[int, ...]:
        return tuple(self.valid_best_of) if self.valid_best_of is not None else VALID_BEST_OF

    def normalize_text_and_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse dates and clean whitespace across identity, event, and map columns."""
        out = TextAndTypeNormalizer.parse_dates(df, column="date", drop_invalid=True)
        text_cols = ["player_name", "team", "opponent", "country", "event_name", "map_1", "map_2", "map_3"]
        return TextAndTypeNormalizer.normalize_whitespace(out, text_cols)

    def remove_invalid_entities(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove sentinel names ('TBA', 'Unknown', 'Default', null) and self-play rows."""
        out = TextAndTypeNormalizer.replace_sentinels(df, ["player_name", "team", "opponent"])
        mask = pd.Series(True, index=out.index)
        for col in ("player_id", "player_name", "team", "opponent"):
            if col in out.columns:
                mask &= out[col].notna()
        if {"team", "opponent"}.issubset(out.columns):
            mask &= out["team"] != out["opponent"]
        return out.loc[mask].reset_index(drop=True)

    def clean_best_of(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse best_of into nullable Int64."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if "best_of" in out.columns:
            out["best_of"] = TextAndTypeNormalizer.parse_best_of_series(out["best_of"], self._resolve_valid_best_of())
        return out

    def sanitize_map_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate map_1..map_3 against active map pool and optionally drop forfeits."""
        out = TextAndTypeNormalizer.sanitize_map_columns(df, ["map_1", "map_2", "map_3"], self._resolve_valid_maps())
        if self.drop_forfeit_matches and "map_1" in out.columns:
            out = out.loc[out["map_1"].notna()].reset_index(drop=True)
        return out

    def clear_unplayed_map_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure m2_* and m3_* stats are np.nan whenever map_2 or map_3 is unplayed."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        for map_col, prefix in (("map_2", "m2_"), ("map_3", "m3_")):
            if map_col not in out.columns:
                continue
            unplayed = out[map_col].isna()
            if unplayed.any():
                target_cols = [col for col in out.columns if col.startswith(prefix)]
                if target_cols:
                    out.loc[unplayed, target_cols] = np.nan
        return out

    def sanitize_metric_bounds(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enforce [0, 100] on KAST, non-negativity on count/rate stats, and hs <= kills."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        non_neg_roots = ("kills", "assists", "deaths", "hs", "flash_assists", "adr", "rating")

        for col in out.columns:
            if "kast" in col:
                vals = pd.to_numeric(out[col], errors="coerce").astype(float)
                out[col] = vals.clip(lower=0.0, upper=100.0)
            elif "diff" not in col and any(
                col == root or col.endswith(f"_{root}") or col.startswith(f"{root}_") for root in non_neg_roots
            ):
                vals = pd.to_numeric(out[col], errors="coerce").astype(float)
                out[col] = vals.where(vals >= 0.0, np.nan)

        for hs_col, kills_col in (("hs", "kills"), ("m1_hs", "m1_kills"), ("m2_hs", "m2_kills"), ("m3_hs", "m3_kills")):
            if {hs_col, kills_col}.issubset(out.columns):
                invalid = out[hs_col].notna() & out[kills_col].notna() & (out[hs_col] > out[kills_col])
                if invalid.any():
                    out.loc[invalid, hs_col] = out.loc[invalid, kills_col]

        return out

    def filter_complete_rosters(
        self,
        df: pd.DataFrame,
        expected_size: int | None = None,
    ) -> pd.DataFrame:
        """Keep only (match_id, team) entries with exact expected unique player count."""
        out = TextAndTypeNormalizer.ensure_dataframe(df)
        if not {"match_id", "team", "player_id"}.issubset(out.columns):
            return out
        target = self.expected_roster_size if expected_size is None else expected_size
        counts = out.groupby(["match_id", "team"])["player_id"].transform("nunique")
        return out.loc[counts == target].reset_index(drop=True)

    def deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Deduplicate player match rows by (match_id, player_id)."""
        return TextAndTypeNormalizer.deduplicate(df, ["match_id", "player_id"])

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Execute all configured cleaning steps for players.csv."""
        out = self.normalize_text_and_dates(X)
        if self.drop_invalid_entities:
            out = self.remove_invalid_entities(out)
        out = self.clean_best_of(out)
        out = self.sanitize_map_columns(out)
        out = self.clear_unplayed_map_metrics(out)
        out = self.sanitize_metric_bounds(out)
        if self.deduplicate_keys:
            out = self.deduplicate(out)
        if self.require_complete_roster:
            out = self.filter_complete_rosters(out)
        return out
