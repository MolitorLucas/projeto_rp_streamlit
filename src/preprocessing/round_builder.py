"""Leakage-free round-level dataset construction and shared feature enrichment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import TextAndTypeNormalizer
from .constants import ECONOMY_ROUNDS, ECONOMY_T1_COLS, ECONOMY_T2_COLS, ECONOMY_WINNER_COLS

ROUND_METADATA_COLS: tuple[str, ...] = ("match_id", "date", "event_id", "ref_team", "opp_team")
ROUND_TARGET_COL: str = "ref_round_win"

CONTEXT_FEATURE_COLS: tuple[str, ...] = (
    "round_num",
    "half",
    "is_pistol_round",
    "ref_is_ct",
    "_map",
    "best_of",
    "map_origin",
)

PREMATCH_RANK_FEATURE_COLS: tuple[str, ...] = (
    "ref_rank",
    "opp_rank",
    "log_rank_ratio",
)

HISTORY_FEATURE_COLS: tuple[str, ...] = (
    "ref_score_before",
    "opp_score_before",
    "score_diff_before",
    "ref_win_streak",
    "ref_loss_streak",
    "opp_loss_streak",
    "ref_won_half_pistol",
    "prev_round_won_by_ref",
    "ref_prev_equip",
    "opp_prev_equip",
    "prev_equip_diff",
)

CURRENT_EQUIP_FEATURE_COLS: tuple[str, ...] = (
    "ref_equip",
    "opp_equip",
    "equip_diff",
    "equip_ratio",
    "ref_buy_tier",
    "opp_buy_tier",
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "context": CONTEXT_FEATURE_COLS,
    "prematch_rank": PREMATCH_RANK_FEATURE_COLS,
    "history": HISTORY_FEATURE_COLS,
    "current_equip": CURRENT_EQUIP_FEATURE_COLS,
}

ALL_ROUND_FEATURE_COLS: tuple[str, ...] = (
    *CONTEXT_FEATURE_COLS,
    *PREMATCH_RANK_FEATURE_COLS,
    *HISTORY_FEATURE_COLS,
    *CURRENT_EQUIP_FEATURE_COLS,
)


def classify_buy_tier(equip_values: np.ndarray | pd.Series) -> np.ndarray:
    """Map team equipment value to canonical CS:GO buy tier labels."""
    vals = np.asarray(equip_values, dtype=float)
    return np.select(
        [
            vals <= 5000.0,
            (vals > 5000.0) & (vals <= 10000.0),
            (vals > 10000.0) & (vals <= 20000.0),
            vals > 20000.0,
        ],
        ["eco", "semi_eco", "force_buy", "full_buy"],
        default="eco",
    )


def enrich_round_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived pre-round features consistently for training and inference."""
    out = TextAndTypeNormalizer.ensure_dataframe(df)

    round_num = pd.to_numeric(out["round_num"], errors="coerce").to_numpy(dtype=int)
    ref_rank = pd.to_numeric(out["ref_rank"], errors="coerce").to_numpy(dtype=float)
    opp_rank = pd.to_numeric(out["opp_rank"], errors="coerce").to_numpy(dtype=float)
    ref_score = pd.to_numeric(out["ref_score_before"], errors="coerce").to_numpy(dtype=float)
    opp_score = pd.to_numeric(out["opp_score_before"], errors="coerce").to_numpy(dtype=float)
    ref_prev_eq = pd.to_numeric(out["ref_prev_equip"], errors="coerce").to_numpy(dtype=float)
    opp_prev_eq = pd.to_numeric(out["opp_prev_equip"], errors="coerce").to_numpy(dtype=float)
    ref_eq = pd.to_numeric(out["ref_equip"], errors="coerce").to_numpy(dtype=float)
    opp_eq = pd.to_numeric(out["opp_equip"], errors="coerce").to_numpy(dtype=float)

    valid_ranks = (ref_rank > 0.0) & (opp_rank > 0.0)
    safe_opp = np.where(valid_ranks, opp_rank, 1.0)
    safe_ref = np.where(valid_ranks, ref_rank, 1.0)

    out["half"] = np.where(round_num <= 15, 1, 2)
    out["is_pistol_round"] = np.isin(round_num, [1, 16]).astype(int)
    out["log_rank_ratio"] = np.where(valid_ranks, np.log10(safe_opp / safe_ref), 0.0)
    out["score_diff_before"] = ref_score - opp_score
    out["prev_equip_diff"] = ref_prev_eq - opp_prev_eq
    out["equip_diff"] = ref_eq - opp_eq
    out["equip_ratio"] = (np.maximum(ref_eq, 0.0) + 500.0) / (np.maximum(opp_eq, 0.0) + 500.0)
    out["ref_buy_tier"] = classify_buy_tier(ref_eq)
    out["opp_buy_tier"] = classify_buy_tier(opp_eq)
    return out


class RoundDatasetBuilder:
    """Transform cleaned map-level DataFrames into leakage-free round-level instances."""

    def __init__(
        self,
        require_complete_maps: bool = True,
        random_state: int = 42,
    ) -> None:
        self.require_complete_maps = require_complete_maps
        self.random_state = random_state

    def _assign_reference_mask(self, match_ids: np.ndarray) -> np.ndarray:
        """Deterministically assign 50% of matches to team_1 as reference team."""
        unique_ids = np.sort(np.unique(match_ids))
        rng = np.random.default_rng(self.random_state)
        ref_t1_flags = np.zeros(len(unique_ids), dtype=bool)
        ref_t1_flags[: len(unique_ids) // 2] = True
        if len(unique_ids) % 2 == 1:
            ref_t1_flags[-1] = bool(rng.integers(0, 2))
        rng.shuffle(ref_t1_flags)
        lookup = dict(zip(unique_ids.tolist(), ref_t1_flags.tolist()))
        return np.array([lookup[mid] for mid in match_ids.tolist()], dtype=bool)

    def _resolve_map_origins(
        self,
        merged: pd.DataFrame,
        picks_df: pd.DataFrame | None,
    ) -> tuple[np.ndarray, np.ndarray, pd.Series]:
        """Resolve veto origin for team_1/team_2 and impute missing best_of from picks."""
        n = len(merged)
        t1_origin = np.full(n, "unknown", dtype=object)
        t2_origin = np.full(n, "unknown", dtype=object)
        best_of_series = pd.to_numeric(merged["best_of"], errors="coerce")

        if picks_df is None or len(picks_df) == 0:
            return t1_origin, t2_origin, best_of_series.fillna(3).astype(int)

        pick_cols = ["match_id", "team_1", "t1_picked_1", "t2_picked_1", "left_over", "best_of"]
        available = [col for col in pick_cols if col in picks_df.columns]
        pck_sub = picks_df[available].drop_duplicates(subset=["match_id"]).rename(
            columns={"team_1": "_picks_t1", "best_of": "_picks_best_of"}
        )
        joined = merged[["match_id", "team_1", "_map"]].merge(pck_sub, on="match_id", how="left")

        if "_picks_best_of" in joined.columns:
            best_of_series = best_of_series.fillna(pd.to_numeric(joined["_picks_best_of"], errors="coerce"))

        if {"_picks_t1", "t1_picked_1", "t2_picked_1", "left_over"}.issubset(joined.columns):
            same_order = joined["team_1"] == joined["_picks_t1"]
            t1_pick = np.where(same_order, joined["t1_picked_1"], joined["t2_picked_1"])
            t2_pick = np.where(same_order, joined["t2_picked_1"], joined["t1_picked_1"])
            maps_arr = joined["_map"].to_numpy()
            decider_arr = joined["left_over"].to_numpy()

            is_t1 = pd.notna(maps_arr) & (maps_arr == t1_pick)
            is_t2 = pd.notna(maps_arr) & (maps_arr == t2_pick)
            is_dec = pd.notna(maps_arr) & (maps_arr == decider_arr)

            t1_origin = np.select([is_t1, is_t2, is_dec], ["ref_pick", "opp_pick", "decider"], default="unknown")
            t2_origin = np.select([is_t2, is_t1, is_dec], ["ref_pick", "opp_pick", "decider"], default="unknown")

        return t1_origin, t2_origin, best_of_series.fillna(3).astype(int)

    def build(
        self,
        economy_df: pd.DataFrame,
        results_df: pd.DataFrame,
        picks_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Build chronological round-level DataFrame strictly from pre-round information."""
        res_prematch = results_df[["match_id", "_map", "rank_1", "rank_2"]].drop_duplicates(
            subset=["match_id", "_map"]
        )
        merged = economy_df.merge(res_prematch, on=["match_id", "_map"], how="inner").reset_index(drop=True)

        w_mat = merged[list(ECONOMY_WINNER_COLS)].to_numpy(dtype=float)
        eq1_mat = merged[list(ECONOMY_T1_COLS)].to_numpy(dtype=float)
        eq2_mat = merged[list(ECONOMY_T2_COLS)].to_numpy(dtype=float)

        if self.require_complete_maps:
            t1_wins_total = np.sum(w_mat == 1.0, axis=1)
            t2_wins_total = np.sum(w_mat == 2.0, axis=1)
            complete_mask = (np.maximum(t1_wins_total, t2_wins_total) == 16) | (
                (t1_wins_total == 15) & (t2_wins_total == 15)
            )
            merged = merged.loc[complete_mask].reset_index(drop=True)
            w_mat = w_mat[complete_mask]
            eq1_mat = eq1_mat[complete_mask]
            eq2_mat = eq2_mat[complete_mask]

        n_maps = len(merged)
        n_rounds = len(ECONOMY_ROUNDS)

        t1_origin, t2_origin, best_of_clean = self._resolve_map_origins(merged, picks_df)

        t1_score_before = np.zeros((n_maps, n_rounds), dtype=int)
        t2_score_before = np.zeros((n_maps, n_rounds), dtype=int)
        t1_win_streak = np.zeros((n_maps, n_rounds), dtype=int)
        t2_win_streak = np.zeros((n_maps, n_rounds), dtype=int)
        t1_won_half_pistol = np.full((n_maps, n_rounds), -1, dtype=int)
        prev_won_t1 = np.full((n_maps, n_rounds), -1, dtype=int)
        prev_eq_t1 = np.zeros((n_maps, n_rounds), dtype=float)
        prev_eq_t2 = np.zeros((n_maps, n_rounds), dtype=float)

        c1 = np.cumsum((w_mat == 1.0).astype(int), axis=1)
        c2 = np.cumsum((w_mat == 2.0).astype(int), axis=1)
        t1_score_before[:, 1:] = c1[:, :-1]
        t2_score_before[:, 1:] = c2[:, :-1]

        s1 = np.zeros(n_maps, dtype=int)
        s2 = np.zeros(n_maps, dtype=int)
        pistol_h1_t1 = (w_mat[:, 0] == 1.0).astype(int)
        pistol_h2_t1 = (w_mat[:, 15] == 1.0).astype(int)

        for j in range(n_rounds):
            if j in (0, 15):
                s1 = np.zeros(n_maps, dtype=int)
                s2 = np.zeros(n_maps, dtype=int)
            t1_win_streak[:, j] = s1
            t2_win_streak[:, j] = s2

            if 1 <= j <= 14:
                t1_won_half_pistol[:, j] = pistol_h1_t1
                prev_won_t1[:, j] = (w_mat[:, j - 1] == 1.0).astype(int)
                prev_eq_t1[:, j] = np.nan_to_num(eq1_mat[:, j - 1], nan=0.0)
                prev_eq_t2[:, j] = np.nan_to_num(eq2_mat[:, j - 1], nan=0.0)
            elif 16 <= j <= 29:
                t1_won_half_pistol[:, j] = pistol_h2_t1
                prev_won_t1[:, j] = (w_mat[:, j - 1] == 1.0).astype(int)
                prev_eq_t1[:, j] = np.nan_to_num(eq1_mat[:, j - 1], nan=0.0)
                prev_eq_t2[:, j] = np.nan_to_num(eq2_mat[:, j - 1], nan=0.0)

            won1 = w_mat[:, j] == 1.0
            won2 = w_mat[:, j] == 2.0
            s1 = np.where(won1, s1 + 1, 0)
            s2 = np.where(won2, s2 + 1, 0)

        rounds_grid = np.broadcast_to(np.asarray(ECONOMY_ROUNDS, dtype=int)[None, :], (n_maps, n_rounds))
        t1_starts_ct = (merged["t1_start"] == "ct").to_numpy()[:, None]
        t1_is_ct_mat = np.where(rounds_grid <= 15, t1_starts_ct, ~t1_starts_ct).astype(int)

        valid_rounds = np.isin(w_mat, [1.0, 2.0]) & np.isfinite(eq1_mat) & np.isfinite(eq2_mat)
        map_idx, round_idx = np.nonzero(valid_rounds)

        ref_is_t1_map = self._assign_reference_mask(merged["match_id"].to_numpy())
        ref_is_t1 = ref_is_t1_map[map_idx]

        t1_names = merged["team_1"].to_numpy()[map_idx]
        t2_names = merged["team_2"].to_numpy()[map_idx]
        r1_arr = merged["rank_1"].to_numpy(dtype=float)[map_idx]
        r2_arr = merged["rank_2"].to_numpy(dtype=float)[map_idx]

        sb1 = t1_score_before[map_idx, round_idx]
        sb2 = t2_score_before[map_idx, round_idx]
        ws1 = t1_win_streak[map_idx, round_idx]
        ws2 = t2_win_streak[map_idx, round_idx]
        hp1 = t1_won_half_pistol[map_idx, round_idx]
        pw1 = prev_won_t1[map_idx, round_idx]
        pe1 = prev_eq_t1[map_idx, round_idx]
        pe2 = prev_eq_t2[map_idx, round_idx]
        ce1 = eq1_mat[map_idx, round_idx]
        ce2 = eq2_mat[map_idx, round_idx]
        ct1 = t1_is_ct_mat[map_idx, round_idx]
        win_flat = w_mat[map_idx, round_idx]

        orig1 = t1_origin[map_idx]
        orig2 = t2_origin[map_idx]

        hp_ref = np.where(hp1 == -1, -1, np.where(ref_is_t1, hp1, 1 - hp1))
        pw_ref = np.where(pw1 == -1, -1, np.where(ref_is_t1, pw1, 1 - pw1))
        ref_win = np.where(ref_is_t1, win_flat == 1.0, win_flat == 2.0).astype(int)

        raw_rounds = pd.DataFrame(
            {
                "match_id": merged["match_id"].to_numpy()[map_idx],
                "date": pd.to_datetime(merged["date"]).to_numpy()[map_idx],
                "event_id": merged["event_id"].to_numpy()[map_idx],
                "ref_team": np.where(ref_is_t1, t1_names, t2_names),
                "opp_team": np.where(ref_is_t1, t2_names, t1_names),
                "round_num": (round_idx + 1).astype(int),
                "ref_is_ct": np.where(ref_is_t1, ct1, 1 - ct1).astype(int),
                "_map": merged["_map"].to_numpy()[map_idx],
                "best_of": best_of_clean.to_numpy(dtype=int)[map_idx],
                "map_origin": np.where(ref_is_t1, orig1, orig2),
                "ref_rank": np.where(ref_is_t1, r1_arr, r2_arr),
                "opp_rank": np.where(ref_is_t1, r2_arr, r1_arr),
                "ref_score_before": np.where(ref_is_t1, sb1, sb2),
                "opp_score_before": np.where(ref_is_t1, sb2, sb1),
                "ref_win_streak": np.where(ref_is_t1, ws1, ws2),
                "ref_loss_streak": np.where(ref_is_t1, ws2, ws1),
                "opp_loss_streak": np.where(ref_is_t1, ws1, ws2),
                "ref_won_half_pistol": hp_ref,
                "prev_round_won_by_ref": pw_ref,
                "ref_prev_equip": np.where(ref_is_t1, pe1, pe2),
                "opp_prev_equip": np.where(ref_is_t1, pe2, pe1),
                "ref_equip": np.where(ref_is_t1, ce1, ce2),
                "opp_equip": np.where(ref_is_t1, ce2, ce1),
                ROUND_TARGET_COL: ref_win,
            }
        )

        enriched = enrich_round_features(raw_rounds)
        ordered_cols = [*ROUND_METADATA_COLS, *ALL_ROUND_FEATURE_COLS, ROUND_TARGET_COL]
        return (
            enriched[ordered_cols]
            .sort_values(["date", "match_id", "_map", "round_num"])
            .reset_index(drop=True)
        )
