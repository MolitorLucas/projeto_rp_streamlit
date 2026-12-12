"""High-level orchestration pipeline for CS:GO data cleaning and dataset assembly."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from .cleaners import EconomyCleaner, PicksCleaner, PlayersCleaner, ResultsCleaner
from .preprocessors import (
    EconomyPreprocessor,
    PicksPreprocessor,
    PlayersPreprocessor,
    ResultsPreprocessor,
)
from .round_builder import RoundDatasetBuilder


class CSGOPreprocessingPipeline:
    """Composable orchestrator combining decoupled cleaners and preprocessors."""

    DATASET_FILES: dict[str, str] = {
        "results": "results.csv",
        "picks": "picks.csv",
        "economy": "economy.csv",
        "players": "players.csv",
    }

    def __init__(
        self,
        results_cleaner: ResultsCleaner | None = None,
        picks_cleaner: PicksCleaner | None = None,
        economy_cleaner: EconomyCleaner | None = None,
        players_cleaner: PlayersCleaner | None = None,
        results_preprocessor: ResultsPreprocessor | None = None,
        picks_preprocessor: PicksPreprocessor | None = None,
        economy_preprocessor: EconomyPreprocessor | None = None,
        players_preprocessor: PlayersPreprocessor | None = None,
    ) -> None:
        self.results_cleaner = results_cleaner or ResultsCleaner()
        self.picks_cleaner = picks_cleaner or PicksCleaner()
        self.economy_cleaner = economy_cleaner or EconomyCleaner()
        self.players_cleaner = players_cleaner or PlayersCleaner()

        self.results_preprocessor = results_preprocessor or ResultsPreprocessor()
        self.picks_preprocessor = picks_preprocessor or PicksPreprocessor()
        self.economy_preprocessor = economy_preprocessor or EconomyPreprocessor()
        self.players_preprocessor = players_preprocessor or PlayersPreprocessor()

    def load_raw(self, data_dir: str | Path) -> dict[str, pd.DataFrame]:
        """Load raw CSV datasets from a directory path."""
        base_dir = Path(data_dir)
        return {
            name: pd.read_csv(base_dir / filename, low_memory=False)
            for name, filename in self.DATASET_FILES.items()
        }

    def clean_results(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean raw results.csv DataFrame."""
        return self.results_cleaner.clean(df)

    def clean_picks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean raw picks.csv DataFrame."""
        return self.picks_cleaner.clean(df)

    def clean_economy(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean raw economy.csv DataFrame."""
        return self.economy_cleaner.clean(df)

    def clean_players(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean raw players.csv DataFrame."""
        return self.players_cleaner.clean(df)

    def clean_all(self, raw_datasets: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """Clean all provided datasets using their corresponding cleaners."""
        dispatch = {
            "results": self.clean_results,
            "picks": self.clean_picks,
            "economy": self.clean_economy,
            "players": self.clean_players,
        }
        return {
            name: dispatch[name](df)
            for name, df in raw_datasets.items()
            if name in dispatch
        }

    def load_and_clean(self, data_dir: str | Path) -> dict[str, pd.DataFrame]:
        """Load raw CSV files and return cleaned DataFrames."""
        return self.clean_all(self.load_raw(data_dir))

    @staticmethod
    def quality_report(
        raw_datasets: Mapping[str, pd.DataFrame],
        clean_datasets: Mapping[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Build a concise comparison table of row counts and null rates before vs after cleaning."""
        rows: list[dict[str, object]] = []
        for name, raw_df in raw_datasets.items():
            if name not in clean_datasets:
                continue
            clean_df = clean_datasets[name]
            n_raw = len(raw_df)
            n_clean = len(clean_df)
            removed = n_raw - n_clean
            raw_null_pct = float(raw_df.isna().sum().sum() / raw_df.size * 100) if raw_df.size else 0.0
            clean_null_pct = float(clean_df.isna().sum().sum() / clean_df.size * 100) if clean_df.size else 0.0
            rows.append(
                {
                    "dataset": name,
                    "raw_rows": n_raw,
                    "clean_rows": n_clean,
                    "removed_rows": removed,
                    "removed_pct": round(removed / n_raw * 100, 2) if n_raw else 0.0,
                    "raw_null_pct": round(raw_null_pct, 2),
                    "clean_null_pct": round(clean_null_pct, 2),
                }
            )
        return pd.DataFrame(rows)

    def build_match_dataset(
        self,
        results_df: pd.DataFrame,
        players_df: pd.DataFrame | None = None,
        economy_df: pd.DataFrame | None = None,
        picks_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Assemble a match-level dataset joining series outcomes, player aggregates, economy, and veto counts."""
        res_feat = self.results_preprocessor.transform(results_df)
        keep_cols = [
            col
            for col in (
                "match_id",
                "date",
                "event_id",
                "team_1",
                "team_2",
                "rank_1",
                "rank_2",
                "map_wins_1",
                "map_wins_2",
                "match_winner",
                "rank_diff",
                "log_rank_ratio",
                "t1_is_higher_ranked",
                "t1_match_win",
            )
            if col in res_feat.columns
        ]
        match_df = res_feat[keep_cols].sort_values("match_id").drop_duplicates(subset=["match_id"]).reset_index(drop=True)

        if players_df is not None:
            players_prep = self.players_preprocessor.fit_transform(players_df)
            team_stats = PlayersPreprocessor.aggregate_to_team_match(players_prep, min_players=5)
            stat_cols = [c for c in team_stats.columns if c not in ("match_id", "team", "player_count")]

            t1_stats = team_stats.rename(columns={"team": "team_1", **{c: f"{c}_t1" for c in stat_cols}}).drop(columns=["player_count"])
            t2_stats = team_stats.rename(columns={"team": "team_2", **{c: f"{c}_t2" for c in stat_cols}}).drop(columns=["player_count"])

            match_df = match_df.merge(t1_stats, on=["match_id", "team_1"], how="inner")
            match_df = match_df.merge(t2_stats, on=["match_id", "team_2"], how="inner")

            for c in stat_cols:
                match_df[f"diff_{c}"] = match_df[f"{c}_t1"] - match_df[f"{c}_t2"]

        if economy_df is not None:
            econ_feat = self.economy_preprocessor.transform(economy_df)
            econ_match = EconomyPreprocessor.aggregate_to_match(econ_feat)
            match_df = match_df.merge(econ_match, on="match_id", how="inner")

        if picks_df is not None:
            picks_feat = self.picks_preprocessor.transform(picks_df)
            veto_cols = [c for c in ("match_id", "best_of", "t1_bans_count", "t2_bans_count", "picks_count", "has_decider") if c in picks_feat.columns]
            match_df = match_df.merge(picks_feat[veto_cols].drop_duplicates("match_id"), on="match_id", how="left")

        return match_df.reset_index(drop=True)

    def build_round_dataset(
        self,
        economy_df: pd.DataFrame,
        results_df: pd.DataFrame,
        picks_df: pd.DataFrame | None = None,
        require_complete_maps: bool = True,
        random_state: int = 42,
    ) -> pd.DataFrame:
        """Build a leakage-free round-level dataset oriented to a reference team."""
        builder = RoundDatasetBuilder(
            require_complete_maps=require_complete_maps,
            random_state=random_state,
        )
        return builder.build(economy_df=economy_df, results_df=results_df, picks_df=picks_df)
