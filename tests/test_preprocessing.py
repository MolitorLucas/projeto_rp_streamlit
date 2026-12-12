"""Unit and integration tests for src.preprocessing."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

import preprocessing as pp_direct
import src.preprocessing as pp_src
from preprocessing import (
    CSGOPreprocessingPipeline,
    DEFAULT_PISTOL_EQUIPMENT,
    ECONOMY_ROUNDS,
    EconomyCleaner,
    EconomyPreprocessor,
    MAX_TEAM_EQUIPMENT,
    PicksCleaner,
    PicksPreprocessor,
    PlayersCleaner,
    PlayersPreprocessor,
    ResultsCleaner,
    ResultsPreprocessor,
    TabularPreprocessor,
    TextAndTypeNormalizer,
)


class TestDualImportsAndSklearnClone(unittest.TestCase):
    def test_dual_import_paths_expose_same_classes(self) -> None:
        self.assertEqual(pp_direct.__all__, pp_src.__all__)
        self.assertEqual(
            pp_direct.ResultsCleaner().get_params(),
            pp_src.ResultsCleaner().get_params(),
        )
        self.assertEqual(
            pp_direct.TabularPreprocessor().get_params(),
            pp_src.TabularPreprocessor().get_params(),
        )

    def test_sklearn_clone_all_estimators(self) -> None:
        estimators = [
            ResultsCleaner(min_winning_rounds=16, drop_invalid_ranks=False),
            PicksCleaner(align_teams=False),
            EconomyCleaner(pistol_zero_strategy="nan"),
            PlayersCleaner(require_complete_roster=True, expected_roster_size=5),
            ResultsPreprocessor(add_ranks=False),
            PicksPreprocessor(add_veto_counts=True),
            EconomyPreprocessor(include_buy_tiers=False),
            PlayersPreprocessor(missing_strategy="impute", add_missing_indicators=True),
            TabularPreprocessor(scaler="robust", clip_quantiles=(0.01, 0.99)),
        ]
        for est in estimators:
            cloned = clone(est)
            self.assertEqual(est.get_params(), cloned.get_params())
            self.assertIsNot(est, cloned)


class TestTextAndTypeNormalizer(unittest.TestCase):
    def test_non_mutation_and_primitives(self) -> None:
        raw = pd.DataFrame(
            {
                "date": ["2020-03-01", "invalid-date"],
                "team": ["  FaZe   Clan ", "TBA"],
                "best_of": ["3(LAN)", "of"],
                "_map": [" Mirage ", "Default"],
            }
        )
        snapshot = raw.copy(deep=True)

        ws = TextAndTypeNormalizer.normalize_whitespace(raw, ["team", "_map"])
        self.assertEqual(ws.loc[0, "team"], "FaZe Clan")
        self.assertEqual(ws.loc[0, "_map"], "Mirage")

        sent = TextAndTypeNormalizer.replace_sentinels(ws, ["team"])
        self.assertTrue(pd.isna(sent.loc[1, "team"]))

        bo = TextAndTypeNormalizer.parse_best_of_series(raw["best_of"])
        self.assertEqual(bo.iloc[0], 3)
        self.assertTrue(pd.isna(bo.iloc[1]))

        maps = TextAndTypeNormalizer.sanitize_map_columns(raw, ["_map"])
        self.assertEqual(maps.loc[0, "_map"], "Mirage")
        self.assertTrue(pd.isna(maps.loc[1, "_map"]))

        pd.testing.assert_frame_equal(raw, snapshot)


class TestDatasetCleaners(unittest.TestCase):
    def test_results_cleaner_decoupled_and_full(self) -> None:
        raw = pd.DataFrame(
            {
                "date": ["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
                "team_1": [" Team A ", "Team A", "Team B", "TBA", "Team C"],
                "team_2": ["Team B", "Team B", "Team C", "Team D", "Team D"],
                "_map": ["Mirage", "Mirage", "Default", "Inferno", "Train"],
                "result_1": [16, 16, 16, 16, 15],
                "result_2": [10, 10, 0, 12, 15],
                "map_winner": [1, 1, 1, 1, 1],
                "starting_ct": [1, 1, 1, 2, 2],
                "ct_1": [9, 9, 10, 8, 8],
                "t_1": [7, 7, 6, 8, 7],
                "ct_2": [5, 5, 0, 6, 8],
                "t_2": [5, 5, 0, 6, 7],
                "event_id": [1, 1, 2, 3, 4],
                "match_id": [100, 100, 101, 102, 103],
                "rank_1": [5, 5, 10, 20, 12],
                "rank_2": [8, 8, 12, 25, 0],
                "map_wins_1": [2, 2, 1, 2, 1],
                "map_wins_2": [0, 0, 0, 0, 1],
                "match_winner": [1, 1, 1, 1, 1],
            }
        )
        cleaner = ResultsCleaner()
        cleaned = cleaner.clean(raw)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "team_1"], "Team A")
        self.assertEqual(cleaned.loc[0, "match_id"], 100)

        only_maps = cleaner.filter_valid_maps(raw)
        self.assertEqual(len(only_maps), 4)

    def test_picks_cleaner_sanitizes_noise_and_aligns_inverted_teams(self) -> None:
        raw = pd.DataFrame(
            {
                "date": ["2020-02-01", "2020-02-02"],
                "team_1": [" TeamOne ", "TeamX"],
                "team_2": ["Recon 5", "TeamY"],
                "inverted_teams": [1, 0],
                "match_id": [200, 201],
                "event_id": [10, 11],
                "best_of": ["3(LAN)", "of"],
                "system": [123412, 123412],
                "t1_removed_1": ["Nuke", "Nuke"],
                "t1_removed_2": ["Train", "0.0"],
                "t1_removed_3": ["0.0", "0.0"],
                "t2_removed_1": ["Vertigo", "Cache"],
                "t2_removed_2": ["Overpass", "0.0"],
                "t2_removed_3": ["0.0", "0.0"],
                "t1_picked_1": ["Dust2", "0.0"],
                "t2_picked_1": ["left)", "Mirage"],
                "left_over": ["Grayhound", "Inferno"],
            }
        )
        cleaner = PicksCleaner()
        cleaned = cleaner.clean(raw)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "best_of"], 3)
        self.assertEqual(cleaned.loc[0, "inverted_teams"], 0)
        self.assertEqual(cleaned.loc[0, "team_1"], "Recon 5")
        self.assertEqual(cleaned.loc[0, "team_2"], "TeamOne")
        self.assertEqual(cleaned.loc[0, "t1_removed_1"], "Vertigo")
        self.assertEqual(cleaned.loc[0, "t2_removed_1"], "Nuke")
        self.assertTrue(pd.isna(cleaned.loc[0, "t1_picked_1"]))
        self.assertEqual(cleaned.loc[0, "t2_picked_1"], "Dust2")
        self.assertTrue(pd.isna(cleaned.loc[0, "left_over"]))

    def test_economy_cleaner_overflow_zero_pistol_and_unplayed_rounds(self) -> None:
        base = {
            "date": ["2020-02-10", "2020-02-11"],
            "match_id": [300, 301],
            "event_id": [1, 2],
            "team_1": ["Astralis", "TeamA"],
            "team_2": ["Liquid", "TBA"],
            "best_of": ["3", "o"],
            "_map": ["Mirage", "Default"],
            "t1_start": ["CT", "t"],
            "t2_start": ["T", "ct"],
        }
        for r in ECONOMY_ROUNDS:
            base[f"{r}_t1"] = [4200.0, 4200.0]
            base[f"{r}_t2"] = [4100.0, 4100.0]
            base[f"{r}_winner"] = [1.0, 1.0]
        base["1_t1"] = [0.0, 4000.0]
        base["4_t1"] = [55000.0, 22000.0]
        base["29_winner"] = [np.nan, 2.0]
        base["30_winner"] = [np.nan, np.nan]
        raw = pd.DataFrame(base)

        cleaned = EconomyCleaner(pistol_zero_strategy="median").clean(raw)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "t1_start"], "ct")
        self.assertEqual(cleaned.loc[0, "1_t1"], DEFAULT_PISTOL_EQUIPMENT)
        self.assertEqual(cleaned.loc[0, "4_t1"], MAX_TEAM_EQUIPMENT)
        self.assertTrue(pd.isna(cleaned.loc[0, "29_t1"]))
        self.assertTrue(pd.isna(cleaned.loc[0, "30_t2"]))

        cleaned_nan = EconomyCleaner(pistol_zero_strategy="nan").clean(raw)
        self.assertTrue(pd.isna(cleaned_nan.loc[0, "1_t1"]))

    def test_players_cleaner_bounds_unplayed_maps_and_rosters(self) -> None:
        rows = []
        for idx in range(6):
            is_bad = idx == 5
            rows.append(
                {
                    "date": "2020-02-15",
                    "player_name": "Unknown" if is_bad else f" Player {idx} ",
                    "team": " Team A ",
                    "opponent": " Team B ",
                    "country": "Brazil",
                    "player_id": 1000 + idx,
                    "match_id": 400,
                    "event_id": 50,
                    "event_name": " ESL  Pro ",
                    "best_of": "3",
                    "map_1": "Inferno",
                    "map_2": np.nan,
                    "map_3": np.nan,
                    "kills": 20,
                    "assists": 5,
                    "deaths": 15,
                    "hs": 25 if idx == 0 else 10,
                    "flash_assists": -1.0 if idx == 1 else 2.0,
                    "kast": 115.0 if idx == 0 else 72.0,
                    "kddiff": -4,
                    "adr": 85.0,
                    "fkdiff": -2,
                    "rating": 1.15,
                    "m2_kills": 18.0,
                    "m2_rating": 1.10,
                }
            )
        raw = pd.DataFrame(rows)
        cleaned = PlayersCleaner(require_complete_roster=True, expected_roster_size=5).clean(raw)
        self.assertEqual(len(cleaned), 5)
        self.assertEqual(cleaned.loc[0, "player_name"], "Player 0")
        self.assertEqual(cleaned.loc[0, "event_name"], "ESL Pro")
        self.assertEqual(cleaned.loc[0, "kast"], 100.0)
        self.assertEqual(cleaned.loc[0, "hs"], 20.0)
        self.assertTrue(pd.isna(cleaned.loc[1, "flash_assists"]))
        self.assertEqual(cleaned.loc[0, "kddiff"], -4)
        self.assertEqual(cleaned.loc[0, "fkdiff"], -2)
        self.assertTrue(cleaned["m2_kills"].isna().all())
        self.assertTrue(cleaned["m2_rating"].isna().all())


class TestPreprocessorsAndPipeline(unittest.TestCase):
    def test_players_and_tabular_preprocessors_zero_leakage(self) -> None:
        train_df = pd.DataFrame(
            {
                "adr": [60.0, 80.0, np.nan],
                "kast": [65.0, 75.0, 70.0],
                "flash_assists": [1.0, 3.0, np.nan],
                "kills": [20.0, 10.0, 15.0],
                "deaths": [15.0, 20.0, 15.0],
                "hs": [10.0, 5.0, 9.0],
                "rating_ct": [1.2, 0.9, 1.0],
                "rating_t": [1.0, 0.8, 0.9],
                "_map": ["Mirage", "Inferno", "Mirage"],
            },
            index=[10, 20, 30],
        )
        test_df = pd.DataFrame(
            {
                "adr": [np.nan, 200.0],
                "kast": [80.0, 82.0],
                "flash_assists": [2.0, np.nan],
                "kills": [25.0, 12.0],
                "deaths": [10.0, 12.0],
                "hs": [12.0, 6.0],
                "rating_ct": [1.4, 1.0],
                "rating_t": [1.1, 1.0],
                "_map": ["Vertigo", "Inferno"],
            },
            index=[99, 100],
        )

        pipe = Pipeline(
            steps=[
                ("players", PlayersPreprocessor(missing_strategy="impute", add_missing_indicators=True)),
                (
                    "tabular",
                    TabularPreprocessor(
                        numeric_columns=["adr", "kast", "flash_assists", "hs_pct", "kd_ratio", "adr_is_missing"],
                        categorical_columns=["_map"],
                        clip_quantiles=(0.0, 1.0),
                    ),
                ),
            ]
        )
        Xt_train = pipe.fit_transform(train_df)
        Xt_test = pipe.transform(test_df)

        self.assertEqual(list(Xt_train.index), [10, 20, 30])
        self.assertEqual(list(Xt_test.index), [99, 100])
        self.assertFalse(Xt_train.isna().any().any())
        self.assertFalse(Xt_test.isna().any().any())
        self.assertEqual(Xt_train.shape[1], Xt_test.shape[1])

    def test_picks_and_economy_preprocessors(self) -> None:
        results = pd.DataFrame(
            {
                "match_id": [1, 1, 1],
                "team_1": ["Alpha", "Alpha", "Alpha"],
                "team_2": ["Beta", "Beta", "Beta"],
                "_map": ["Mirage", "Inferno", "Nuke"],
                "result_1": [16, 10, 19],
                "result_2": [12, 16, 17],
                "ct_1": [9, 6, 8],
                "t_1": [7, 4, 7],
                "ct_2": [7, 9, 6],
                "t_2": [5, 7, 9],
                "rank_1": [4, 4, 4],
                "rank_2": [12, 12, 12],
                "map_winner": [1, 2, 1],
                "match_winner": [1, 1, 1],
            }
        )
        picks = pd.DataFrame(
            {
                "match_id": [1],
                "team_1": ["Beta"],
                "team_2": ["Alpha"],
                "t1_picked_1": ["Inferno"],
                "t2_picked_1": ["Mirage"],
                "left_over": ["Nuke"],
            }
        )
        annotated = PicksPreprocessor.annotate_map_picks(results, picks)
        self.assertEqual(annotated["map_origin"].tolist(), ["t1_pick", "t2_pick", "decider"])
        res_feat = ResultsPreprocessor().transform(annotated)
        self.assertEqual(res_feat["is_overtime"].tolist(), [0, 0, 1])

        econ_data = {"match_id": [1], "_map": ["Mirage"], "t1_start": ["ct"], "t2_start": ["t"]}
        for r in ECONOMY_ROUNDS:
            econ_data[f"{r}_t1"] = [4250.0 if r in (1, 16) else 24000.0]
            econ_data[f"{r}_t2"] = [4200.0 if r in (1, 16) else 4500.0]
            econ_data[f"{r}_winner"] = [1.0]
        econ_feat = EconomyPreprocessor().transform(pd.DataFrame(econ_data))
        self.assertEqual(econ_feat.loc[0, "t1_pistol_wins"], 2)
        self.assertAlmostEqual(econ_feat.loc[0, "t1_full_buy_share"], 1.0)
        self.assertAlmostEqual(econ_feat.loc[0, "t2_eco_share"], 1.0)


class TestRealDatasetIntegration(unittest.TestCase):
    DATA_DIR = Path(__file__).resolve().parents[1] / "data"

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "data").exists(), "data directory not found")
    def test_full_pipeline_on_real_csvs(self) -> None:
        pipe = CSGOPreprocessingPipeline()
        raw = pipe.load_raw(self.DATA_DIR)
        clean = pipe.clean_all(raw)
        report = pipe.quality_report(raw, clean)

        self.assertEqual(set(clean.keys()), {"results", "picks", "economy", "players"})
        for name, df in clean.items():
            self.assertGreater(len(df), 10000, msg=f"{name} unexpectedly small")

        self.assertFalse((clean["results"]["_map"] == "Default").any())
        self.assertFalse((clean["economy"]["_map"] == "Default").any())
        self.assertEqual((clean["picks"]["inverted_teams"] == 1).sum(), 0)
        self.assertFalse((clean["players"]["map_1"] == "Default").any())
        self.assertEqual(len(report), 4)

        match_df = pipe.build_match_dataset(
            clean["results"],
            players_df=clean["players"],
            economy_df=clean["economy"],
            picks_df=clean["picks"],
        )
        self.assertGreater(len(match_df), 10000)
        self.assertIn("diff_rating_mean", match_df.columns)
        self.assertIn("equip_diff_mean", match_df.columns)


if __name__ == "__main__":
    unittest.main()
