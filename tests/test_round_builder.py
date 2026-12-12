"""Unit and anti-leakage invariant tests for RoundDatasetBuilder and TemporalMatchSplitter."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from model import TemporalMatchSplitter
from preprocessing import (
    ALL_ROUND_FEATURE_COLS,
    ECONOMY_ROUNDS,
    ROUND_TARGET_COL,
    RoundDatasetBuilder,
)


def _make_synthetic_map_data(n_matches: int = 8) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    econ_rows = []
    res_rows = []
    pick_rows = []
    maps = ["Mirage", "Inferno", "Nuke", "Overpass"]

    for i in range(n_matches):
        match_id = 1000 + i
        date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=i * 2)
        m = maps[i % len(maps)]
        t1, t2 = f"TeamA_{i}", f"TeamB_{i}"
        t1_start = "ct" if i % 2 == 0 else "t"

        row_e = {
            "date": date,
            "match_id": match_id,
            "event_id": 500 + (i % 3),
            "team_1": t1,
            "team_2": t2,
            "best_of": 3,
            "_map": m,
            "t1_start": t1_start,
            "t2_start": "t" if t1_start == "ct" else "ct",
        }
        # 16-4 finish -> 20 played rounds
        for r in ECONOMY_ROUNDS:
            if r <= 20:
                winner = 1.0 if (r <= 12 or r >= 17) else 2.0
                row_e[f"{r}_winner"] = winner
                row_e[f"{r}_t1"] = 4250.0 if r in (1, 16) else (24000.0 if winner == 1.0 else 4000.0)
                row_e[f"{r}_t2"] = 4200.0 if r in (1, 16) else (23000.0 if winner == 2.0 else 4500.0)
            else:
                row_e[f"{r}_winner"] = np.nan
                row_e[f"{r}_t1"] = np.nan
                row_e[f"{r}_t2"] = np.nan
        econ_rows.append(row_e)

        res_rows.append(
            {
                "date": date,
                "team_1": t1,
                "team_2": t2,
                "_map": m,
                "result_1": 16,
                "result_2": 4,
                "map_winner": 1,
                "starting_ct": 1 if t1_start == "ct" else 2,
                "ct_1": 12,
                "t_1": 4,
                "ct_2": 0,
                "t_2": 4,
                "event_id": 500 + (i % 3),
                "match_id": match_id,
                "rank_1": 5 + i,
                "rank_2": 15 + i,
                "map_wins_1": 2,
                "map_wins_2": 0,
                "match_winner": 1,
            }
        )
        pick_rows.append(
            {
                "date": date,
                "team_1": t1,
                "team_2": t2,
                "inverted_teams": 0,
                "match_id": match_id,
                "event_id": 500 + (i % 3),
                "best_of": 3,
                "t1_picked_1": m if i % 2 == 0 else "Train",
                "t2_picked_1": "Dust2",
                "left_over": m if i % 2 == 1 else "Train",
            }
        )

    return pd.DataFrame(econ_rows), pd.DataFrame(res_rows), pd.DataFrame(pick_rows)


class TestRoundBuilderAndSplitter(unittest.TestCase):
    def test_round_invariants_and_no_forbidden_columns(self) -> None:
        econ, res, picks = _make_synthetic_map_data(n_matches=8)
        builder = RoundDatasetBuilder(require_complete_maps=True, random_state=42)
        rounds = builder.build(econ, res, picks)

        self.assertEqual(len(rounds), 8 * 20)

        forbidden = {
            "result_1",
            "result_2",
            "ct_1",
            "t_1",
            "ct_2",
            "t_2",
            "map_winner",
            "map_wins_1",
            "map_wins_2",
            "match_winner",
            "1_winner",
            "30_winner",
            "rating",
            "adr",
            "kills",
        }
        self.assertTrue(forbidden.isdisjoint(set(rounds.columns)))
        self.assertTrue(forbidden.isdisjoint(set(ALL_ROUND_FEATURE_COLS)))

        # Score conservation: ref_score_before + opp_score_before == round_num - 1
        self.assertTrue(
            ((rounds["ref_score_before"] + rounds["opp_score_before"]) == (rounds["round_num"] - 1)).all()
        )

        # Round 1 invariants
        r1 = rounds[rounds["round_num"] == 1]
        self.assertTrue((r1["ref_score_before"] == 0).all())
        self.assertTrue((r1["opp_score_before"] == 0).all())
        self.assertTrue((r1["ref_win_streak"] == 0).all())
        self.assertTrue((r1["ref_loss_streak"] == 0).all())
        self.assertTrue((r1["opp_loss_streak"] == 0).all())
        self.assertTrue((r1["is_pistol_round"] == 1).all())
        self.assertTrue((r1["ref_won_half_pistol"] == -1).all())
        self.assertTrue((r1["prev_round_won_by_ref"] == -1).all())
        self.assertTrue((r1["ref_prev_equip"] == 0.0).all())

        # Halftime side swap and streak reset at Round 16
        r15 = rounds[rounds["round_num"] == 15].sort_values("match_id").reset_index(drop=True)
        r16 = rounds[rounds["round_num"] == 16].sort_values("match_id").reset_index(drop=True)
        self.assertTrue((r15["ref_is_ct"] != r16["ref_is_ct"]).all())
        self.assertTrue((r16["ref_win_streak"] == 0).all())
        self.assertTrue((r16["ref_loss_streak"] == 0).all())
        self.assertTrue((r16["is_pistol_round"] == 1).all())
        self.assertTrue((r16["ref_won_half_pistol"] == -1).all())

        # Balanced 50/50 reference team assignment across the 8 matches
        per_match_ref = rounds.drop_duplicates("match_id")["ref_team"].str.startswith("TeamA").sum()
        self.assertEqual(per_match_ref, 4)

    def test_temporal_match_splitter_is_chronological_and_disjoint(self) -> None:
        econ, res, picks = _make_synthetic_map_data(n_matches=20)
        rounds = RoundDatasetBuilder(random_state=42).build(econ, res, picks)

        splitter = TemporalMatchSplitter(train_frac=0.70, val_frac=0.15, test_frac=0.15, max_train_matches=8)
        split = splitter.split(rounds)

        train_ids = set(split.train["match_id"])
        val_ids = set(split.val["match_id"])
        test_ids = set(split.test["match_id"])

        self.assertEqual(len(train_ids), 8)
        self.assertEqual(len(val_ids), 3)
        self.assertEqual(len(test_ids), 3)
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))

        self.assertLessEqual(split.train["date"].max(), split.val["date"].min())
        self.assertLessEqual(split.val["date"].max(), split.test["date"].min())
        self.assertIn(ROUND_TARGET_COL, split.train.columns)


if __name__ == "__main__":
    unittest.main()
