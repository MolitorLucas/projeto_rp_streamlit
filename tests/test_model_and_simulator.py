"""Unit tests for RoundModelTrainer, MODEL_REGISTRY, and RoundScenarioSimulator."""

from __future__ import annotations

import unittest
import warnings

import numpy as np
import pandas as pd

from inference import RoundScenarioInput, RoundScenarioSimulator, TACTICAL_PRESETS
from model import MODEL_REGISTRY, RoundModelTrainer, TemporalMatchSplitter
from preprocessing import CURRENT_EQUIP_FEATURE_COLS, ECONOMY_ROUNDS, RoundDatasetBuilder


def _make_training_rounds(n_matches: int = 36) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    econ_rows = []
    res_rows = []
    for i in range(n_matches):
        match_id = 5000 + i
        date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=i)
        t1_start = "ct" if i % 2 == 0 else "t"
        row_e = {
            "date": date,
            "match_id": match_id,
            "event_id": 10,
            "team_1": f"T1_{i}",
            "team_2": f"T2_{i}",
            "best_of": 3,
            "_map": ["Mirage", "Inferno", "Nuke"][i % 3],
            "t1_start": t1_start,
            "t2_start": "t" if t1_start == "ct" else "ct",
        }
        t1_wins = 0
        t2_wins = 0
        for r in ECONOMY_ROUNDS:
            if t1_wins == 16 or t2_wins == 16:
                row_e[f"{r}_t1"] = np.nan
                row_e[f"{r}_t2"] = np.nan
                row_e[f"{r}_winner"] = np.nan
                continue
            if r in (1, 16):
                eq1, eq2 = 4250.0, 4200.0
                p1 = 0.52
            else:
                if rng.random() > 0.35:
                    eq1, eq2 = float(rng.uniform(22000, 27000)), float(rng.uniform(2500, 9000))
                    p1 = 0.85
                else:
                    eq1, eq2 = float(rng.uniform(2500, 9000)), float(rng.uniform(22000, 27000))
                    p1 = 0.15
            w = 1.0 if rng.random() < p1 else 2.0
            if w == 1.0:
                t1_wins += 1
            else:
                t2_wins += 1
            row_e[f"{r}_t1"] = eq1
            row_e[f"{r}_t2"] = eq2
            row_e[f"{r}_winner"] = w

        econ_rows.append(row_e)
        res_rows.append(
            {
                "date": date,
                "team_1": row_e["team_1"],
                "team_2": row_e["team_2"],
                "_map": row_e["_map"],
                "match_id": match_id,
                "rank_1": 10,
                "rank_2": 20,
            }
        )

    return RoundDatasetBuilder(require_complete_maps=True, random_state=42).build(
        pd.DataFrame(econ_rows),
        pd.DataFrame(res_rows),
    )


class TestModelAndSimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rounds = _make_training_rounds(n_matches=40)
        cls.split = TemporalMatchSplitter(train_frac=0.70, val_frac=0.15, test_frac=0.15).split(rounds)

    def test_train_all_models_and_simulator_parity(self) -> None:
        trainer = RoundModelTrainer()
        simulator = RoundScenarioSimulator()
        artifacts = []

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for model_key in MODEL_REGISTRY:
                art = trainer.train_and_evaluate(
                    self.split,
                    model_key=model_key,
                    random_state=42,
                )
                artifacts.append(art)

                self.assertIn("roc_auc", art.val_report.metrics)
                self.assertGreater(art.val_report.metrics["roc_auc"], 0.60)
                self.assertEqual(art.val_report.confusion_matrix.shape, (2, 2))
                self.assertFalse(art.feature_importances.empty)

                full_buy = TACTICAL_PRESETS["Full Buy CT vs Eco TR (R4)"]
                eco = TACTICAL_PRESETS["Eco CT vs Full Buy TR (R5)"]
                pred_fb = simulator.predict(art, full_buy)
                pred_eco = simulator.predict(art, eco)

                self.assertAlmostEqual(pred_fb.ref_win_prob + pred_fb.opp_win_prob, 1.0, places=6)
                self.assertGreater(pred_fb.ref_win_prob, pred_eco.ref_win_prob)
                self.assertEqual(list(pred_fb.input_features.columns), art.feature_columns)

        self.assertEqual([str(w.message) for w in caught], [])
        comp = trainer.compare_artifacts(artifacts, split_name="val")
        self.assertEqual(len(comp), 3)

    def test_reproducibility_and_ablation_without_current_equip(self) -> None:
        trainer = RoundModelTrainer()
        art_a = trainer.train_and_evaluate(
            self.split,
            model_key="random_forest",
            hyperparams={"n_estimators": 60, "max_depth": 8},
            include_current_equip=False,
            random_state=7,
        )
        art_b = trainer.train_and_evaluate(
            self.split,
            model_key="random_forest",
            hyperparams={"n_estimators": 60, "max_depth": 8},
            include_current_equip=False,
            random_state=7,
        )
        for col in CURRENT_EQUIP_FEATURE_COLS:
            self.assertNotIn(col, art_a.feature_columns)

        self.assertEqual(art_a.val_report.metrics, art_b.val_report.metrics)
        pred = RoundScenarioSimulator().predict(art_a, RoundScenarioInput())
        self.assertEqual(list(pred.input_features.columns), art_a.feature_columns)


if __name__ == "__main__":
    unittest.main()
