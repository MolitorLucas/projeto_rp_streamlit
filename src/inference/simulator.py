"""Round-level scenario inference using the exact trained Scikit-learn pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from model.trainer import TrainingArtifact
from preprocessing.round_builder import ALL_ROUND_FEATURE_COLS, enrich_round_features


@dataclass
class RoundScenarioInput:
    """User-configurable pre-round conditions for simulating a single CS:GO round."""

    ref_team: str = "Equipe Referência"
    opp_team: str = "Equipe Oponente"
    ref_side: Literal["CT", "TR"] = "CT"
    _map: str = "Mirage"
    best_of: int = 3
    map_origin: Literal["ref_pick", "opp_pick", "decider", "unknown"] = "decider"
    round_num: int = 4
    ref_rank: int = 10
    opp_rank: int = 15
    ref_score_before: int = 2
    opp_score_before: int = 1
    ref_win_streak: int = 2
    ref_loss_streak: int = 0
    opp_loss_streak: int = 2
    ref_won_half_pistol: int = 1
    prev_round_won_by_ref: int = 1
    ref_prev_equip: float = 19500.0
    opp_prev_equip: float = 7500.0
    ref_equip: float = 24500.0
    opp_equip: float = 4200.0


@dataclass(frozen=True)
class SimulationPrediction:
    """Probabilistic output and summary context from simulating a round scenario."""

    ref_win_prob: float
    opp_win_prob: float
    predicted_winner: str
    predicted_class: int
    input_features: pd.DataFrame
    context_summary: dict[str, Any]


TACTICAL_PRESETS: dict[str, RoundScenarioInput] = {
    "Pistol Round Equilibrado (R1)": RoundScenarioInput(
        ref_team="Equipe Referência",
        opp_team="Equipe Oponente",
        ref_side="CT",
        _map="Mirage",
        best_of=3,
        map_origin="decider",
        round_num=1,
        ref_rank=12,
        opp_rank=12,
        ref_score_before=0,
        opp_score_before=0,
        ref_win_streak=0,
        ref_loss_streak=0,
        opp_loss_streak=0,
        ref_won_half_pistol=-1,
        prev_round_won_by_ref=-1,
        ref_prev_equip=0.0,
        opp_prev_equip=0.0,
        ref_equip=4250.0,
        opp_equip=4250.0,
    ),
    "Full Buy CT vs Eco TR (R4)": RoundScenarioInput(
        ref_team="Equipe Referência",
        opp_team="Equipe Oponente",
        ref_side="CT",
        _map="Nuke",
        best_of=3,
        map_origin="ref_pick",
        round_num=4,
        ref_rank=8,
        opp_rank=16,
        ref_score_before=3,
        opp_score_before=0,
        ref_win_streak=3,
        ref_loss_streak=0,
        opp_loss_streak=3,
        ref_won_half_pistol=1,
        prev_round_won_by_ref=1,
        ref_prev_equip=22000.0,
        opp_prev_equip=12000.0,
        ref_equip=26500.0,
        opp_equip=3200.0,
    ),
    "Eco CT vs Full Buy TR (R5)": RoundScenarioInput(
        ref_team="Equipe Referência",
        opp_team="Equipe Oponente",
        ref_side="CT",
        _map="Inferno",
        best_of=3,
        map_origin="opp_pick",
        round_num=5,
        ref_rank=15,
        opp_rank=10,
        ref_score_before=1,
        opp_score_before=3,
        ref_win_streak=0,
        ref_loss_streak=2,
        opp_loss_streak=0,
        ref_won_half_pistol=0,
        prev_round_won_by_ref=0,
        ref_prev_equip=14000.0,
        opp_prev_equip=23500.0,
        ref_equip=2800.0,
        opp_equip=25500.0,
    ),
    "Force Buy vs Full Buy (R18)": RoundScenarioInput(
        ref_team="Equipe Referência",
        opp_team="Equipe Oponente",
        ref_side="TR",
        _map="Mirage",
        best_of=3,
        map_origin="decider",
        round_num=18,
        ref_rank=10,
        opp_rank=10,
        ref_score_before=8,
        opp_score_before=9,
        ref_win_streak=0,
        ref_loss_streak=2,
        opp_loss_streak=0,
        ref_won_half_pistol=0,
        prev_round_won_by_ref=0,
        ref_prev_equip=4100.0,
        opp_prev_equip=19500.0,
        ref_equip=14500.0,
        opp_equip=25000.0,
    ),
    "Rodada Decisiva 14x14 Full Buy (R29)": RoundScenarioInput(
        ref_team="Equipe Referência",
        opp_team="Equipe Oponente",
        ref_side="CT",
        _map="Overpass",
        best_of=3,
        map_origin="decider",
        round_num=29,
        ref_rank=7,
        opp_rank=9,
        ref_score_before=14,
        opp_score_before=14,
        ref_win_streak=1,
        ref_loss_streak=0,
        opp_loss_streak=1,
        ref_won_half_pistol=1,
        prev_round_won_by_ref=1,
        ref_prev_equip=25000.0,
        opp_prev_equip=24000.0,
        ref_equip=27000.0,
        opp_equip=24800.0,
    ),
}


class RoundScenarioSimulator:
    """Build valid single-round feature vectors and run predictions with a trained artifact."""

    @staticmethod
    def build_feature_row(
        scenario: RoundScenarioInput,
        feature_columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Convert RoundScenarioInput into a single-row DataFrame matching training transformations."""
        if not 1 <= int(scenario.round_num) <= 30:
            raise ValueError(f"round_num must be between 1 and 30, got {scenario.round_num}.")
        if scenario.ref_side not in ("CT", "TR"):
            raise ValueError(f"ref_side must be 'CT' or 'TR', got {scenario.ref_side!r}.")

        is_half_open = scenario.round_num in (1, 16)
        won_pistol = -1 if is_half_open else int(scenario.ref_won_half_pistol)
        prev_won = -1 if is_half_open else int(scenario.prev_round_won_by_ref)
        prev_eq_ref = 0.0 if is_half_open else float(scenario.ref_prev_equip)
        prev_eq_opp = 0.0 if is_half_open else float(scenario.opp_prev_equip)

        base_row = pd.DataFrame(
            [
                {
                    "round_num": int(scenario.round_num),
                    "ref_is_ct": 1 if scenario.ref_side == "CT" else 0,
                    "_map": str(scenario._map),
                    "best_of": int(scenario.best_of),
                    "map_origin": str(scenario.map_origin),
                    "ref_rank": int(max(1, scenario.ref_rank)),
                    "opp_rank": int(max(1, scenario.opp_rank)),
                    "ref_score_before": int(max(0, scenario.ref_score_before)),
                    "opp_score_before": int(max(0, scenario.opp_score_before)),
                    "ref_win_streak": 0 if is_half_open else int(max(0, scenario.ref_win_streak)),
                    "ref_loss_streak": 0 if is_half_open else int(max(0, scenario.ref_loss_streak)),
                    "opp_loss_streak": 0 if is_half_open else int(max(0, scenario.opp_loss_streak)),
                    "ref_won_half_pistol": won_pistol,
                    "prev_round_won_by_ref": prev_won,
                    "ref_prev_equip": prev_eq_ref,
                    "opp_prev_equip": prev_eq_opp,
                    "ref_equip": float(max(0.0, scenario.ref_equip)),
                    "opp_equip": float(max(0.0, scenario.opp_equip)),
                }
            ]
        )
        enriched = enrich_round_features(base_row)
        cols = list(feature_columns) if feature_columns is not None else list(ALL_ROUND_FEATURE_COLS)
        return enriched[cols]

    def predict(
        self,
        artifact: TrainingArtifact,
        scenario: RoundScenarioInput,
        threshold: float = 0.5,
    ) -> SimulationPrediction:
        """Predict round win probability using the exact pipeline from a TrainingArtifact."""
        X_full = self.build_feature_row(scenario, feature_columns=ALL_ROUND_FEATURE_COLS)
        X_model = X_full[artifact.feature_columns]
        probs = artifact.pipeline.predict_proba(X_model)[0]
        ref_prob = float(probs[1])
        opp_prob = float(probs[0])
        pred_class = int(ref_prob >= threshold)
        pred_winner = scenario.ref_team if pred_class == 1 else scenario.opp_team

        row0 = X_full.iloc[0]
        context = {
            "half": int(row0["half"]),
            "is_pistol_round": bool(row0["is_pistol_round"]),
            "ref_side": scenario.ref_side,
            "equip_diff": float(row0["equip_diff"]),
            "equip_ratio": float(row0["equip_ratio"]),
            "ref_buy_tier": str(row0["ref_buy_tier"]),
            "opp_buy_tier": str(row0["opp_buy_tier"]),
            "score_diff_before": int(row0["score_diff_before"]),
        }
        return SimulationPrediction(
            ref_win_prob=ref_prob,
            opp_win_prob=opp_prob,
            predicted_winner=pred_winner,
            predicted_class=pred_class,
            input_features=X_model,
            context_summary=context,
        )
