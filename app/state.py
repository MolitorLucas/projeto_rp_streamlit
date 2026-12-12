"""Shared Streamlit state initialization, cached data loaders, and training helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from inference import TACTICAL_PRESETS, RoundScenarioInput
from model import MODEL_REGISTRY, RoundModelTrainer, TemporalMatchSplitter, TemporalSplitResult, TrainingArtifact
from preprocessing import CSGOPreprocessingPipeline, ECONOMY_ROUNDS, FEATURE_GROUPS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

FEATURE_GROUP_LABELS: dict[str, str] = {
    "context": "Contexto da rodada e mapa",
    "prematch_rank": "Ranking pré-partida",
    "history": "Histórico até r-1 (placar e streaks)",
    "current_equip": "Economia da rodada atual (pós-compra)",
}

SIMULATOR_DEFAULT_PRESET = "Full Buy CT vs Eco TR (R4)"


@st.cache_data(show_spinner="Carregando e limpando dados das partidas de CS:GO...")
def load_core_data() -> dict[str, Any]:
    """Load, clean, and transform core CSV datasets into the round-level DataFrame."""
    pipe = CSGOPreprocessingPipeline()
    raw_core = {
        name: pd.read_csv(DATA_DIR / f"{name}.csv", low_memory=False)
        for name in ("results", "picks", "economy")
    }
    clean_core = pipe.clean_all(raw_core)
    quality_df = pipe.quality_report(raw_core, clean_core)
    rounds_df = pipe.build_round_dataset(
        clean_core["economy"],
        clean_core["results"],
        clean_core["picks"],
        require_complete_maps=True,
        random_state=42,
    )

    econ_null_by_round = pd.DataFrame(
        {
            "round_num": [str(r) for r in ECONOMY_ROUNDS],
            "nulos_pct": [
                round(float(raw_core["economy"][f"{r}_t1"].isna().mean() * 100.0), 2)
                for r in ECONOMY_ROUNDS
            ],
        }
    )

    years = rounds_df["date"].dt.year
    return {
        "quality_report": quality_df,
        "rounds": rounds_df,
        "econ_null_by_round": econ_null_by_round,
        "year_min": int(years.min()),
        "year_max": int(years.max()),
        "maps": sorted(rounds_df["_map"].unique().tolist()),
    }


@st.cache_data(show_spinner="Particionando partidas cronologicamente...")
def get_temporal_split(
    train_frac: float,
    val_frac: float,
    max_train_matches: int | None,
    train_sample_mode: str,
    random_state: int,
) -> TemporalSplitResult:
    """Return a cached chronological match-grouped train/val/test split."""
    rounds_df = load_core_data()["rounds"]
    test_frac = round(1.0 - float(train_frac) - float(val_frac), 6)
    splitter = TemporalMatchSplitter(
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        max_train_matches=max_train_matches,
        train_sample_mode=train_sample_mode,  # type: ignore[arg-type]
        random_state=random_state,
    )
    return splitter.split(rounds_df)


def default_hyperparams_map() -> dict[str, dict[str, Any]]:
    """Return default hyperparameter values for every registered model."""
    return {
        model_key: {hp.name: hp.default for hp in spec.hyperparameters}
        for model_key, spec in MODEL_REGISTRY.items()
    }


def apply_preset_to_state(preset_name: str) -> None:
    """Copy a tactical preset's scenario values into simulator session_state keys."""
    preset: RoundScenarioInput = TACTICAL_PRESETS[preset_name]
    st.session_state["sim_ref_team"] = preset.ref_team
    st.session_state["sim_opp_team"] = preset.opp_team
    st.session_state["sim_ref_side"] = preset.ref_side
    st.session_state["sim_map"] = preset._map
    st.session_state["sim_best_of"] = preset.best_of
    st.session_state["sim_map_origin"] = preset.map_origin
    st.session_state["sim_round_num"] = preset.round_num
    st.session_state["sim_ref_rank"] = preset.ref_rank
    st.session_state["sim_opp_rank"] = preset.opp_rank
    st.session_state["sim_ref_score_before"] = preset.ref_score_before
    st.session_state["sim_opp_score_before"] = preset.opp_score_before
    st.session_state["sim_ref_win_streak"] = preset.ref_win_streak
    st.session_state["sim_ref_loss_streak"] = preset.ref_loss_streak
    st.session_state["sim_opp_loss_streak"] = preset.opp_loss_streak
    st.session_state["sim_ref_won_half_pistol"] = preset.ref_won_half_pistol
    st.session_state["sim_prev_round_won_by_ref"] = preset.prev_round_won_by_ref
    st.session_state["sim_ref_prev_equip"] = float(preset.ref_prev_equip)
    st.session_state["sim_opp_prev_equip"] = float(preset.opp_prev_equip)
    st.session_state["sim_ref_equip"] = float(preset.ref_equip)
    st.session_state["sim_opp_equip"] = float(preset.opp_equip)


def init_session_state() -> None:
    """Initialize shared configuration, experiment history, and simulator defaults once."""
    defaults: dict[str, Any] = {
        "cfg_model_key": "random_forest",
        "cfg_feature_groups": list(FEATURE_GROUPS.keys()),
        "cfg_train_frac": 0.70,
        "cfg_val_frac": 0.15,
        "cfg_use_sample": True,
        "cfg_max_train_matches": 3000,
        "cfg_sample_mode": "recent",
        "cfg_threshold": 0.50,
        "cfg_random_state": 42,
        "cfg_hyperparams": default_hyperparams_map(),
        "trained_artifacts": [],
        "active_run_id": None,
        "run_counter": 0,
        "sim_preset_name": SIMULATOR_DEFAULT_PRESET,
        "sim_last_prediction": None,
    }
    for model_key, spec in MODEL_REGISTRY.items():
        for hp in spec.hyperparameters:
            defaults[f"hp_{model_key}_{hp.name}"] = hp.default

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "sim_ref_team" not in st.session_state:
        apply_preset_to_state(SIMULATOR_DEFAULT_PRESET)


def get_active_split() -> TemporalSplitResult:
    """Return the split matching current session configuration."""
    max_matches = (
        int(st.session_state["cfg_max_train_matches"])
        if st.session_state["cfg_use_sample"]
        else None
    )
    return get_temporal_split(
        train_frac=float(st.session_state["cfg_train_frac"]),
        val_frac=float(st.session_state["cfg_val_frac"]),
        max_train_matches=max_matches,
        train_sample_mode=str(st.session_state["cfg_sample_mode"]),
        random_state=int(st.session_state["cfg_random_state"]),
    )


def _record_artifact(artifact: TrainingArtifact) -> TrainingArtifact:
    st.session_state["run_counter"] += 1
    artifact.run_id = f"{artifact.model_key}#{st.session_state['run_counter']}"
    st.session_state["trained_artifacts"].append(artifact)
    st.session_state["active_run_id"] = artifact.run_id
    return artifact


def run_single_training(model_key: str | None = None) -> TrainingArtifact:
    """Train and evaluate the selected (or configured) model and store it in session_state."""
    target_key = model_key or str(st.session_state["cfg_model_key"])
    split = get_active_split()
    trainer = RoundModelTrainer(threshold=float(st.session_state["cfg_threshold"]))
    groups = list(st.session_state["cfg_feature_groups"])
    artifact = trainer.train_and_evaluate(
        split=split,
        model_key=target_key,
        hyperparams=st.session_state["cfg_hyperparams"][target_key],
        feature_groups=groups,
        include_current_equip="current_equip" in groups,
        evaluate_test=True,
        random_state=int(st.session_state["cfg_random_state"]),
    )
    return _record_artifact(artifact)


def run_all_models_benchmark() -> list[TrainingArtifact]:
    """Train Random Forest, Logistic Regression, and Decision Tree under the same split."""
    split = get_active_split()
    trainer = RoundModelTrainer(threshold=float(st.session_state["cfg_threshold"]))
    groups = list(st.session_state["cfg_feature_groups"])
    created: list[TrainingArtifact] = []
    for model_key in ("random_forest", "logistic_regression", "decision_tree"):
        artifact = trainer.train_and_evaluate(
            split=split,
            model_key=model_key,
            hyperparams=st.session_state["cfg_hyperparams"][model_key],
            feature_groups=groups,
            include_current_equip="current_equip" in groups,
            evaluate_test=True,
            random_state=int(st.session_state["cfg_random_state"]),
        )
        created.append(_record_artifact(artifact))
    return created


def get_artifact_by_id(run_id: str | None) -> TrainingArtifact | None:
    """Look up a trained artifact by run_id in session_state."""
    artifacts: list[TrainingArtifact] = st.session_state.get("trained_artifacts", [])
    if not artifacts:
        return None
    if run_id is not None:
        for art in artifacts:
            if art.run_id == run_id:
                return art
    return artifacts[-1]
