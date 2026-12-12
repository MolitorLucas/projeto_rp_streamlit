"""Model splitting, registry, training, and evaluation package."""

from .registry import (
    MODEL_REGISTRY,
    HyperparameterSpec,
    ModelSpec,
    build_model_pipeline,
    resolve_feature_columns,
)
from .splitter import TemporalMatchSplitter, TemporalSplitResult
from .trainer import EvaluationReport, RoundModelTrainer, TrainingArtifact

__all__ = [
    "MODEL_REGISTRY",
    "HyperparameterSpec",
    "ModelSpec",
    "build_model_pipeline",
    "resolve_feature_columns",
    "TemporalMatchSplitter",
    "TemporalSplitResult",
    "EvaluationReport",
    "RoundModelTrainer",
    "TrainingArtifact",
]
