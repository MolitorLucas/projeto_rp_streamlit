"""Model training, multi-metric evaluation, calibration, and comparison utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import time
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from preprocessing.round_builder import FEATURE_GROUPS, ROUND_TARGET_COL

from .registry import MODEL_REGISTRY, build_model_pipeline, resolve_feature_columns
from .splitter import TemporalSplitResult


@dataclass
class EvaluationReport:
    """Evaluation metrics, curves, and confusion matrix for one dataset split."""

    split_name: str
    n_rounds: int
    n_matches: int
    inference_time_sec: float
    metrics: dict[str, float]
    confusion_matrix: np.ndarray
    roc_curve_data: dict[str, np.ndarray]
    calibration_data: dict[str, np.ndarray]


@dataclass
class TrainingArtifact:
    """Trained pipeline, configuration metadata, evaluation reports, and feature importances."""

    run_id: str
    model_key: str
    display_name: str
    hyperparams: dict[str, Any]
    feature_columns: list[str]
    feature_groups: list[str]
    random_state: int
    train_rounds: int
    train_matches: int
    train_time_sec: float
    pipeline: Pipeline
    val_report: EvaluationReport
    test_report: EvaluationReport | None
    feature_importances: pd.DataFrame


class RoundModelTrainer:
    """Train and evaluate Scikit-learn round-winner classifiers without data leakage."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = float(threshold)
        self._run_counter = 0

    def _evaluate_split(
        self,
        pipeline: Pipeline,
        df: pd.DataFrame,
        feature_columns: list[str],
        split_name: str,
    ) -> EvaluationReport:
        X = df[feature_columns]
        y_true = df[ROUND_TARGET_COL].to_numpy(dtype=int)

        t0 = time.perf_counter()
        y_prob = pipeline.predict_proba(X)[:, 1]
        inf_time = time.perf_counter() - t0
        y_pred = (y_prob >= self.threshold).astype(int)

        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_prob)),
            "brier_score": float(brier_score_loss(y_true, y_prob)),
        }
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")

        return EvaluationReport(
            split_name=split_name,
            n_rounds=int(len(df)),
            n_matches=int(df["match_id"].nunique()) if "match_id" in df.columns else 0,
            inference_time_sec=float(inf_time),
            metrics=metrics,
            confusion_matrix=cm,
            roc_curve_data={"fpr": fpr, "tpr": tpr},
            calibration_data={"prob_true": prob_true, "prob_pred": prob_pred},
        )

    @staticmethod
    def _extract_feature_importances(pipeline: Pipeline) -> pd.DataFrame:
        prep = pipeline.named_steps["preprocessor"]
        clf = pipeline.named_steps["classifier"]
        feature_names = list(prep.feature_names_out_)

        if hasattr(clf, "feature_importances_"):
            raw = np.asarray(clf.feature_importances_, dtype=float)
        elif hasattr(clf, "coef_"):
            raw = np.abs(np.asarray(clf.coef_[0], dtype=float))
        else:
            raw = np.zeros(len(feature_names), dtype=float)

        total = float(np.sum(raw))
        normalized = raw / total if total > 0.0 else raw

        return (
            pd.DataFrame({"feature": feature_names, "importance": normalized})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def train_and_evaluate(
        self,
        split: TemporalSplitResult,
        model_key: str,
        hyperparams: Mapping[str, Any] | None = None,
        feature_groups: Sequence[str] | None = None,
        include_current_equip: bool = True,
        evaluate_test: bool = True,
        random_state: int = 42,
    ) -> TrainingArtifact:
        """Fit pipeline on split.train and evaluate on split.val (and optionally split.test)."""
        active_groups = list(feature_groups) if feature_groups is not None else list(FEATURE_GROUPS.keys())
        if not include_current_equip:
            active_groups = [g for g in active_groups if g != "current_equip"]
        feature_cols = resolve_feature_columns(active_groups, include_current_equip=include_current_equip)

        pipeline, resolved_params = build_model_pipeline(
            model_key=model_key,
            hyperparams=hyperparams,
            random_state=random_state,
        )

        X_train = split.train[feature_cols]
        y_train = split.train[ROUND_TARGET_COL].to_numpy(dtype=int)

        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        val_report = self._evaluate_split(pipeline, split.val, feature_cols, "val")
        test_report = (
            self._evaluate_split(pipeline, split.test, feature_cols, "test")
            if evaluate_test
            else None
        )
        importances = self._extract_feature_importances(pipeline)

        self._run_counter += 1
        spec = MODEL_REGISTRY[model_key]
        run_id = f"{model_key}#{self._run_counter}"

        return TrainingArtifact(
            run_id=run_id,
            model_key=model_key,
            display_name=spec.display_name,
            hyperparams=resolved_params,
            feature_columns=feature_cols,
            feature_groups=active_groups,
            random_state=random_state,
            train_rounds=int(len(split.train)),
            train_matches=int(split.train["match_id"].nunique()) if "match_id" in split.train.columns else 0,
            train_time_sec=float(train_time),
            pipeline=pipeline,
            val_report=val_report,
            test_report=test_report,
            feature_importances=importances,
        )

    @staticmethod
    def compare_artifacts(
        artifacts: Sequence[TrainingArtifact],
        split_name: Literal["val", "test"] = "val",
    ) -> pd.DataFrame:
        """Compile a side-by-side comparison table across trained artifacts."""
        rows: list[dict[str, Any]] = []
        for art in artifacts:
            report = art.val_report if split_name == "val" else art.test_report
            if report is None:
                continue
            rows.append(
                {
                    "run_id": art.run_id,
                    "modelo": art.display_name,
                    "split": split_name,
                    "rodadas_treino": art.train_rounds,
                    "tempo_treino_s": round(art.train_time_sec, 3),
                    "tempo_inferencia_s": round(report.inference_time_sec, 4),
                    "accuracy": round(report.metrics["accuracy"], 4),
                    "precision": round(report.metrics["precision"], 4),
                    "recall": round(report.metrics["recall"], 4),
                    "f1": round(report.metrics["f1"], 4),
                    "roc_auc": round(report.metrics["roc_auc"], 4),
                    "brier_score": round(report.metrics["brier_score"], 4),
                }
            )
        return pd.DataFrame(rows)
