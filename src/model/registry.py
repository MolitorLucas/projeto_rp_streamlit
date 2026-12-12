"""Declarative model catalog, hyperparameter metadata, and pipeline builder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocessing.preprocessors import TabularPreprocessor
from preprocessing.round_builder import FEATURE_GROUPS


@dataclass(frozen=True)
class HyperparameterSpec:
    """UI and validation schema for a single classifier hyperparameter."""

    name: str
    label: str
    param_type: Literal["int", "float", "select"]
    default: Any
    min_value: float | int | None = None
    max_value: float | int | None = None
    step: float | int | None = None
    options: tuple[Any, ...] | None = None
    description: str = ""


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and hyperparameter specification for a supported classifier."""

    key: str
    display_name: str
    role: str
    uses_scaling: bool
    hyperparameters: tuple[HyperparameterSpec, ...]
    description: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "random_forest": ModelSpec(
        key="random_forest",
        display_name="Random Forest",
        role="Principal",
        uses_scaling=False,
        description="Ensemble de árvores de decisão que captura interações não lineares entre economia, lado e mapa.",
        hyperparameters=(
            HyperparameterSpec(
                name="n_estimators",
                label="Número de árvores (n_estimators)",
                param_type="int",
                default=150,
                min_value=50,
                max_value=300,
                step=25,
                description="Mais árvores reduzem a variância, aumentando o tempo de treinamento.",
            ),
            HyperparameterSpec(
                name="max_depth",
                label="Profundidade máxima (max_depth)",
                param_type="int",
                default=12,
                min_value=4,
                max_value=20,
                step=2,
                description="Limita a profundidade de cada árvore para controlar sobreajuste.",
            ),
            HyperparameterSpec(
                name="min_samples_leaf",
                label="Mínimo de amostras por folha (min_samples_leaf)",
                param_type="int",
                default=25,
                min_value=5,
                max_value=200,
                step=5,
                description="Suaviza probabilidades nas folhas e evita divisões em ruído.",
            ),
            HyperparameterSpec(
                name="max_features",
                label="Atributos por divisão (max_features)",
                param_type="select",
                default="sqrt",
                options=("sqrt", "log2", 0.5),
                description="Quantidade de atributos avaliados em cada corte.",
            ),
        ),
    ),
    "logistic_regression": ModelSpec(
        key="logistic_regression",
        display_name="Logistic Regression",
        role="Baseline Linear",
        uses_scaling=True,
        description="Modelo linear probabilístico interpretável via pesos padronizados por atributo.",
        hyperparameters=(
            HyperparameterSpec(
                name="alpha",
                label="Força de regularização (alpha)",
                param_type="float",
                default=1.0,
                min_value=0.01,
                max_value=50.0,
                step=0.5,
                description="Valores maiores aplicam regularização mais forte contra sobreajuste.",
            ),
            HyperparameterSpec(
                name="l1_ratio",
                label="Proporção L1 / ElasticNet (l1_ratio)",
                param_type="float",
                default=0.0,
                min_value=0.0,
                max_value=1.0,
                step=0.25,
                description="0.0 aplica penalidade L2 (Ridge); valores > 0 induzem esparsidade L1.",
            ),
            HyperparameterSpec(
                name="max_iter",
                label="Máximo de iterações (max_iter)",
                param_type="int",
                default=500,
                min_value=200,
                max_value=1000,
                step=100,
                description="Limite de iterações para convergência do otimizador.",
            ),
        ),
    ),
    "decision_tree": ModelSpec(
        key="decision_tree",
        display_name="Decision Tree",
        role="Baseline Árvore",
        uses_scaling=False,
        description="Árvore única com regras explícitas de decisão, útil para interpretação didática.",
        hyperparameters=(
            HyperparameterSpec(
                name="max_depth",
                label="Profundidade máxima (max_depth)",
                param_type="int",
                default=8,
                min_value=2,
                max_value=20,
                step=1,
                description="Controla a complexidade máxima da árvore.",
            ),
            HyperparameterSpec(
                name="min_samples_leaf",
                label="Mínimo de amostras por folha (min_samples_leaf)",
                param_type="int",
                default=50,
                min_value=10,
                max_value=500,
                step=10,
                description="Exige suporte mínimo nas folhas para evitar memorização.",
            ),
            HyperparameterSpec(
                name="criterion",
                label="Critério de impureza (criterion)",
                param_type="select",
                default="gini",
                options=("gini", "entropy"),
                description="Métrica usada para avaliar a qualidade de cada divisão.",
            ),
        ),
    ),
}


def resolve_feature_columns(
    selected_groups: Sequence[str] | None = None,
    include_current_equip: bool = True,
) -> list[str]:
    """Resolve ordered feature column list from selected logical feature groups."""
    groups = list(selected_groups) if selected_groups is not None else list(FEATURE_GROUPS.keys())
    if not include_current_equip:
        groups = [g for g in groups if g != "current_equip"]

    cols: list[str] = []
    for group_name in groups:
        if group_name not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group '{group_name}'. Valid groups: {list(FEATURE_GROUPS.keys())}")
        for col in FEATURE_GROUPS[group_name]:
            if col not in cols:
                cols.append(col)
    if not cols:
        raise ValueError("At least one feature group must remain active.")
    return cols


def build_model_pipeline(
    model_key: str,
    hyperparams: Mapping[str, Any] | None = None,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Build a unified sklearn Pipeline pairing TabularPreprocessor with the chosen classifier."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_key '{model_key}'. Valid models: {list(MODEL_REGISTRY.keys())}")

    spec = MODEL_REGISTRY[model_key]
    params = {hp.name: hp.default for hp in spec.hyperparameters}
    if hyperparams:
        for k, v in hyperparams.items():
            if k in params:
                params[k] = v

    if model_key == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]) if params["max_depth"] is not None else None,
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            n_jobs=-1,
            random_state=random_state,
        )
    elif model_key == "logistic_regression":
        l1_ratio = float(params["l1_ratio"])
        solver = "saga" if l1_ratio > 0.0 else "lbfgs"
        classifier = LogisticRegression(
            alpha=float(params["alpha"]),
            l1_ratio=l1_ratio,
            solver=solver,
            max_iter=int(params["max_iter"]),
            random_state=random_state,
        )
    else:
        classifier = DecisionTreeClassifier(
            max_depth=int(params["max_depth"]) if params["max_depth"] is not None else None,
            min_samples_leaf=int(params["min_samples_leaf"]),
            criterion=str(params["criterion"]),
            random_state=random_state,
        )

    preprocessor = TabularPreprocessor(
        scaler="standard" if spec.uses_scaling else None,
        clip_quantiles=(0.005, 0.995) if spec.uses_scaling else None,
        encode_categoricals=True,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline, params
