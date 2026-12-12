"""Consistent Apache ECharts builders for all Streamlit pages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
import streamlit as st

from model import TrainingArtifact


def render_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    series_name: str,
    alt: str,
    *,
    horizontal: bool = False,
    is_percent: bool = False,
    height: int | None = None,
    key: str | None = None,
    reference_line: float | None = None,
    x_min: float | None = None,
    x_max: float | None = None,
) -> None:
    """Render a vertical or horizontal bar chart backed by dataset.source."""
    source_df = df.reset_index(drop=True).copy()
    source_df[x_col] = source_df[x_col].astype(str)

    value_axis: dict[str, Any] = {"type": "value"}
    if is_percent:
        value_axis["axisLabel"] = {"formatter": "percent"}
    if x_min is not None:
        value_axis["min"] = x_min
    if x_max is not None:
        value_axis["max"] = x_max

    cat_axis: dict[str, Any] = {"type": "category"}
    if not horizontal and len(source_df) > 6:
        cat_axis["axisLabel"] = {"rotate": 25}

    series_spec: dict[str, Any] = {
        "type": "bar",
        "name": series_name,
        "encode": {"x": y_col, "y": x_col} if horizontal else {"x": x_col, "y": y_col},
    }
    if reference_line is not None:
        axis_key = "xAxis" if horizontal else "yAxis"
        series_spec["markLine"] = {
            "silent": True,
            "symbol": "none",
            "data": [{axis_key: reference_line}],
        }

    tooltip: dict[str, Any] = {"trigger": "axis"}
    if is_percent:
        tooltip["valueFormatter"] = "percent"

    resolved_height = height
    if resolved_height is None:
        resolved_height = max(260, 70 + 26 * len(source_df)) if horizontal else 340

    spec: dict[str, Any] = {
        "tooltip": tooltip,
        "grid": {"left": 16, "right": 24, "top": 24, "bottom": 24, "containLabel": True},
        "dataset": {"source": source_df},
        "xAxis": value_axis if horizontal else cat_axis,
        "yAxis": cat_axis if horizontal else value_axis,
        "series": [series_spec],
    }
    st.echarts_chart(spec, height=resolved_height, key=key, alt=alt)


def render_multi_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols_labels: Sequence[tuple[str, str]],
    alt: str,
    *,
    is_percent: bool = False,
    height: int = 350,
    key: str | None = None,
) -> None:
    """Render a grouped bar chart from a wide DataFrame."""
    source_df = df.reset_index(drop=True).copy()
    source_df[x_col] = source_df[x_col].astype(str)

    y_axis: dict[str, Any] = {"type": "value"}
    tooltip: dict[str, Any] = {"trigger": "axis"}
    if is_percent:
        y_axis["axisLabel"] = {"formatter": "percent"}
        tooltip["valueFormatter"] = "percent"

    spec: dict[str, Any] = {
        "legend": {},
        "tooltip": tooltip,
        "grid": {"left": 16, "right": 20, "top": 42, "bottom": 24, "containLabel": True},
        "dataset": {"source": source_df},
        "xAxis": {"type": "category"},
        "yAxis": y_axis,
        "series": [
            {"type": "bar", "name": label, "encode": {"x": x_col, "y": col}}
            for col, label in y_cols_labels
        ],
    }
    st.echarts_chart(spec, height=height, key=key, alt=alt)


def render_line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols_labels: Sequence[tuple[str, str]],
    alt: str,
    *,
    is_percent: bool = False,
    height: int = 340,
    key: str | None = None,
    mark_x: str | None = None,
) -> None:
    """Render a line chart backed by dataset.source."""
    source_df = df.reset_index(drop=True).copy()
    source_df[x_col] = source_df[x_col].astype(str)

    y_axis: dict[str, Any] = {"type": "value"}
    tooltip: dict[str, Any] = {"trigger": "axis"}
    if is_percent:
        y_axis["axisLabel"] = {"formatter": "percent"}
        tooltip["valueFormatter"] = "percent"

    series: list[dict[str, Any]] = []
    for idx, (col, label) in enumerate(y_cols_labels):
        item: dict[str, Any] = {
            "type": "line",
            "name": label,
            "smooth": False,
            "encode": {"x": x_col, "y": col},
        }
        if idx == 0 and mark_x is not None:
            item["markLine"] = {
                "silent": True,
                "symbol": "none",
                "data": [{"xAxis": mark_x}],
            }
        series.append(item)

    spec: dict[str, Any] = {
        "legend": {} if len(y_cols_labels) > 1 else {"show": False},
        "tooltip": tooltip,
        "grid": {"left": 16, "right": 20, "top": 36, "bottom": 24, "containLabel": True},
        "dataset": {"source": source_df},
        "xAxis": {"type": "category"},
        "yAxis": y_axis,
        "series": series,
    }
    st.echarts_chart(spec, height=height, key=key, alt=alt)


def render_confusion_matrix(
    cm: np.ndarray,
    alt: str,
    *,
    height: int = 320,
    key: str | None = None,
) -> None:
    """Render a 2x2 confusion matrix heatmap with explicit count and share labels."""
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    total = max(1, tn + fp + fn + tp)
    points = [
        [0, 1, tn],
        [1, 1, fp],
        [0, 0, fn],
        [1, 0, tp],
    ]
    max_val = max(1, tn, fp, fn, tp)
    spec: dict[str, Any] = {
        "tooltip": {"position": "top"},
        "grid": {"left": 24, "right": 24, "top": 24, "bottom": 24, "containLabel": True},
        "xAxis": {"type": "category", "data": ["Previsto: Derrota (0)", "Previsto: Vitória (1)"]},
        "yAxis": {"type": "category", "data": ["Real: Vitória (1)", "Real: Derrota (0)"]},
        "visualMap": {
            "min": 0,
            "max": max_val,
            "show": False,
        },
        "series": [
            {
                "name": "Matriz de Confusão",
                "type": "heatmap",
                "data": points,
                "label": {"show": True, "fontWeight": "bold"},
            }
        ],
    }
    st.echarts_chart(spec, height=height, key=key, alt=alt)
    st.caption(
        f"Total avaliado: {total:,} rodadas | VN={tn:,} ({tn/total:.1%}) · "
        f"FP={fp:,} ({fp/total:.1%}) · FN={fn:,} ({fn/total:.1%}) · VP={tp:,} ({tp/total:.1%})"
    )


def render_roc_comparison(
    artifacts: Sequence[TrainingArtifact],
    split_name: Literal["val", "test"],
    alt: str,
    *,
    height: int = 360,
    key: str | None = None,
) -> None:
    """Render ROC curves for all evaluated artifacts on a shared FPR grid."""
    fpr_grid = np.linspace(0.0, 1.0, 101)
    wide: dict[str, Any] = {
        "fpr": np.round(fpr_grid, 4),
        "Aleatório (AUC = 0.50)": np.round(fpr_grid, 4),
    }
    series_specs: list[tuple[str, str]] = [("Aleatório (AUC = 0.50)", "Aleatório (AUC = 0.50)")]

    for art in artifacts:
        report = art.val_report if split_name == "val" else art.test_report
        if report is None:
            continue
        fpr = report.roc_curve_data["fpr"]
        tpr = report.roc_curve_data["tpr"]
        interp_tpr = np.interp(fpr_grid, fpr, tpr)
        label = f"{art.run_id} (AUC={report.metrics['roc_auc']:.3f})"
        wide[label] = np.round(interp_tpr, 4)
        series_specs.append((label, label))

    source_df = pd.DataFrame(wide)
    series: list[dict[str, Any]] = []
    for idx, (col, label) in enumerate(series_specs):
        item: dict[str, Any] = {
            "type": "line",
            "name": label,
            "showSymbol": False,
            "encode": {"x": "fpr", "y": col},
        }
        if idx == 0:
            item["lineStyle"] = {"type": "dashed", "width": 1.5}
        series.append(item)

    spec: dict[str, Any] = {
        "legend": {"type": "scroll"},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 16, "right": 20, "top": 44, "bottom": 24, "containLabel": True},
        "dataset": {"source": source_df},
        "xAxis": {"type": "value", "name": "Taxa de Falsos Positivos", "min": 0, "max": 1},
        "yAxis": {"type": "value", "name": "Taxa de Verdadeiros Positivos", "min": 0, "max": 1},
        "series": series,
    }
    st.echarts_chart(spec, height=height, key=key, alt=alt)


def render_calibration_comparison(
    artifacts: Sequence[TrainingArtifact],
    split_name: Literal["val", "test"],
    alt: str,
    *,
    height: int = 360,
    key: str | None = None,
) -> None:
    """Render reliability diagrams comparing predicted probability vs observed win frequency."""
    series: list[dict[str, Any]] = [
        {
            "type": "line",
            "name": "Calibração ideal",
            "showSymbol": False,
            "lineStyle": {"type": "dashed", "width": 1.5},
            "data": [[0.0, 0.0], [1.0, 1.0]],
        }
    ]
    for art in artifacts:
        report = art.val_report if split_name == "val" else art.test_report
        if report is None:
            continue
        p_pred = report.calibration_data["prob_pred"]
        p_true = report.calibration_data["prob_true"]
        points = [[round(float(x), 4), round(float(y), 4)] for x, y in zip(p_pred, p_true)]
        series.append(
            {
                "type": "line",
                "name": f"{art.run_id} (Brier={report.metrics['brier_score']:.4f})",
                "symbolSize": 7,
                "data": points,
            }
        )

    spec: dict[str, Any] = {
        "legend": {"type": "scroll"},
        "tooltip": {"trigger": "item"},
        "grid": {"left": 16, "right": 20, "top": 44, "bottom": 24, "containLabel": True},
        "xAxis": {"type": "value", "name": "Probabilidade prevista", "min": 0, "max": 1},
        "yAxis": {"type": "value", "name": "Frequência observada", "min": 0, "max": 1},
        "series": series,
    }
    st.echarts_chart(spec, height=height, key=key, alt=alt)


def render_probability_comparison(
    ref_team: str,
    opp_team: str,
    ref_prob: float,
    alt: str,
    *,
    height: int = 240,
    key: str | None = None,
) -> None:
    """Render horizontal probability bars for reference vs opponent win chances."""
    df = pd.DataFrame(
        {
            "equipe": [ref_team, opp_team],
            "probabilidade": [round(float(ref_prob), 4), round(float(1.0 - ref_prob), 4)],
        }
    )
    render_bar_chart(
        df,
        x_col="equipe",
        y_col="probabilidade",
        series_name="Probabilidade de vitória",
        alt=alt,
        horizontal=True,
        is_percent=True,
        height=height,
        key=key,
        reference_line=0.5,
        x_min=0.0,
        x_max=1.0,
    )
