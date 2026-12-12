"""Training & Evaluation view: execute experiments, inspect metrics, and compare models."""

from __future__ import annotations

import streamlit as st

from charts import (
    render_bar_chart,
    render_calibration_comparison,
    render_confusion_matrix,
    render_roc_comparison,
)
from model import MODEL_REGISTRY, RoundModelTrainer, TrainingArtifact
from state import (
    FEATURE_GROUP_LABELS,
    get_artifact_by_id,
    run_all_models_benchmark,
    run_single_training,
)

st.caption(
    "Execute treinamentos sob demanda, avalie métricas fora da amostra e compare o custo "
    "computacional versus desempenho entre os algoritmos."
)

active_key = str(st.session_state["cfg_model_key"])
active_spec = MODEL_REGISTRY[active_key]
active_groups = list(st.session_state["cfg_feature_groups"]) or ["context"]
train_scope = (
    f"até {st.session_state['cfg_max_train_matches']:,} partidas ({st.session_state['cfg_sample_mode']})"
    if st.session_state["cfg_use_sample"]
    else "100% das partidas de treino"
)

with st.container(border=True):
    st.subheader("Resumo da configuração ativa")
    st.markdown(
        f"**Algoritmo:** {active_spec.display_name} ({active_spec.role}) · "
        f"**Treino:** {train_scope} · "
        f"**Limiar:** {st.session_state['cfg_threshold']:.2f} · "
        f"**Grupos:** {', '.join(FEATURE_GROUP_LABELS[g] for g in active_groups)}"
    )

    with st.form("train_single_form"):
        submit_single = st.form_submit_button(
            f"Treinar {active_spec.display_name} com a configuração atual",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )

    c_bench, c_clear = st.columns(2)
    with c_bench:
        run_bench = st.button(
            "Comparar os 3 algoritmos (RF, LR e DT)",
            icon=":material/compare_arrows:",
            width="stretch",
            key="btn_train_all",
        )
    with c_clear:
        clear_runs = st.button(
            "Limpar histórico da sessão",
            icon=":material/delete:",
            width="stretch",
            key="btn_clear_runs",
            disabled=not st.session_state["trained_artifacts"],
        )

if submit_single:
    with st.spinner(f"Treinando {active_spec.display_name} e avaliando validação/teste..."):
        art = run_single_training()
    st.success(
        f"Experimento {art.run_id} concluído em {art.train_time_sec:.2f} s "
        f"(ROC-AUC validação: {art.val_report.metrics['roc_auc']:.4f}).",
        title="Treinamento finalizado",
    )

if run_bench:
    with st.spinner("Executando benchmark comparativo entre Random Forest, Logistic Regression e Decision Tree..."):
        arts = run_all_models_benchmark()
    st.success(
        f"Benchmark concluído: {len(arts)} modelos treinados sobre a mesma divisão cronológica.",
        title="Comparação concluída",
    )

if clear_runs:
    st.session_state["trained_artifacts"] = []
    st.session_state["active_run_id"] = None
    st.session_state["sim_last_prediction"] = None
    st.rerun()

artifacts: list[TrainingArtifact] = st.session_state["trained_artifacts"]
if not artifacts:
    st.info(
        "Clique em 'Treinar modelo configurado' ou execute o benchmark com os 3 algoritmos "
        "acima para visualizar métricas, curvas e liberar o Simulador de Rodadas.",
        title="Nenhum experimento executado ainda",
    )
    st.stop()

run_ids = [art.run_id for art in artifacts]
run_labels = {art.run_id: f"{art.run_id} — {art.display_name}" for art in artifacts}
default_run = st.session_state.get("active_run_id")
if default_run not in run_ids:
    default_run = run_ids[-1]
    st.session_state["active_run_id"] = default_run

c_focus, c_split = st.columns([2, 1])
with c_focus:
    focused_id = st.selectbox(
        "Experimento em foco",
        options=run_ids,
        index=run_ids.index(default_run),
        format_func=lambda rid: run_labels.get(rid, str(rid)),
        key="eval_focus_run",
    )
with c_split:
    eval_split = st.segmented_control(
        "Conjunto avaliado",
        options=["val", "test"],
        default="val",
        format_func=lambda s: "Validação" if s == "val" else "Teste",
        key="eval_split_choice",
    )
if eval_split is None:
    eval_split = "val"

focused = get_artifact_by_id(focused_id)
assert focused is not None
report = focused.val_report if eval_split == "val" else focused.test_report
assert report is not None

m = report.metrics
st.caption(
    f"Treinado com {focused.train_rounds:,} rodadas ({focused.train_matches:,} partidas) em "
    f"{focused.train_time_sec:.3f} s | Avaliado em {report.n_rounds:,} rodadas "
    f"({report.n_matches:,} partidas) em {report.inference_time_sec:.4f} s."
)

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Accuracy", f"{m['accuracy']:.4f}")
k2.metric("Precision", f"{m['precision']:.4f}")
k3.metric("Recall", f"{m['recall']:.4f}")
k4.metric("F1-score", f"{m['f1']:.4f}")
k5.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
k6.metric("Brier score", f"{m['brier_score']:.4f}")

row1_l, row1_r = st.columns(2)
with row1_l:
    st.subheader("Matriz de confusão")
    render_confusion_matrix(
        report.confusion_matrix,
        alt=f"Matriz de confusão do modelo {focused.run_id} no conjunto {eval_split}.",
        key="chart_eval_cm",
    )
with row1_r:
    st.subheader("Top 15 atributos mais importantes")
    top_imp = focused.feature_importances.head(15).sort_values("importance", ascending=True).copy()
    top_imp["importance"] = top_imp["importance"].round(4)
    render_bar_chart(
        top_imp,
        x_col="feature",
        y_col="importance",
        series_name="Importância normalizada",
        horizontal=True,
        is_percent=True,
        height=360,
        alt=f"Ranking dos 15 atributos mais relevantes para {focused.run_id}, liderado por métricas de equipamento.",
        key="chart_eval_importance",
    )

row2_l, row2_r = st.columns(2)
with row2_l:
    st.subheader("Curva ROC comparativa")
    render_roc_comparison(
        artifacts,
        split_name=eval_split,  # type: ignore[arg-type]
        alt=f"Curvas ROC comparando os modelos da sessão no conjunto {eval_split}.",
        key="chart_eval_roc",
    )
with row2_r:
    st.subheader("Curva de calibração probabilística")
    render_calibration_comparison(
        artifacts,
        split_name=eval_split,  # type: ignore[arg-type]
        alt=f"Diagrama de confiabilidade comparando probabilidade prevista e frequência observada no conjunto {eval_split}.",
        key="chart_eval_calib",
    )

st.subheader("Comparativo completo dos experimentos na sessão")
comp_df = RoundModelTrainer.compare_artifacts(artifacts, split_name=eval_split)  # type: ignore[arg-type]
st.dataframe(
    comp_df,
    hide_index=True,
    alt="Tabela comparativa com tempos de treino e inferência e todas as métricas dos experimentos da sessão.",
)
