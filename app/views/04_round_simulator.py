"""Round Simulator view: predict round win probability using the exact trained pipeline."""

from __future__ import annotations

import streamlit as st

from charts import render_probability_comparison
from inference import RoundScenarioInput, RoundScenarioSimulator, TACTICAL_PRESETS
from model import TrainingArtifact
from preprocessing import VALID_MAPS
from state import apply_preset_to_state, get_artifact_by_id, run_single_training

st.caption(
    "Configure as condições táticas e econômicas anteriores ao início da rodada para estimar "
    "a probabilidade de vitória utilizando exatamente o mesmo pipeline do treinamento."
)

artifacts: list[TrainingArtifact] = st.session_state["trained_artifacts"]
if not artifacts:
    st.info(
        "Nenhum modelo foi treinado nesta sessão ainda. Você pode treinar o Random Forest padrão "
        "agora ou configurar experimentos na página de Treinamento e Avaliação.",
        title="Modelo necessário para simular rodadas",
    )
    if st.button(
        "Treinar Random Forest padrão agora",
        type="primary",
        icon=":material/play_arrow:",
        key="sim_bootstrap_rf",
    ):
        with st.spinner("Treinando Random Forest padrão..."):
            run_single_training("random_forest")
        st.rerun()
    st.stop()

run_ids = [art.run_id for art in artifacts]
run_labels = {art.run_id: f"{art.run_id} ({art.display_name})" for art in artifacts}
default_run = st.session_state.get("active_run_id")
if default_run not in run_ids:
    default_run = run_ids[-1]

c_model, c_preset, c_btn = st.columns([1.4, 1.4, 0.8], vertical_alignment="bottom")
with c_model:
    selected_run_id = st.selectbox(
        "Modelo ativo na simulação",
        options=run_ids,
        index=run_ids.index(default_run),
        format_func=lambda rid: run_labels.get(rid, str(rid)),
        key="sim_model_run",
    )
with c_preset:
    chosen_preset = st.selectbox(
        "Preset tático de cenário",
        options=list(TACTICAL_PRESETS.keys()),
        key="sim_preset_name",
    )
with c_btn:
    if st.button(
        "Carregar preset",
        icon=":material/restart_alt:",
        width="stretch",
        key="btn_apply_preset",
    ):
        apply_preset_to_state(chosen_preset)
        st.session_state["sim_last_prediction"] = None
        st.rerun()

artifact = get_artifact_by_id(selected_run_id)
assert artifact is not None

if "current_equip" not in artifact.feature_groups:
    st.warning(
        "Este modelo foi treinado sem os atributos de economia da rodada atual (modo ablação). "
        "Alterações nos valores de equipamento da rodada atual não afetarão sua previsão.",
        title="Modelo sem economia da rodada atual",
    )

with st.form("simulator_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Contexto e equipes")
        st.text_input("Equipe de referência", key="sim_ref_team")
        st.text_input("Equipe oponente", key="sim_opp_team")
        st.segmented_control(
            "Lado da equipe de referência",
            options=["CT", "TR"],
            key="sim_ref_side",
        )
        st.selectbox("Mapa", options=list(VALID_MAPS), key="sim_map")
        st.selectbox("Formato da série (Best-of)", options=[1, 2, 3, 5], key="sim_best_of")
        st.selectbox(
            "Origem do mapa no veto",
            options=["ref_pick", "opp_pick", "decider", "unknown"],
            format_func=lambda v: {
                "ref_pick": "Escolha da equipe ref.",
                "opp_pick": "Escolha do oponente",
                "decider": "Decider (left over)",
                "unknown": "Desconhecida / MD1",
            }[v],
            key="sim_map_origin",
        )

    with c2:
        st.subheader("Estado da partida até r-1")
        st.slider("Número da rodada (r)", min_value=1, max_value=30, step=1, key="sim_round_num")
        st.number_input("Ranking HLTV — Equipe ref.", min_value=1, max_value=400, step=1, key="sim_ref_rank")
        st.number_input("Ranking HLTV — Oponente", min_value=1, max_value=400, step=1, key="sim_opp_rank")
        st.number_input("Placar anterior — Equipe ref.", min_value=0, max_value=15, step=1, key="sim_ref_score_before")
        st.number_input("Placar anterior — Oponente", min_value=0, max_value=15, step=1, key="sim_opp_score_before")
        st.slider("Vitórias seguidas da ref. (metade)", min_value=0, max_value=15, step=1, key="sim_ref_win_streak")

    with c3:
        st.subheader("Sequência e economia")
        st.slider("Derrotas seguidas da ref. (loss bonus)", min_value=0, max_value=15, step=1, key="sim_ref_loss_streak")
        st.slider("Derrotas seguidas do oponente", min_value=0, max_value=15, step=1, key="sim_opp_loss_streak")
        st.selectbox(
            "Pistol da metade vencido pela ref.",
            options=[-1, 1, 0],
            format_func=lambda v: {-1: "Não aplicável (R1/R16)", 1: "Sim", 0: "Não"}[v],
            key="sim_ref_won_half_pistol",
        )
        st.selectbox(
            "Rodada anterior vencida pela ref.",
            options=[-1, 1, 0],
            format_func=lambda v: {-1: "Não aplicável (abertura da metade)", 1: "Sim", 0: "Não"}[v],
            key="sim_prev_round_won_by_ref",
        )
        st.number_input("Equipamento da ref. na rodada r ($)", min_value=0.0, max_value=38000.0, step=500.0, key="sim_ref_equip")
        st.number_input("Equipamento do oponente na rodada r ($)", min_value=0.0, max_value=38000.0, step=500.0, key="sim_opp_equip")
        st.number_input("Equipamento ref. em r-1 ($)", min_value=0.0, max_value=38000.0, step=500.0, key="sim_ref_prev_equip")
        st.number_input("Equipamento oponente em r-1 ($)", min_value=0.0, max_value=38000.0, step=500.0, key="sim_opp_prev_equip")

    simulate_clicked = st.form_submit_button(
        "Calcular probabilidade de vitória",
        type="primary",
        icon=":material/bolt:",
        width="stretch",
    )

scenario = RoundScenarioInput(
    ref_team=str(st.session_state["sim_ref_team"]).strip() or "Equipe Referência",
    opp_team=str(st.session_state["sim_opp_team"]).strip() or "Equipe Oponente",
    ref_side=st.session_state["sim_ref_side"] or "CT",
    _map=str(st.session_state["sim_map"]),
    best_of=int(st.session_state["sim_best_of"]),
    map_origin=st.session_state["sim_map_origin"],
    round_num=int(st.session_state["sim_round_num"]),
    ref_rank=int(st.session_state["sim_ref_rank"]),
    opp_rank=int(st.session_state["sim_opp_rank"]),
    ref_score_before=int(st.session_state["sim_ref_score_before"]),
    opp_score_before=int(st.session_state["sim_opp_score_before"]),
    ref_win_streak=int(st.session_state["sim_ref_win_streak"]),
    ref_loss_streak=int(st.session_state["sim_ref_loss_streak"]),
    opp_loss_streak=int(st.session_state["sim_opp_loss_streak"]),
    ref_won_half_pistol=int(st.session_state["sim_ref_won_half_pistol"]),
    prev_round_won_by_ref=int(st.session_state["sim_prev_round_won_by_ref"]),
    ref_prev_equip=float(st.session_state["sim_ref_prev_equip"]),
    opp_prev_equip=float(st.session_state["sim_opp_prev_equip"]),
    ref_equip=float(st.session_state["sim_ref_equip"]),
    opp_equip=float(st.session_state["sim_opp_equip"]),
)

if (scenario.ref_score_before + scenario.opp_score_before) != (scenario.round_num - 1):
    st.warning(
        f"Na rodada {scenario.round_num}, a soma dos placares anteriores costuma ser "
        f"{scenario.round_num - 1}, mas o valor informado soma "
        f"{scenario.ref_score_before + scenario.opp_score_before}.",
        title="Placar anterior inconsistente com o número da rodada",
    )

if simulate_clicked or st.session_state.get("sim_last_prediction") is None:
    simulator = RoundScenarioSimulator()
    st.session_state["sim_last_prediction"] = (
        artifact.run_id,
        scenario,
        simulator.predict(artifact, scenario, threshold=float(st.session_state["cfg_threshold"])),
    )

_, used_scenario, pred = st.session_state["sim_last_prediction"]

with st.container(border=True):
    st.subheader("Resultado da simulação")
    ctx = pred.context_summary
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Vitória {used_scenario.ref_team}", f"{pred.ref_win_prob:.1%}")
    m2.metric(f"Vitória {used_scenario.opp_team}", f"{pred.opp_win_prob:.1%}")
    m3.metric("Vencedor previsto", pred.predicted_winner)
    m4.metric("Diferença econômica", f"$ {ctx['equip_diff']:+,.0f}")

    st.caption(
        f"Lado ref.: {ctx['ref_side']} · Faixa de compra ref.: {ctx['ref_buy_tier']} · "
        f"Faixa oponente: {ctx['opp_buy_tier']} · Modelo: {artifact.run_id}"
    )

    render_probability_comparison(
        used_scenario.ref_team,
        used_scenario.opp_team,
        pred.ref_win_prob,
        alt=f"Comparação de probabilidades de vitória entre {used_scenario.ref_team} e {used_scenario.opp_team}.",
        key="chart_sim_prob",
    )

    st.subheader("Vetor exato enviado ao pipeline treinado")
    st.dataframe(
        pred.input_features,
        hide_index=True,
        alt="Atributos exatamente no mesmo esquema e ordem recebidos pelo pipeline do modelo treinado.",
    )
