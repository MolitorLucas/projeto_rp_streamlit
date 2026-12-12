"""Model Configuration view: algorithm, hyperparameters, feature groups, and temporal split."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from model import MODEL_REGISTRY, resolve_feature_columns
from preprocessing import FEATURE_GROUPS
from state import FEATURE_GROUP_LABELS, get_active_split

st.caption(
    "Selecione o algoritmo principal ou os baselines, ajuste os hiperparâmetros, defina os "
    "grupos de atributos e configure a divisão temporal agrupada por partida."
)

model_options = list(MODEL_REGISTRY.keys())
selected_model = st.segmented_control(
    "Algoritmo de classificação",
    options=model_options,
    format_func=lambda k: f"{MODEL_REGISTRY[k].display_name} ({MODEL_REGISTRY[k].role})",
    key="cfg_model_key",
)
if selected_model is None:
    selected_model = "random_forest"
    st.session_state["cfg_model_key"] = selected_model

spec = MODEL_REGISTRY[selected_model]
st.info(spec.description, title=f"{spec.display_name} — {spec.role}")

col_left, col_right = st.columns([1.1, 1.0])

with col_left:
    with st.container(border=True):
        st.subheader("Hiperparâmetros do algoritmo")
        for hp in spec.hyperparameters:
            hp_key = f"hp_{selected_model}_{hp.name}"
            if hp.param_type == "int":
                st.slider(
                    hp.label,
                    min_value=int(hp.min_value),
                    max_value=int(hp.max_value),
                    step=int(hp.step),
                    key=hp_key,
                    help=hp.description,
                )
            elif hp.param_type == "float":
                st.slider(
                    hp.label,
                    min_value=float(hp.min_value),
                    max_value=float(hp.max_value),
                    step=float(hp.step),
                    key=hp_key,
                    help=hp.description,
                )
            else:
                st.selectbox(
                    hp.label,
                    options=list(hp.options or ()),
                    key=hp_key,
                    help=hp.description,
                )
            st.session_state["cfg_hyperparams"][selected_model][hp.name] = st.session_state[hp_key]

        st.slider(
            "Limiar de decisão probabilística",
            min_value=0.10,
            max_value=0.90,
            step=0.05,
            key="cfg_threshold",
            help="Probabilidade mínima para classificar a rodada como vitória da equipe de referência.",
        )

        if st.button(
            "Restaurar padrões do algoritmo",
            icon=":material/restart_alt:",
            key="btn_reset_hp",
        ):
            for hp in spec.hyperparameters:
                hp_key = f"hp_{selected_model}_{hp.name}"
                st.session_state[hp_key] = hp.default
                st.session_state["cfg_hyperparams"][selected_model][hp.name] = hp.default
            st.session_state["cfg_threshold"] = 0.50
            st.rerun()

with col_right:
    with st.container(border=True):
        st.subheader("Atributos de entrada e divisão temporal")
        selected_groups = st.pills(
            "Grupos de atributos pré-rodada",
            options=list(FEATURE_GROUPS.keys()),
            selection_mode="multi",
            format_func=lambda g: FEATURE_GROUP_LABELS[g],
            key="cfg_feature_groups",
        )
        if not selected_groups:
            st.warning(
                "Ao menos um grupo de atributos é obrigatório. Mantendo 'Contexto da rodada e mapa'.",
                title="Grupo mínimo obrigatório",
            )
            active_groups = ["context"]
        else:
            active_groups = list(selected_groups)

        resolved_cols = resolve_feature_columns(active_groups, include_current_equip="current_equip" in active_groups)
        st.caption(f"Atributos ativos ({len(resolved_cols)}): {', '.join(resolved_cols)}")

        c_tr, c_va = st.columns(2)
        with c_tr:
            st.slider(
                "Proporção de treino",
                min_value=0.50,
                max_value=0.80,
                step=0.05,
                key="cfg_train_frac",
            )
        with c_va:
            st.slider(
                "Proporção de validação",
                min_value=0.10,
                max_value=0.25,
                step=0.05,
                key="cfg_val_frac",
            )

        test_frac = round(1.0 - float(st.session_state["cfg_train_frac"]) - float(st.session_state["cfg_val_frac"]), 2)
        st.caption(f"Proporção resultante para teste cronológico: {test_frac:.0%}")

        st.toggle(
            "Limitar partidas no treino para resposta interativa rápida",
            key="cfg_use_sample",
            help="Validação e Teste permanecem 100% intactos; o limite afeta apenas o conjunto de treino.",
        )
        if st.session_state["cfg_use_sample"]:
            c_m, c_mode = st.columns(2)
            with c_m:
                st.slider(
                    "Máximo de partidas no treino",
                    min_value=500,
                    max_value=13000,
                    step=500,
                    key="cfg_max_train_matches",
                )
            with c_mode:
                st.segmented_control(
                    "Estratégia de seleção",
                    options=["recent", "random"],
                    format_func=lambda m: "Mais recentes" if m == "recent" else "Aleatória",
                    key="cfg_sample_mode",
                )

        st.number_input(
            "Semente de reprodutibilidade (random_state)",
            min_value=0,
            max_value=9999,
            step=1,
            key="cfg_random_state",
        )

with st.container(border=True):
    st.subheader("Prévia da divisão cronológica por partida (match_id)")
    split = get_active_split()
    s = split.summary
    preview_df = pd.DataFrame(
        [
            {
                "conjunto": "Treino",
                "partidas": s["train_matches"],
                "rodadas": s["train_rounds"],
                "data_inicial": s["train_date_min"],
                "data_final": s["train_date_max"],
                "taxa_vitoria_ref": round(float(s["train_pos_rate"]), 4),
            },
            {
                "conjunto": "Validação",
                "partidas": s["val_matches"],
                "rodadas": s["val_rounds"],
                "data_inicial": s["val_date_min"],
                "data_final": s["val_date_max"],
                "taxa_vitoria_ref": round(float(s["val_pos_rate"]), 4),
            },
            {
                "conjunto": "Teste",
                "partidas": s["test_matches"],
                "rodadas": s["test_rounds"],
                "data_inicial": s["test_date_min"],
                "data_final": s["test_date_max"],
                "taxa_vitoria_ref": round(float(s["test_pos_rate"]), 4),
            },
        ]
    )
    st.dataframe(
        preview_df,
        hide_index=True,
        alt="Resumo dos conjuntos de treino, validação e teste ordenados cronologicamente sem sobreposição de partidas.",
    )
