"""Main entrypoint for the CS:GO Round Winner Predictor Streamlit application."""

from __future__ import annotations

import streamlit as st

from state import init_session_state

st.set_page_config(
    layout="wide",
    page_icon=":material/sports_esports:",
)

init_session_state()

page = st.navigation(
    [
        st.Page(
            "views/01_dataset_explorer.py",
            title="Explorador do dataset",
            icon=":material/query_stats:",
            url_path="dataset_explorer",
            default=True,
            help=(
                "Inspecione a qualidade dos CSVs, o equilíbrio entre lados CT e TR, "
                "valores ausentes e a relação entre economia e vitória de rodada."
            ),
        ),
        st.Page(
            "views/02_model_configuration.py",
            title="Configuração do modelo",
            icon=":material/tune:",
            url_path="model_configuration",
            help=(
                "Escolha o algoritmo (Random Forest, Logistic Regression ou Decision Tree), "
                "ajuste hiperparâmetros, grupos de atributos e divisão temporal por partida."
            ),
        ),
        st.Page(
            "views/03_training_evaluation.py",
            title="Treinamento e avaliação",
            icon=":material/model_training:",
            url_path="training_evaluation",
            help=(
                "Treine modelos sob demanda, analise matriz de confusão, curvas ROC e de "
                "calibração, importância das variáveis e compare experimentos da sessão."
            ),
        ),
        st.Page(
            "views/04_round_simulator.py",
            title="Simulador de rodadas",
            icon=":material/sports_esports:",
            url_path="round_simulator",
            help=(
                "Simule cenários táticos pré-rodada (Pistol, Eco, Force e Full Buy) e estime "
                "a probabilidade de vitória usando exatamente o pipeline treinado."
            ),
        ),
    ],
    position="top",
)

st.title(page.title, icon=page.icon)
page.run()
