"""Dataset Explorer view: data quality, class balance, side equilibrium, and economy."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from charts import render_bar_chart, render_line_chart, render_multi_bar_chart
from state import load_core_data

st.caption(
    "Exploração interativa das rodadas em tempo regular (R1–R30) após limpeza e "
    "reconstrução histórica sem vazamento temporal."
)

core = load_core_data()
rounds_df: pd.DataFrame = core["rounds"]
quality_df: pd.DataFrame = core["quality_report"]
econ_null_df: pd.DataFrame = core["econ_null_by_round"]
all_maps: list[str] = core["maps"]

with st.container(border=True):
    col_maps, col_years = st.columns([2, 1])
    with col_maps:
        selected_maps = st.multiselect(
            "Filtrar por mapas",
            options=all_maps,
            default=all_maps,
            key="exp_maps",
            help="Selecione um ou mais mapas para atualizar os indicadores e gráficos abaixo.",
        )
    with col_years:
        year_range = st.slider(
            "Período das partidas (ano)",
            min_value=core["year_min"],
            max_value=core["year_max"],
            value=(core["year_min"], core["year_max"]),
            key="exp_years",
        )

if not selected_maps:
    st.warning(
        "Selecione pelo menos um mapa no filtro acima para visualizar os dados.",
        title="Nenhum mapa selecionado",
    )
    st.stop()

years_series = rounds_df["date"].dt.year
mask = (
    rounds_df["_map"].isin(selected_maps)
    & (years_series >= year_range[0])
    & (years_series <= year_range[1])
)
filtered = rounds_df.loc[mask]

if filtered.empty:
    st.warning(
        "Nenhuma rodada encontrada para a combinação de mapas e anos selecionada.",
        title="Filtro sem resultados",
    )
    st.stop()

n_rounds = len(filtered)
n_matches = int(filtered["match_id"].nunique())
ref_win_rate = float(filtered["ref_round_win"].mean())
ct_win_rate = float(
    ((filtered["ref_is_ct"] == 1) & (filtered["ref_round_win"] == 1)).sum()
    + ((filtered["ref_is_ct"] == 0) & (filtered["ref_round_win"] == 0)).sum()
) / float(n_rounds)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Rodadas válidas", f"{n_rounds:,}".replace(",", "."))
k2.metric("Partidas únicas", f"{n_matches:,}".replace(",", "."))
k3.metric("Vitória da equipe ref.", f"{ref_win_rate:.2%}")
k4.metric("Vitória do lado CT", f"{ct_win_rate:.2%}")

section = st.segmented_control(
    "Dimensão de análise",
    options=[
        "Qualidade e ausentes",
        "Classes e mapas",
        "Economia e vitórias",
        "Estatísticas e amostra",
    ],
    default="Qualidade e ausentes",
    key="exp_section",
)

if section == "Qualidade e ausentes":
    col_q, col_n = st.columns([1.05, 1.0])
    with col_q:
        st.subheader("Resumo da limpeza nos CSVs originais")
        st.dataframe(
            quality_df,
            hide_index=True,
            alt="Tabela comparando linhas brutas, limpas, removidas e nulos dos CSVs originais.",
        )
        st.info(
            "Os arquivos de resultados, economia e vetos foram cruzados preservando apenas "
            "atributos anteriores ao início de cada rodada (R1–R30). Estatísticas agregadas de "
            "players.csv e placares finais permanecem excluídos do treinamento para evitar data leakage.",
            title="Fronteira metodológica anti-vazamento",
        )
    with col_n:
        st.subheader("Ausência estrutural por rodada em economy.csv")
        render_line_chart(
            econ_null_df,
            x_col="round_num",
            y_cols_labels=[("nulos_pct", "Nulos em economy.csv (%)")],
            alt="Percentual de valores ausentes da rodada 1 à 30 em economy.csv, crescendo após R16 quando mapas terminam antes da 30ª rodada.",
            mark_x="17",
            key="chart_econ_nulls",
        )

elif section == "Classes e mapas":
    class_df = pd.DataFrame(
        {
            "desfecho": ["Derrota da equipe ref. (0)", "Vitória da equipe ref. (1)"],
            "rodadas": [
                int((filtered["ref_round_win"] == 0).sum()),
                int((filtered["ref_round_win"] == 1).sum()),
            ],
        }
    )

    ct_won_mask = ((filtered["ref_is_ct"] == 1) & (filtered["ref_round_win"] == 1)) | (
        (filtered["ref_is_ct"] == 0) & (filtered["ref_round_win"] == 0)
    )
    map_stats = (
        filtered.assign(ct_won=ct_won_mask.astype(float))
        .groupby("_map", as_index=False)
        .agg(rodadas=("round_num", "count"), taxa_ct=("ct_won", "mean"))
        .sort_values("taxa_ct", ascending=True)
    )
    map_stats["taxa_ct"] = map_stats["taxa_ct"].round(4)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Balanceamento da variável alvo")
        render_bar_chart(
            class_df,
            x_col="desfecho",
            y_col="rodadas",
            series_name="Rodadas",
            alt="Distribuição equilibrada de rodadas entre derrota (0) e vitória (1) da equipe de referência.",
            key="chart_class_balance",
        )
    with c2:
        st.subheader("Taxa de vitória do lado CT por mapa")
        render_bar_chart(
            map_stats,
            x_col="_map",
            y_col="taxa_ct",
            series_name="Vitória CT",
            horizontal=True,
            is_percent=True,
            reference_line=0.50,
            x_min=0.40,
            x_max=0.60,
            alt="Taxa de vitória do lado CT por mapa com referência em 50%, destacando vantagem CT em Nuke e Train.",
            key="chart_ct_by_map",
        )

elif section == "Economia e vitórias":
    diff_bins = [-50000, -15000, -7500, -2500, 2500, 7500, 15000, 50000]
    diff_labels = [
        "< -15k",
        "-15k a -7.5k",
        "-7.5k a -2.5k",
        "-2.5k a +2.5k",
        "+2.5k a +7.5k",
        "+7.5k a +15k",
        "> +15k",
    ]
    diff_series = pd.cut(filtered["equip_diff"], bins=diff_bins, labels=diff_labels)
    diff_df = (
        filtered.assign(faixa_diff=diff_series)
        .groupby("faixa_diff", observed=False, as_index=False)
        .agg(taxa_vitoria=("ref_round_win", "mean"), rodadas=("round_num", "count"))
    )
    diff_df["taxa_vitoria"] = diff_df["taxa_vitoria"].fillna(0.0).round(4)

    tier_order = ["eco", "semi_eco", "force_buy", "full_buy"]
    tier_labels = {
        "eco": "Eco (<=5k)",
        "semi_eco": "Semi-Eco (5-10k)",
        "force_buy": "Force Buy (10-20k)",
        "full_buy": "Full Buy (>20k)",
    }
    tier_ct = (
        filtered.loc[filtered["ref_is_ct"] == 1]
        .groupby("ref_buy_tier")["ref_round_win"]
        .mean()
        .reindex(tier_order)
    )
    tier_tr = (
        filtered.loc[filtered["ref_is_ct"] == 0]
        .groupby("ref_buy_tier")["ref_round_win"]
        .mean()
        .reindex(tier_order)
    )
    tier_df = pd.DataFrame(
        {
            "faixa": [tier_labels[t] for t in tier_order],
            "ct": tier_ct.fillna(0.0).round(4).to_numpy(),
            "tr": tier_tr.fillna(0.0).round(4).to_numpy(),
        }
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Vitória pela diferença de equipamento")
        render_bar_chart(
            diff_df,
            x_col="faixa_diff",
            y_col="taxa_vitoria",
            series_name="Taxa de vitória",
            is_percent=True,
            reference_line=0.50,
            alt="Taxa de vitória da equipe de referência crescendo monotonicamente conforme aumenta a vantagem de equipamento.",
            key="chart_equip_diff_win",
        )
    with c2:
        st.subheader("Vitória por faixa de compra e lado")
        render_multi_bar_chart(
            tier_df,
            x_col="faixa",
            y_cols_labels=[("ct", "Jogando como CT"), ("tr", "Jogando como TR")],
            is_percent=True,
            alt="Taxa de vitória por faixa de compra comparando lados CT e TR, de Eco até Full Buy.",
            key="chart_buy_tier_side",
        )

else:
    st.subheader("Estatísticas descritivas dos atributos numéricos")
    num_cols = [
        "round_num",
        "ref_rank",
        "opp_rank",
        "ref_score_before",
        "opp_score_before",
        "ref_win_streak",
        "ref_loss_streak",
        "ref_equip",
        "opp_equip",
        "equip_diff",
        "ref_round_win",
    ]
    desc = filtered[num_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
    st.dataframe(
        desc,
        alt="Estatísticas descritivas (contagem, média, desvio padrão e quartis) dos atributos numéricos filtrados.",
    )

    st.subheader("Amostra de rodadas pré-combate (200 registros)")
    st.dataframe(
        filtered.head(200),
        hide_index=True,
        alt="Amostra com as 200 primeiras rodadas filtradas no esquema utilizado para modelagem.",
    )
