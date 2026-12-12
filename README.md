# CS:GO Round Winner Predictor

Aplicação interativa desenvolvida em Python, Scikit-learn e Streamlit para a disciplina de Reconhecimento de Padrões (2COP507) do Mestrado em Ciência da Computação da Universidade Estadual de Londrina (UEL).

O sistema formula a predição de vitória por rodada no tempo regular (R1–R30) de partidas profissionais de Counter-Strike: Global Offensive (CS:GO) como um problema de classificação binária, estimando a probabilidade de uma equipe de referência vencer a rodada com base exclusivamente em informações disponíveis antes do início do combate.

## Visão geral da abordagem

- Base de dados: coleção pública [CS:GO Professional Matches](https://www.kaggle.com/datasets/mateusdmachado/csgo-professional-matches) (`results.csv`, `economy.csv`, `picks.csv` e `players.csv`).
- Limpeza e prevenção de data leakage: `src/preprocessing/` higieniza anomalias dos CSVs originais e constrói 804.381 registros de rodadas em 18.995 partidas completas (tempo regular R1–R30), orientados de forma simétrica entre equipe de referência e oponente (`50,12%` de balanceamento) e excluindo variáveis pós-jogo ou agregadas da própria partida.
- Divisão temporal e algoritmos: `TemporalMatchSplitter` separa partidas inteiras em ordem cronológica (`70%` treino, `15%` validação, `15%` teste) sem compartilhar rodadas da mesma partida entre os conjuntos. O pipeline compara Regressão Logística e Decision Tree como baselines frente ao modelo principal Random Forest, utilizando `predict_proba` para estimar probabilidades calibradas.
- Interface multipágina (`app/`): dividida em Explorador do dataset, Configuração do modelo, Treinamento e avaliação e Simulador de rodadas.

## Estrutura do repositório

```text
projeto_rp_streamlit/
├── app/
│   ├── Home.py                         # Ponto de entrada e navegação (st.navigation)
│   ├── state.py                        # Cache de dados e estado da sessão
│   ├── charts.py                       # Gráficos Apache ECharts padronizados
│   └── views/
│       ├── 01_dataset_explorer.py      # Qualidade, equilíbrio CT/TR e economia
│       ├── 02_model_configuration.py   # Algoritmos, hiperparâmetros e split temporal
│       ├── 03_training_evaluation.py   # Treino, métricas, ROC, calibração e matriz
│       └── 04_round_simulator.py       # Simulação interativa com o pipeline treinado
├── src/
│   ├── preprocessing/                  # Cleaners desacoplados e RoundDatasetBuilder
│   ├── model/                          # Splitter temporal, registry e trainer
│   └── inference/                      # RoundScenarioSimulator e presets táticos
├── notebooks/
│   └── eda.ipynb                       # Análise exploratória completa dos 4 CSVs
├── tests/                              # Testes unitários, anti-leakage e AppTest
├── .streamlit/config.toml              # Tema da aplicação
├── data/                               # CSVs locais (não versionados no Git)
├── pyproject.toml                      # Dependências gerenciadas via uv
└── README.md
```

---

## Pré-requisitos

Este projeto utiliza o [`uv`](https://docs.astral.sh/uv/) para gerenciar o Python (`>= 3.14`), o ambiente virtual (`.venv`) e as dependências.

### Instalar o `uv`

Linux / macOS:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
*(No macOS também pode usar `brew install uv`.)*

Windows (PowerShell):
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

---

## Como configurar e executar

1. Clonar o repositório e entrar na pasta:
   ```bash
   git clone https://github.com/MolitorLucas/projeto_rp_streamlit.git
   cd projeto_rp_streamlit
   ```

2. Baixar os arquivos do dataset [CS:GO Professional Matches](https://www.kaggle.com/datasets/mateusdmachado/csgo-professional-matches) no Kaggle e colocá-los dentro da pasta `data/` na raiz do projeto (`economy.csv`, `picks.csv`, `players.csv` e `results.csv`).

3. Instalar as dependências (cria a `.venv` automaticamente):
   ```bash
   uv sync
   ```

4. Executar a aplicação Streamlit:
   ```bash
   uv run streamlit run app/Home.py
   ```

5. Executar os testes automatizados (opcional):
   ```bash
   uv run python -m unittest discover -s tests -v
   ```

6. Abrir o JupyterLab para inspecionar o notebook de análise exploratória (opcional):
   ```bash
   uv run jupyter lab
   ```
