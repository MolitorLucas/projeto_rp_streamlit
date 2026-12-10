# Projeto RP — Streamlit

Project for the Pattern Recognition subject on the Master's degree from UEL (State University of Londrina).

## Pré-requisitos

Este projeto utiliza o [`uv`](https://docs.astral.sh/uv/) para gerenciar o Python, o ambiente virtual (`.venv`) e as dependências.

### 1. Instalar o `uv`

**Linux / macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
*(No macOS também pode usar `brew install uv`.)*

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

---

## 2. Configurar e rodar o projeto

Os comandos abaixo funcionam da mesma forma no **Linux**, **macOS** e **Windows**:

1. **Clonar o repositório e entrar na pasta:**
   ```bash
   git clone <url-do-repositorio>
   cd projeto_rp_streamlit
   ```

2. **Instalar as dependências (cria a `.venv` automaticamente):**
   ```bash
   uv sync
   ```

3. **Rodar o app Streamlit:**
   ```bash
   uv run streamlit run app/Home.py
   ```

4. **Abrir o JupyterLab (opcional, para notebooks):**
   ```bash
   uv run jupyter lab
   ```
