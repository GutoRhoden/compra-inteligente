# Configuração do Ambiente e Testes

## 1. Requisitos

- **Sistema operacional**: Windows (PowerShell 5.1+ ou PowerShell 7).
- **Python**: 3.13 (testado com Python 3.13.5).
- **Dependências**: listadas em `requirements.txt` e fixadas em `requirements-lock.txt`.

---

## 2. Configuração Passo a Passo

```powershell
# Criar ambiente virtual
python -m venv .venv

# Instalar dependências fixadas
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt

# Criar arquivo .env a partir do modelo
Copy-Item .env.example .env
```

Variáveis principais do `.env`:
- `DATABASE_PATH`: caminho do banco SQLite (padrão: `data/compra_inteligente.db`).
- `GEMINI_API_KEY`: chave opcional da API Gemini para fallback semântico.
- `GEMINI_MODEL`: identificador do modelo Gemini utilizado pelo `GeminiCategorizer`.

---

## 3. Execução da Aplicação

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 4. Estratégia de Testes e Verificações de Qualidade

Toda a suíte de testes roda **100% offline**, utilizando bancos SQLite temporários (`tmp_path`), fixtures HTML sanitizadas e mocks tipados para HTTP (SEFAZ-RS e Open Food Facts v3) e API Gemini. A base local TACO (`src/data/taco_foods.json`) funciona integralmente offline; consultas reais ao Open Food Facts ou à API Gemini exigem conexão com a internet.

```powershell
# Suíte completa
.\.venv\Scripts\python.exe -m pytest -q

# Suítes específicas da camada analítica
.\.venv\Scripts\python.exe -m pytest tests/test_financial_analysis_service.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_product_analysis_service.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_temporal_analysis_service.py -v

# Verificações complementares de integridade
.\.venv\Scripts\python.exe -m compileall -q src tests app.py
.\.venv\Scripts\python.exe -m pip check
git diff --check
```
