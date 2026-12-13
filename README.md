# Compra Inteligente — AI Market Insights

Aplicação em Python 3.13 para registro estruturado, categorização híbrida e análise determinística de compras de supermercado a partir de Notas Fiscais de Consumidor Eletrônicas (NFC-e) da SEFAZ-RS.

---

## 1. Problema que a Solução Busca Resolver

Cupons fiscais de supermercado contêm informações valiosas sobre consumo, preços e hábitos de compra, mas ficam dispersos em papéis ou portais públicos com descrições abreviadas (ex.: `PAPEL HIG NEED 60 1 UN`). O **Compra Inteligente** automatiza a leitura do QR Code da NFC-e, extrai os dados fiscais oficiais, persiste o histórico localmente com precisão decimal (`Decimal`), categoriza os produtos com abordagem híbrida (regras determinísticas + Gemini) e fornece análises financeiras, de produtos e temporais.

---

## 2. Funcionalidades Implementadas

- **Leitura e Validação de QR Code (`QRCodeService`, `url_validator`)**: decodificação de imagens com OpenCV/ZXing e validação estrutural/normativa da URL oficial da SEFAZ-RS.
- **Consulta Pública Segura (`NFCeHttpClient`, `NFCeParserService`, `NFCeConsultaService`)**: obtenção segura da página HTML da SEFAZ-RS (com proteção contra SSRF e redirecionamentos indevidos), extração de emitente, itens, totais e pagamentos, e reconciliação com os metadados do QR Code.
- **Persistência Local em SQLite (`DatabaseManager`, `NFCeRepository`, `NFCeStorageService`, `BudgetRepository`, `NutritionRepository`)**: schema **v4** com transações ACID, `PRAGMA foreign_keys = ON`, modo WAL, prevenção de duplicidade por chave de acesso (44 dígitos) e preservação integral de `Decimal` e proveniência dos dados.
- **Categorização Híbrida de Produtos (`DeterministicCategorizer`, `GeminiCategorizer`, `ProductCategorizationService`)**: taxonomia fechada de 9 categorias (`ProductCategory`), normalização de descrições fiscais, regras determinísticas prioritárias e fallback semântico opcional via Google Gemini com validação de evidência literal.
- **Análise Financeira, de Produtos e Temporal**:
  - `FinancialAnalysisService`: total fiscal confirmado, ticket médio, participação percentual por categoria e valores por estado de categorização.
  - `ProductAnalysisService`: identidade por GTIN/EAN (com dígito verificador módulo 10) ou descrição normalizada, ranking por gasto, quantidades por unidade, recorrência (`distinct_documents_count >= 2`), última compra, intervalo médio e resumo de preços unitários (`min`/`avg`/`max`).
  - `TemporalAnalysisService`: séries `DAILY`, `WEEKLY` (ISO) e `MONTHLY`, direção descritiva (`UP`, `DOWN`, `STABLE`, `INSUFFICIENT_DATA`) e breakdown por estabelecimento.
  - `BudgetService`: definição e acompanhamento de orçamento mensal geral ou por categoria.
- **Avaliação Nutricional e Qualidade Alimentar (`OpenFoodFactsClient`, `TacoNutritionService`, `NutritionAnalysisService`)**:
  - Consulta à API **v3** do Open Food Facts por GTIN e base local **TACO (4ª Edição, NEPA/Unicamp — amostra curada)**.
  - Distribuição por grau de processamento **NOVA (1–4)**, **Nutri-Score (A–E)**, cobertura nutricional e estimativa de composição dos produtos adquiridos (`100g` e `100ml`, excluindo `UN` sem peso confirmado).
- **Interface Streamlit (`app.py`, `src/interface/`)**: navegação com **Dashboard** (5 abas: Visão Geral & Categorias, Evolução Temporal, Análise de Produtos, Orçamento Mensal e Qualidade Alimentar), **Nova consulta**, **Histórico** paginado e **Sobre o projeto**.

---

## 3. Tecnologias Utilizadas

| Tecnologia | Papel no Projeto |
|---|---|
| **Python 3.13** | Linguagem principal, tipagem estática e `Decimal` nativo. |
| **Streamlit** | Interface web interativa para upload de NFC-e, histórico e dashboard. |
| **SQLite (`sqlite3`)** | Banco relacional local embutido, sem dependência de servidor externo. |
| **OpenCV / `zxing-cpp`** | Leitura e decodificação de QR Codes em imagens. |
| **Requests + BeautifulSoup4** | Consulta HTTP segura e parsing do HTML público da SEFAZ-RS. |
| **`google-genai`** | Classificação semântica opcional via API Gemini com saída JSON estruturada. |
| **pytest** | Suíte automatizada de testes unitários e de integração offline. |

---

## 4. Visão Geral da Arquitetura e Fluxo

A aplicação segue arquitetura em camadas desacopladas (`interface` $\rightarrow$ `services` $\rightarrow$ `repositories` $\rightarrow$ `models` + `utils`). A interface Streamlit nunca acessa SQLite diretamente, não executa SQL e não converte valores monetários para `float`.

Documentação detalhada:
- [Arquitetura e Fluxos](docs/architecture.md)
- [IA e Classificação Híbrida](docs/ai-and-classification.md)
- [Configuração e Testes](docs/setup-and-testing.md)

---

## 5. Como Configurar e Executar no Windows

```powershell
# 1. Criar e ativar o ambiente virtual Python 3.13
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependências
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt

# 3. Configurar variáveis de ambiente (copie .env.example para .env)
Copy-Item .env.example .env

# 4. Executar a aplicação Streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py

# 5. Executar a suíte de testes
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 6. Estrutura de Diretórios

```text
compra-inteligente/
├── app.py                     # Ponto de entrada Streamlit
├── requirements.txt           # Dependências diretas
├── requirements-lock.txt      # Dependências fixadas
├── .env.example               # Modelo de variáveis de ambiente
├── .streamlit/config.toml     # Configurações do Streamlit
├── docs/                      # Documentação técnica e pesquisa HTML
├── src/
│   ├── interface/             # Bootstrap, validadores, formatadores e views
│   ├── models/                # Dataclasses imutáveis e enums de domínio
│   ├── repositories/          # Infraestrutura SQLite e repositórios
│   ├── services/              # Regras de negócio, workflows e análises
│   └── utils/                 # Parsers decimais e validação de URLs
└── tests/                     # Suíte automatizada (655 testes)
```

---

## 7. Limitações Conhecidas e Estado Atual

- **Escopo fiscal**: consulta pública implementada para o layout da **SEFAZ-RS**.
- **Descontos por item**: o HTML público da SEFAZ-RS não expõe desconto individual por item (`NFCeItem.discount_amount` permanece `None`).
- **Funcionalidades planejadas (não implementadas nesta versão)**: consulta nutricional em lote sob demanda diretamente pela interface e recomendações nutricionais personalizadas (o sistema não realiza diagnóstico médico/nutricional nem mede consumo efetivo).
- **Estado atual**: 684 testes automatizados aprovados em execução offline.
