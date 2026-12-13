# Arquitetura do Sistema — Compra Inteligente

## 1. Arquitetura em Camadas

O projeto adota uma arquitetura em camadas com inversão de dependências controlada via `src/interface/bootstrap.py`:

- **`src/models/`**: entidades e *value objects* imutáveis (`frozen=True, slots=True`), enums e validação de invariantes (`NFCeDocument`, `ProductCategorizationResult`, `FinancialAnalysisResult`, `ProductAnalysisResult`, `TemporalAnalysisResult`).
- **`src/utils/`**: utilitários puros e determinísticos (`decimal_parser.py`, `url_validator.py`).
- **`src/repositories/`**: acesso exclusivo ao SQLite (`DatabaseManager`, `NFCeRepository`, `ProductCategorizationRepository`, `BudgetRepository`, `NutritionRepository`), com schema **v4** (migrações incrementais v1 $\rightarrow$ v2 $\rightarrow$ v3 $\rightarrow$ v4) contendo as tabelas `issuers`, `nfce_documents`, `nfce_items`, `nfce_payments`, `item_categorizations`, `budgets` e `product_nutrition_cache`.
- **`src/services/`**: regras de negócio, integrações HTTP/IA, workflows de orquestração e serviços analíticos.
- **`src/interface/`**: camada Streamlit (`bootstrap.py`, `validators.py`, `formatters.py`, `views.py`), sem acesso direto ao SQLite e sem lógica de negócio duplicada.

---

## 2. Fluxo de Consulta e Persistência de NFC-e

```mermaid
flowchart LR
    A["Imagem / Upload"] --> B["QRCodeService"]
    B --> C["url_validator"]
    C --> D["NFCeHttpClient"]
    D --> E["NFCeParserService"]
    E --> F["NFCeConsultaService"]
    F --> G["NFCeStorageService"]
    G --> H["NFCeRepository (SQLite)"]
```

1. `NFCeWorkflowService` coordena `NFCeConsultaService` e `NFCeStorageService`.
2. `NFCeHttpClient` valida DNS/IP contra SSRF e restringe redirecionamentos aos domínios autorizados da SEFAZ-RS (`allow_redirects=False`, `verify=True`). Caso a conexão inicial com `www.sefaz.rs.gov.br` falhe com `ConnectionError` elegível (ex.: reset de conexão, excluindo `SSLError` e `ConnectTimeout`), o cliente executa uma única tentativa controlada no endpoint oficial alternativo da SVRS (`https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce`), aplicando previamente a mesma validação de URL e resolução DNS pública.
3. `NFCeStorageService` garante atomicidade transacional e idempotência pela chave de acesso de 44 dígitos.

---

## 3. Fluxo de Categorização Híbrida

```mermaid
flowchart TD
    A["NFCeItem"] --> B["DeterministicCategorizer"]
    B -->|CLASSIFIED| E["ProductCategorizationStorageService"]
    B -->|AMBIGUOUS / UNCLASSIFIED| C["GeminiCategorizer (opcional)"]
    C -->|Validação OK| E
    C -->|Indisponível / Inválido| D["FALLBACK_UNAVAILABLE / UNCLASSIFIED"]
    D --> E
```

`NFCeCategorizationWorkflowService` recupera os itens persistidos via `StoredItemRef.item_id`, classifica apenas os itens elegíveis e persiste o resultado em lote na tabela `item_categorizations`.

---

## 4. Fluxo de Análise Financeira, de Produtos e Temporal

- **`FinancialAnalysisService`**: consome `NFCeWorkflowService.list_history()` e `NFCeCategorizationWorkflowService.list_entries_for_aggregation()`, calculando visão geral fiscal (`total_amount`) e participação percentual por categoria (`item.total_price`).
- **`ProductAnalysisService`**: consome `NFCeWorkflowService.list_history()`, agrupa por GTIN/EAN validado (módulo 10) ou descrição normalizada (`normalize_fiscal_description()`), separa quantidades por unidade, calcula recorrência (`distinct_documents_count >= 2`), datas e preços unitários (`min`/`avg`/`max`).
- **`TemporalAnalysisService`**: consome `NFCeWorkflowService.list_history()`, agrupa por `DAILY`, `WEEKLY` (ISO) ou `MONTHLY`, calcula direção descritiva (`UP`/`DOWN`/`STABLE`/`INSUFFICIENT_DATA`) e breakdown por estabelecimento.
- **`BudgetService`**: gerencia orçamentos mensais (geral ou por categoria) na tabela `budgets` e calcula saldo e percentual consumido em `Decimal`.
- **`NutritionAnalysisService` + Fontes (`OpenFoodFactsClient`, `TacoNutritionService`, `NutritionRepository`)**: o Dashboard lê exclusivamente o cache local `product_nutrition_cache` via `NutritionRepository`, sem disparar chamadas HTTP ou Gemini durante o carregamento da página.

---

## 5. Decisões Arquiteturais Relevantes

- **Precisão `Decimal` exclusiva**: nenhum valor monetário ou quantitativo utiliza `float`.
- **Valores ausentes preservados**: `None` nunca é convertido em zero para simular confirmação.
- **Paginação controlada com deduplicação**: todos os serviços analíticos paginam `list_history()` até o fim do período e deduplicam por `document_id`.
- **Separação de denominadores**: total fiscal das notas (`nfce_documents.total_amount`) nunca é somado com totais de itens (`nfce_items.total_price`).
