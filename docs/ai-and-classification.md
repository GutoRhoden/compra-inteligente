# IA e Classificação Híbrida de Produtos

## 1. Por que uma Abordagem Híbrida?

Descrições de cupons fiscais são curtas, abreviadas e ruidosas. Usar apenas regras rígidas deixa itens sem categoria; usar apenas LLM para todos os itens aumenta latência, custo e variabilidade. A abordagem híbrida combina:

1. **Classificador Determinístico (`DeterministicCategorizer`)**: rápido, gratuito, 100% previsível e auditável.
2. **Classificador Semântico (`GeminiCategorizer`)**: acionado **somente** quando as regras determinísticas não conseguem decidir (`AMBIGUOUS` ou `UNCLASSIFIED`).

Não há treinamento nem *fine-tuning* de modelo próprio: utiliza-se inferência *zero-shot* com saída JSON estruturada via API Gemini (`google-genai`).

---

## 2. Normalização e Regras Determinísticas

A função `normalize_fiscal_description()` em `src/services/deterministic_categorizer.py`:
- converte para maiúsculas e remove acentos;
- substitui pontuação por espaços sem colar palavras;
- expande abreviações fiscais conhecidas em fronteiras exatas de tokens.

O `DeterministicCategorizer` aplica guardas para produtos compostos/preparados (evitando que ingredientes como `"PAO DE LEITE"` sejam classificados erroneamente como laticínios) e verifica conflitos entre categorias. Quando há match único inequívoco, retorna `CLASSIFIED` com `CategorizationMethod.DETERMINISTIC_RULE`.

---

## 3. Acionamento e Validação do Gemini

Quando o resultado determinístico é `AMBIGUOUS` ou `UNCLASSIFIED`, o `ProductCategorizationService` aciona o `GeminiCategorizer` (se configurado com `GEMINI_API_KEY` e `GEMINI_MODEL`).

A resposta do modelo é validada rigorosamente antes de ser aceita:
- deve pertencer à taxonomia fechada de 9 categorias (`ProductCategory`);
- deve conter `evidence` não vazio que exista literalmente na descrição original normalizada (evitando alucinações);
- em caso de falha de rede, chave ausente ou resposta inválida, retorna `FALLBACK_UNAVAILABLE` ou `UNCLASSIFIED` de forma controlada.

---

## 4. Rastreabilidade e Controle de Versões

Todo `ProductCategorizationResult` registra `status`, `method`, `confidence`, `justification` e `classifier_version`, permitindo auditoria e reprocessamento seletivo (`retry_fallback=True` ou `force_reclassify=True`) no SQLite.

---

## 5. Limites da IA na Avaliação Nutricional

A classificação de **categoria comercial** (`ProductCategory`, assistida por regras/Gemini) é distinta da classificação **NOVA (1–4)** e **Nutri-Score (A–E)**. O Gemini **não** inventa ingredientes, valores nutricionais, grupos NOVA ou Nutri-Score: toda informação nutricional provém exclusivamente de fontes verificáveis (**Open Food Facts API v3** e **TACO 4ª Edição — NEPA/Unicamp**), preservando ausências sem convertê-las em zero.
