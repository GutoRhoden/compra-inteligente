# Inspeção Técnica do HTML Real — Consulta NFC-e SEFAZ-RS / SVRS

- **Data da inspeção:** 2026-12-09
- **Origem da amostra:** DANFE NFC-e real emitida em ambiente de produção no Rio Grande do Sul (QR Code versão `3.00`, modo on-line `|3|1`).
- **Método de obtenção:** Decodificação do QR Code da imagem do DANFE e consulta HTTP `GET` pública controlada à URL oficial.

---

## 1. Resultado da consulta e redirecionamento

- **URL inicial (QR Code):** `https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx?p=<chNFe>|3|1`
- **Redirecionamento (`302 Found`):** `https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce?p=<chNFe>%7C3%7C1`
- **Status final:** `200 OK`
- **Content-Type:** `text/html; charset=utf-8` (`5506` bytes)
- **CAPTCHA / bloqueio:** Nenhum CAPTCHA ou desafio anti-bot foi apresentado na consulta unitária.

### Diferença entre HTML inicial e DOM final
- **Todos os dados fiscais** (emitente, itens, quantidades, valores, totais, pagamentos, informações gerais, chave de acesso e consumidor) são entregues **diretamente no HTML estático inicial**.
- Os scripts carregados (`jquery.js`, `jqueryui.js`, `jquery.mobile-1.4.5.min.js`, `index.js`) atuam apenas na camada visual (estilização e comportamento de blocos `data-role="collapsible"` do jQuery Mobile), não havendo carregamento assíncrono de dados via AJAX/XHR.

---

## 2. Estrutura geral do documento HTML

O documento é gerado via XSLT (`Versão XML: 4.00 - Versão XSLT: 2.07`) sobre jQuery Mobile:
- Cabeçalho visual: `<div data-role="header">`
- Conteúdo principal: `<div data-role="content"><div id="conteudo">`
  1. **Emitente:** `<div class="txtCenter">` com `#u20.txtTopo` e dois `<div class="text">` (CNPJ e endereço).
  2. **Tabela de itens:** `<table id="tabResult" data-filter="true">` com linhas `<tr id="Item + 1">`, `<tr id="Item + 2">`, ...
  3. **Totais e pagamentos:** `<div id="totalNota" class="txtRight">` com blocos `<div id="linhaTotal">` (ID repetido no HTML oficial!) e `<div id="linhaForma">`.
  4. **Blocos colapsáveis (`#infos`):** `<div id="infos" class="txtCenter">` contendo `<div data-role="collapsible">` para:
     - `Informações gerais da Nota`
     - `Chave de acesso`
     - `Consumidor`
     - `Informações de interesse do contribuinte`
     - `Informações de interesse do fisco`

---

## 3. Inventário dos campos e seletores reais

| Campo | Presença | Seletor / Caminho DOM | Tipo | Exemplo sanitizado | Observações |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Nome do emitente | Encontrado | `#conteudo > .txtCenter > #u20.txtTopo` | Texto | `SUPERMERCADO EXEMPLO LTDA.` | Diretamente disponível. |
| CNPJ do emitente | Encontrado | `#conteudo > .txtCenter > .text` (1º) | Texto | `CNPJ: 00.000.000/0001-00` | Contém prefixo `"CNPJ:"` e quebras/espaços. |
| Endereço do emitente | Encontrado | `#conteudo > .txtCenter > .text` (2º) | Texto | `RUA EXEMPLO , 100 , , CENTRO , PORTO ALEGRE , RS` | Separado por vírgulas com múltiplas quebras de linha. |
| Qtd. total de itens | Encontrado | `#totalNota` (`label` `"Qtd. total de itens:"` + `span.totalNumb`) | Texto | `2` | Atenção: `#linhaTotal` é repetido como ID em vários `div`s; localizar pelo texto do `<label>`. |
| Valor a pagar | Encontrado | `#totalNota` (`label` `"Valor a pagar R$:"` + `span.totalNumb.txtMax`) | Texto | `40,64` | Padrão BR com vírgula. |
| Forma de pagamento | Encontrado | `#totalNota` após `#linhaForma` (`label.tx` + `span.totalNumb`) | Texto | `Cartão de Crédito` / `40,64` | Pode haver múltiplas linhas de pagamento. |
| Tributos aproximados | Encontrado | `#totalNota .spcTop` (`span.totalNumb.txtObs`) | Texto | `7,73` | Lei 12.741/2012. |
| Número / Série / Emissão | Encontrado | `#infos` → 1º `div[data-role="collapsible"] li` | Texto misto | `Número: 000001 Série: 1 Emissão: 08/12/2026 10:30:00` | Campos concatenados em um único `<li>` com `<strong>`. |
| Protocolo de autorização | Encontrado | `#infos` → 1º `div[data-role="collapsible"] li` | Texto misto | `143000000000001` | Acompanhado de data/hora de autorização. |
| Ambiente / Versão XML | Encontrado | `#infos` → 1º `div[data-role="collapsible"] li` | Texto | `Ambiente de Produção - Versão XML: 4.00` | Indica produção/homologação. |
| Chave de acesso | Encontrado | `#infos span.chave` | Texto | `4326 0100 ... 0010` | 44 dígitos agrupados de 4 em 4 com espaços. |
| Consumidor (CPF/Nome) | Encontrado | `#infos` → `h4` `"Consumidor"` → `ul li` | Texto | `CPF: 000.000.000-00` | Nome pode vir vazio. |
| EAN / GTIN (`cEAN`) | **Ausente** | — | — | — | Não exibido no extrato HTML da SVRS/SEFAZ-RS. |
| Desconto global / item | **Ausente na amostra** | — | — | — | Amostra sem desconto; seletores de desconto exigem amostra com desconto ou fallback seguro. |
| Subtotal (`vProd`) | **Ausente na amostra** | — | — | — | Só exibido `Valor a pagar R$:` quando não há desconto. |

---

## 4. Estrutura detalhada dos itens (`#tabResult`)

Cada produto é representado por uma linha `<tr id="Item + N">` dentro de `<table id="tabResult">`, contendo **duas células `<td>`**:
1. **1ª `<td>` (dados do produto):**
   - `span.txtTit`: descrição do produto (`PAPEL HIG NEED 60M PREMIUM 16`).
   - `span.RCod`: código interno entre parênteses (`(Código: 32705)`).
   - `span.Rqtd`: quantidade com prefixo `<strong>Qtde.:</strong>` (`1` ou `1,046`).
   - `span.RUN`: unidade com prefixo `<strong>UN: </strong>` (`UN` ou `KG`).
   - `span.RvlUnit`: valor unitário com prefixo `<strong>Vl. Unit.:</strong>` e NBSP (`\xa0`) (`24,98` ou `14,97`).
2. **2ª `<td>` (`td.txtTit.noWrap`):**
   - Texto `"Vl. Total"` seguido de `<br /><span class="valor">24,98</span>`.

**Pontos de atenção:**
- Quantidade (`span.Rqtd`) e unidade (`span.RUN`) estão **separadas** em spans distintos.
- Preço unitário (`span.RvlUnit`) e total do item (`span.valor`) estão disponíveis diretamente.
- A amostra não possui descontos; portanto o seletor de desconto por item/nota não pôde ser observado nesta amostra.

---

## 5. Comparação com `src/models/nfce_document.py`

| Campo no Modelo | Classificação | Observação |
| :--- | :--- | :--- |
| `access_key` | Disponível com transformação | Remover espaços de `span.chave`. |
| `environment` | Disponível com transformação | Texto `"Ambiente de Produção"` / `"Homologação"` no bloco `#infos`. |
| `number`, `series`, `issued_at`, `authorization_protocol` | Disponível com interpretação adicional | Extraídos via regex/parsing do `<li>` em `#infos` (Informações gerais). |
| `issuer.name` | Diretamente disponível | `#u20.txtTopo`. |
| `issuer.cnpj` | Disponível com transformação | Remover prefixo `"CNPJ:"` e espaços. |
| `issuer.address` | Disponível com transformação | Normalizar múltiplas vírgulas/quebras de linha. |
| `issuer.ie` | Ausente na consulta pública | Não exibido no extrato HTML da SVRS. |
| `items[].description`, `code`, `unit` | Diretamente disponível / transformação | `span.txtTit`, `span.RCod` (extrair código), `span.RUN`. |
| `items[].quantity`, `unit_price`, `total_price` | Disponível com transformação | `parse_brl_quantity` / `parse_brl_unit_price` / `parse_brl_money` (removendo rótulos e NBSP). |
| `items[].ean` | Ausente na consulta pública | `None` (`DataProvenance.ABSENT`). |
| `items[].discount_amount`, `subtotal_amount`, `discount_amount` | Não foi possível confirmar | Ausentes nesta amostra sem desconto. |
| `total_amount`, `declared_items_count` | Disponível com transformação | `span.totalNumb` em `#totalNota`. |
| `payments` | Disponível com transformação | `label.tx` + `span.totalNumb` após `#linhaForma`. |

---

## 6. Limitações, riscos e recomendações para a Etapa 2.3

1. **Redirecionamento oficial para `dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce`:**
   - **Descoberta crítica:** `www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx` responde `302` para `https://dfe-portal.svrs.rs.gov.br/Dfe/QrCodeNFce`.
   - Na Etapa 2.3 (`nfce_http_client.py`), a allowlist de **redirecionamento** do cliente HTTP deverá autorizar explicitamente `dfe-portal.svrs.rs.gov.br` no caminho `/Dfe/QrCodeNFce` (sem alterar a allowlist de entrada da Feature 1).
2. **IDs duplicados no HTML da SEFAZ/SVRS:** `#linhaTotal` aparece múltiplas vezes no mesmo documento; o parser deve usar `find_all` / seleção por texto do `<label>`, nunca `find(id="linhaTotal")` esperando unicidade.
3. **Amostra sem desconto:** recomenda-se tratar `discount_amount` e `subtotal_amount` como opcionais (`None` quando ausentes) até inspeção futura de uma nota com desconto.
