"""Normalização de descrições fiscais e classificador determinístico de produtos.

Opera exclusivamente em memória, com tokenização em fronteiras de palavras,
expansão controlada de abreviações fiscais, hierarquia explícita de
especificidade e detecção determinística de conflitos entre categorias.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from src.models.nfce_document import NFCeItem
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
    ProductCategory,
)

DETERMINISTIC_CLASSIFIER_VERSION = "deterministic-rules-v1"

_NON_ALNUM_ASCII_RE = re.compile(r"[^A-Z0-9]+")
_MEASUREMENT_TOKEN_RE = re.compile(
    r"^(?:[0-9]+(?:X[0-9]+)?|[0-9]+(?:KG|G|GR|MG|L|LT|ML|M|CM|MM|UN|UND|PCT|CX|DZ)|"
    r"KG|G|GR|MG|L|LT|ML|M|UN|UND|UNID|PCT|PACOTE|CX|CAIXA|FD|FARDO|GF|GARRAFA|LATA|BDJ|BANDEJA)$"
)

_STOPWORD_TOKENS: frozenset[str] = frozenset(
    {
        "A",
        "O",
        "AS",
        "OS",
        "E",
        "DE",
        "DA",
        "DO",
        "DAS",
        "DOS",
        "EM",
        "COM",
        "SEM",
        "POR",
        "PARA",
        "C",
        "S",
        "P",
        "TP",
        "TIPO",
    }
)


@dataclass(frozen=True, slots=True)
class NormalizedDescription:
    """Representação normalizada e auditável da descrição fiscal de um item."""

    original: str
    normalized: str
    tokens: tuple[str, ...]
    expansions_applied: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CategorizationRule:
    """Regra determinística explícita baseada em sequência exata de tokens."""

    rule_id: str
    category: ProductCategory
    pattern: tuple[str, ...]
    specificity: int

    def __post_init__(self) -> None:
        if not self.rule_id or not self.rule_id.strip():
            raise ValueError("rule_id não pode ser vazio.")
        if not isinstance(self.category, ProductCategory):
            raise TypeError("category deve ser ProductCategory.")
        if not self.pattern or not all(
            isinstance(tok, str) and bool(tok) and tok == tok.upper()
            for tok in self.pattern
        ):
            raise ValueError("pattern deve conter tokens ASCII maiúsculos não vazios.")
        if isinstance(self.specificity, bool) or self.specificity not in {1, 2, 3}:
            raise ValueError("specificity deve ser 1, 2 ou 3.")


@dataclass(frozen=True, slots=True)
class AmbiguityRule:
    """Regra explícita para expressões fiscais intrinsecamente ambíguas ou multi-categoria."""

    rule_id: str
    pattern: tuple[str, ...]
    reason: str
    blocks_single_category: bool = False


@dataclass(frozen=True, slots=True)
class _RuleMatch:
    rule: CategorizationRule
    start_idx: int
    end_idx: int


# Expansões controladas em passagem única (sequências mais longas têm prioridade).
# Não inclui abreviações ambíguas como ("SAB", "LIQ") nem prefixos curtos isolados.
_ABBREVIATION_EXPANSIONS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("CR", "DE", "LEITE"), ("CREME", "DE", "LEITE")),
    (("SAB", "EM", "PO"), ("SABAO", "EM", "PO")),
    (("PAPEL", "HIG"), ("PAPEL", "HIGIENICO")),
    (("PAP", "HIG"), ("PAPEL", "HIGIENICO")),
    (("ABS", "HIG"), ("ABSORVENTE", "HIGIENICO")),
    (("CR", "DENTAL"), ("CREME", "DENTAL")),
    (("CREM", "DENTAL"), ("CREME", "DENTAL")),
    (("ESC", "DENTAL"), ("ESCOVA", "DENTAL")),
    (("FIO", "DENT"), ("FIO", "DENTAL")),
    (("ENX", "BUCAL"), ("ENXAGUANTE", "BUCAL")),
    (("DET", "LIQ"), ("DETERGENTE", "LIQUIDO")),
    (("DET", "NEUTRO"), ("DETERGENTE", "NEUTRO")),
    (("DET", "CLEAR"), ("DETERGENTE", "CLEAR")),
    (("DET", "COCO"), ("DETERGENTE", "COCO")),
    (("DET", "LIMAO"), ("DETERGENTE", "LIMAO")),
    (("DET", "MACA"), ("DETERGENTE", "MACA")),
    (("DET", "YPE"), ("DETERGENTE", "YPE")),
    (("SAB", "PO"), ("SABAO", "PO")),
    (("AGUA", "SANIT"), ("AGUA", "SANITARIA")),
    (("AG", "SANIT"), ("AGUA", "SANITARIA")),
    (("LIMP", "MULTIUSO"), ("LIMPADOR", "MULTIUSO")),
    (("AMAC", "ROUPA"), ("AMACIANTE", "ROUPA")),
    (("AMAC", "ROUPAS"), ("AMACIANTE", "ROUPAS")),
    (("AMAC", "CONC"), ("AMACIANTE", "CONCENTRADO")),
    (("LEITE", "INT"), ("LEITE", "INTEGRAL")),
    (("LEITE", "DESN"), ("LEITE", "DESNATADO")),
    (("LEITE", "COND"), ("LEITE", "CONDENSADO")),
    (("CR", "LEITE"), ("CREME", "LEITE")),
    (("QUEIJO", "MUSS"), ("QUEIJO", "MUSSARELA")),
    (("QJO", "MUSS"), ("QUEIJO", "MUSSARELA")),
    (("QJO", "MUSSARELA"), ("QUEIJO", "MUSSARELA")),
    (("QJO", "PRATO"), ("QUEIJO", "PRATO")),
    (("QJO", "PARMESAO"), ("QUEIJO", "PARMESAO")),
    (("REQ", "CREMOSO"), ("REQUEIJAO", "CREMOSO")),
    (("BEB", "LACTEA"), ("BEBIDA", "LACTEA")),
    (("CARNE", "BOV"), ("CARNE", "BOVINA")),
    (("LING", "TOSCANA"), ("LINGUICA", "TOSCANA")),
    (("LING", "CALABRESA"), ("LINGUICA", "CALABRESA")),
    (("PEITO", "FGO"), ("PEITO", "FRANGO")),
    (("FILE", "FGO"), ("FILE", "FRANGO")),
    (("COXA", "FGO"), ("COXA", "FRANGO")),
    (("AGUA", "MIN"), ("AGUA", "MINERAL")),
    (("MAC", "INST"), ("MACARRAO", "INSTANTANEO")),
    (("MAC", "ESPAGUETE"), ("MACARRAO", "ESPAGUETE")),
    (("MAC", "PARAFUSO"), ("MACARRAO", "PARAFUSO")),
    (("MOLHO", "TOM"), ("MOLHO", "TOMATE")),
    (("EXTR", "TOMATE"), ("EXTRATO", "TOMATE")),
    (("AVEIA", "FLOC"), ("AVEIA", "FLOCOS")),
    (("FEIJ", "PRETO"), ("FEIJAO", "PRETO")),
    (("FEIJ", "CARIOCA"), ("FEIJAO", "CARIOCA")),
    (("ARROZ", "PARB"), ("ARROZ", "PARBOILIZADO")),
    (("REFRIG",), ("REFRIGERANTE",)),
    (("CERV",), ("CERVEJA",)),
    (("BISC",), ("BISCOITO",)),
    (("ACHOC",), ("ACHOCOLATADO",)),
    (("MARG",), ("MARGARINA",)),
    (("IOG",), ("IOGURTE",)),
    (("FGO",), ("FRANGO",)),
    (("FEIJ",), ("FEIJAO",)),
    (("DESINF",), ("DESINFETANTE",)),
    (("SHAMP",), ("SHAMPOO",)),
    (("CONDIC",), ("CONDICIONADOR",)),
    (("DESOD",), ("DESODORANTE",)),
    (("SABON",), ("SABONETE",)),
)

_SORTED_EXPANSIONS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = tuple(
    sorted(_ABBREVIATION_EXPANSIONS, key=lambda pair: len(pair[0]), reverse=True)
)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_fiscal_description(description: str) -> NormalizedDescription:
    """Normaliza uma descrição fiscal sem alterar a string original.

    Converte para maiúsculas, remove acentos, substitui pontuação por espaço
    (sem colar palavras adjacentes), normaliza espaços e aplica expansão
    controlada de abreviações fiscais em fronteiras exatas de tokens.
    """
    if not isinstance(description, str):
        raise TypeError("description deve ser uma instância de str.")

    upper_ascii = _strip_accents(description.upper())
    space_separated = _NON_ALNUM_ASCII_RE.sub(" ", upper_ascii).strip()
    raw_tokens = tuple(space_separated.split()) if space_separated else ()

    expanded_tokens: list[str] = []
    expansions_applied: list[str] = []
    idx = 0
    total = len(raw_tokens)

    while idx < total:
        matched_expansion: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        for src_seq, dst_seq in _SORTED_EXPANSIONS:
            seq_len = len(src_seq)
            if idx + seq_len <= total and raw_tokens[idx : idx + seq_len] == src_seq:
                matched_expansion = (src_seq, dst_seq)
                break

        if matched_expansion is not None:
            src_seq, dst_seq = matched_expansion
            expanded_tokens.extend(dst_seq)
            expansions_applied.append(f"{' '.join(src_seq)} -> {' '.join(dst_seq)}")
            idx += len(src_seq)
        else:
            expanded_tokens.append(raw_tokens[idx])
            idx += 1

    final_tokens = tuple(expanded_tokens)
    return NormalizedDescription(
        original=description,
        normalized=" ".join(final_tokens),
        tokens=final_tokens,
        expansions_applied=tuple(expansions_applied),
    )


def _r(
    rule_id: str,
    category: ProductCategory,
    pattern_str: str,
    specificity: int,
) -> CategorizationRule:
    return CategorizationRule(
        rule_id=rule_id,
        category=category,
        pattern=tuple(pattern_str.split()),
        specificity=specificity,
    )


_UNMAPPED_PREPARED_HEADS: frozenset[str] = frozenset(
    {
        "PIPOCA",
        "PASTEL",
        "CROISSANT",
        "PAO",
        "BOLO",
        "TORTA",
        "SANDUICHE",
        "EMPADA",
        "COXINHA",
        "ESFIHA",
        "RISOLES",
        "SALGADO",
    }
)

_NON_FOOD_HOMONYM_CONTEXTS: tuple[tuple[str, ...], ...] = (
    ("MANGA", "LONGA"),
    ("MANGA", "CURTA"),
    ("MANGA", "REGATA"),
    ("MANGA", "CONFEITAR"),
    ("MANGA", "DE", "CONFEITAR"),
    ("CAMISA",),
    ("CAMISETA",),
    ("BLUSA",),
)

_AMBIGUITY_RULES: tuple[AmbiguityRule, ...] = (
    AmbiguityRule(
        rule_id="AMBIG-CESTA-BASICA",
        pattern=("CESTA", "BASICA"),
        reason="Agrupamento 'CESTA BASICA' reúne itens de múltiplas categorias.",
        blocks_single_category=True,
    ),
    AmbiguityRule(
        rule_id="AMBIG-KIT-CHURRASCO",
        pattern=("KIT", "CHURRASCO"),
        reason="Agrupamento 'KIT CHURRASCO' pode combinar carnes, bebidas e descartáveis.",
        blocks_single_category=True,
    ),
    AmbiguityRule(
        rule_id="AMBIG-SAB-LIQ",
        pattern=("SAB", "LIQ"),
        reason=(
            "Abreviação fiscal 'SAB LIQ' é ambígua entre 'Limpeza' (sabão líquido) "
            "e 'Higiene pessoal' (sabonete líquido) sem qualificador de uso."
        ),
        blocks_single_category=False,
    ),
)

_DEFAULT_RULES: tuple[CategorizationRule, ...] = (
    # ------------------------------------------------------------------
    # 1. HORTIFRUTI
    # ------------------------------------------------------------------
    _r("HORT-COMP-BANANA-PRATA", ProductCategory.HORTIFRUTI, "BANANA PRATA", 3),
    _r("HORT-COMP-BANANA-CATURRA", ProductCategory.HORTIFRUTI, "BANANA CATURRA", 3),
    _r("HORT-COMP-BANANA-NANICA", ProductCategory.HORTIFRUTI, "BANANA NANICA", 3),
    _r("HORT-COMP-MACA-FUJI", ProductCategory.HORTIFRUTI, "MACA FUJI", 3),
    _r("HORT-COMP-MACA-GALA", ProductCategory.HORTIFRUTI, "MACA GALA", 3),
    _r("HORT-COMP-LIMAO-TAITI", ProductCategory.HORTIFRUTI, "LIMAO TAITI", 3),
    _r("HORT-COMP-MANGA-TOMMY", ProductCategory.HORTIFRUTI, "MANGA TOMMY", 3),
    _r("HORT-COMP-MANGA-PALMER", ProductCategory.HORTIFRUTI, "MANGA PALMER", 3),
    _r("HORT-COMP-TOMATE-ITALIANO", ProductCategory.HORTIFRUTI, "TOMATE ITALIANO", 3),
    _r("HORT-COMP-TOMATE-CEREJA", ProductCategory.HORTIFRUTI, "TOMATE CEREJA", 3),
    _r("HORT-COMP-BATATA-DOCE", ProductCategory.HORTIFRUTI, "BATATA DOCE", 3),
    _r("HORT-COMP-BATATA-INGLESA", ProductCategory.HORTIFRUTI, "BATATA INGLESA", 3),
    _r("HORT-COMP-ALFACE-AMERICANA", ProductCategory.HORTIFRUTI, "ALFACE AMERICANA", 3),
    _r("HORT-COMP-ALFACE-CRESPA", ProductCategory.HORTIFRUTI, "ALFACE CRESPA", 3),
    _r("HORT-COMP-CEBOLA-ROXA", ProductCategory.HORTIFRUTI, "CEBOLA ROXA", 3),
    _r("HORT-COMP-COUVE-FLOR", ProductCategory.HORTIFRUTI, "COUVE FLOR", 3),
    _r("HORT-COMP-CHEIRO-VERDE", ProductCategory.HORTIFRUTI, "CHEIRO VERDE", 3),
    _r("HORT-BASE-BANANA", ProductCategory.HORTIFRUTI, "BANANA", 1),
    _r("HORT-BASE-MACA", ProductCategory.HORTIFRUTI, "MACA", 1),
    _r("HORT-BASE-LARANJA", ProductCategory.HORTIFRUTI, "LARANJA", 1),
    _r("HORT-BASE-LIMAO", ProductCategory.HORTIFRUTI, "LIMAO", 1),
    _r("HORT-BASE-UVA", ProductCategory.HORTIFRUTI, "UVA", 1),
    _r("HORT-BASE-MORANGO", ProductCategory.HORTIFRUTI, "MORANGO", 1),
    _r("HORT-BASE-ABACAXI", ProductCategory.HORTIFRUTI, "ABACAXI", 1),
    _r("HORT-BASE-MAMAO", ProductCategory.HORTIFRUTI, "MAMAO", 1),
    _r("HORT-BASE-MELANCIA", ProductCategory.HORTIFRUTI, "MELANCIA", 1),
    _r("HORT-BASE-MELAO", ProductCategory.HORTIFRUTI, "MELAO", 1),
    _r("HORT-BASE-MANGA", ProductCategory.HORTIFRUTI, "MANGA", 1),
    _r("HORT-BASE-PERA", ProductCategory.HORTIFRUTI, "PERA", 1),
    _r("HORT-BASE-PESSEGO", ProductCategory.HORTIFRUTI, "PESSEGO", 1),
    _r("HORT-BASE-ABACATE", ProductCategory.HORTIFRUTI, "ABACATE", 1),
    _r("HORT-BASE-COCO", ProductCategory.HORTIFRUTI, "COCO", 1),
    _r("HORT-BASE-TOMATE", ProductCategory.HORTIFRUTI, "TOMATE", 1),
    _r("HORT-BASE-CEBOLA", ProductCategory.HORTIFRUTI, "CEBOLA", 1),
    _r("HORT-BASE-ALHO", ProductCategory.HORTIFRUTI, "ALHO", 1),
    _r("HORT-BASE-BATATA", ProductCategory.HORTIFRUTI, "BATATA", 1),
    _r("HORT-BASE-CENOURA", ProductCategory.HORTIFRUTI, "CENOURA", 1),
    _r("HORT-BASE-ALFACE", ProductCategory.HORTIFRUTI, "ALFACE", 1),
    _r("HORT-BASE-RUCULA", ProductCategory.HORTIFRUTI, "RUCULA", 1),
    _r("HORT-BASE-BROCOLIS", ProductCategory.HORTIFRUTI, "BROCOLIS", 1),
    _r("HORT-BASE-COUVE", ProductCategory.HORTIFRUTI, "COUVE", 1),
    _r("HORT-BASE-REPOLHO", ProductCategory.HORTIFRUTI, "REPOLHO", 1),
    _r("HORT-BASE-PEPINO", ProductCategory.HORTIFRUTI, "PEPINO", 1),
    _r("HORT-BASE-ABOBRINHA", ProductCategory.HORTIFRUTI, "ABOBRINHA", 1),
    _r("HORT-BASE-BERINJELA", ProductCategory.HORTIFRUTI, "BERINJELA", 1),
    _r("HORT-BASE-CHUCHU", ProductCategory.HORTIFRUTI, "CHUCHU", 1),
    _r("HORT-BASE-MANDIOCA", ProductCategory.HORTIFRUTI, "MANDIOCA", 1),
    _r("HORT-BASE-AIPIM", ProductCategory.HORTIFRUTI, "AIPIM", 1),
    _r("HORT-BASE-BETERRABA", ProductCategory.HORTIFRUTI, "BETERRABA", 1),
    _r("HORT-BASE-PIMENTAO", ProductCategory.HORTIFRUTI, "PIMENTAO", 1),
    # ------------------------------------------------------------------
    # 2. CARNES E PROTEÍNAS
    # ------------------------------------------------------------------
    _r("CARN-COMP-COXA-SOBRE-COXA", ProductCategory.CARNES_E_PROTEINAS, "COXA SOBRE COXA", 3),
    _r("CARN-COMP-CARNE-BOVINA", ProductCategory.CARNES_E_PROTEINAS, "CARNE BOVINA", 3),
    _r("CARN-COMP-CARNE-MOIDA", ProductCategory.CARNES_E_PROTEINAS, "CARNE MOIDA", 3),
    _r("CARN-COMP-CARNE-SUINA", ProductCategory.CARNES_E_PROTEINAS, "CARNE SUINA", 3),
    _r("CARN-COMP-PEITO-DE-FRANGO", ProductCategory.CARNES_E_PROTEINAS, "PEITO DE FRANGO", 3),
    _r("CARN-COMP-PEITO-FRANGO", ProductCategory.CARNES_E_PROTEINAS, "PEITO FRANGO", 3),
    _r("CARN-COMP-FILE-DE-FRANGO", ProductCategory.CARNES_E_PROTEINAS, "FILE DE FRANGO", 3),
    _r("CARN-COMP-FILE-FRANGO", ProductCategory.CARNES_E_PROTEINAS, "FILE FRANGO", 3),
    _r("CARN-COMP-COXA-FRANGO", ProductCategory.CARNES_E_PROTEINAS, "COXA FRANGO", 3),
    _r("CARN-COMP-ASA-FRANGO", ProductCategory.CARNES_E_PROTEINAS, "ASA FRANGO", 3),
    _r("CARN-COMP-LINGUICA-TOSCANA", ProductCategory.CARNES_E_PROTEINAS, "LINGUICA TOSCANA", 3),
    _r("CARN-COMP-LINGUICA-CALABRESA", ProductCategory.CARNES_E_PROTEINAS, "LINGUICA CALABRESA", 3),
    _r("CARN-COMP-FILE-TILAPIA", ProductCategory.CARNES_E_PROTEINAS, "FILE TILAPIA", 3),
    _r("CARN-COMP-FILE-DE-TILAPIA", ProductCategory.CARNES_E_PROTEINAS, "FILE DE TILAPIA", 3),
    _r("CARN-COMP-OVOS-BRANCOS", ProductCategory.CARNES_E_PROTEINAS, "OVOS BRANCOS", 3),
    _r("CARN-COMP-OVOS-VERMELHOS", ProductCategory.CARNES_E_PROTEINAS, "OVOS VERMELHOS", 3),
    _r("CARN-HEAD-PICANHA", ProductCategory.CARNES_E_PROTEINAS, "PICANHA", 2),
    _r("CARN-HEAD-ALCATRA", ProductCategory.CARNES_E_PROTEINAS, "ALCATRA", 2),
    _r("CARN-HEAD-MAMINHA", ProductCategory.CARNES_E_PROTEINAS, "MAMINHA", 2),
    _r("CARN-HEAD-CONTRAFILE", ProductCategory.CARNES_E_PROTEINAS, "CONTRAFILE", 2),
    _r("CARN-HEAD-COSTELA", ProductCategory.CARNES_E_PROTEINAS, "COSTELA", 2),
    _r("CARN-HEAD-PATINHO", ProductCategory.CARNES_E_PROTEINAS, "PATINHO", 2),
    _r("CARN-HEAD-ACEM", ProductCategory.CARNES_E_PROTEINAS, "ACEM", 2),
    _r("CARN-HEAD-LINGUICA", ProductCategory.CARNES_E_PROTEINAS, "LINGUICA", 2),
    _r("CARN-HEAD-SALSICHA", ProductCategory.CARNES_E_PROTEINAS, "SALSICHA", 2),
    _r("CARN-HEAD-PRESUNTO", ProductCategory.CARNES_E_PROTEINAS, "PRESUNTO", 2),
    _r("CARN-HEAD-MORTADELA", ProductCategory.CARNES_E_PROTEINAS, "MORTADELA", 2),
    _r("CARN-HEAD-SALAME", ProductCategory.CARNES_E_PROTEINAS, "SALAME", 2),
    _r("CARN-HEAD-BACON", ProductCategory.CARNES_E_PROTEINAS, "BACON", 2),
    _r("CARN-HEAD-CHARQUE", ProductCategory.CARNES_E_PROTEINAS, "CHARQUE", 2),
    _r("CARN-HEAD-TILAPIA", ProductCategory.CARNES_E_PROTEINAS, "TILAPIA", 2),
    _r("CARN-HEAD-SALMAO", ProductCategory.CARNES_E_PROTEINAS, "SALMAO", 2),
    _r("CARN-HEAD-BACALHAU", ProductCategory.CARNES_E_PROTEINAS, "BACALHAU", 2),
    _r("CARN-BASE-CARNE", ProductCategory.CARNES_E_PROTEINAS, "CARNE", 1),
    _r("CARN-BASE-FRANGO", ProductCategory.CARNES_E_PROTEINAS, "FRANGO", 1),
    _r("CARN-BASE-PEIXE", ProductCategory.CARNES_E_PROTEINAS, "PEIXE", 1),
    _r("CARN-BASE-ATUM", ProductCategory.CARNES_E_PROTEINAS, "ATUM", 1),
    _r("CARN-BASE-SARDINHA", ProductCategory.CARNES_E_PROTEINAS, "SARDINHA", 1),
    _r("CARN-BASE-CAMARAO", ProductCategory.CARNES_E_PROTEINAS, "CAMARAO", 1),
    _r("CARN-BASE-OVO", ProductCategory.CARNES_E_PROTEINAS, "OVO", 1),
    _r("CARN-BASE-OVOS", ProductCategory.CARNES_E_PROTEINAS, "OVOS", 1),
    # ------------------------------------------------------------------
    # 3. LATICÍNIOS
    # ------------------------------------------------------------------
    _r("LATI-COMP-LEITE-UHT", ProductCategory.LATICINIOS, "LEITE UHT", 3),
    _r("LATI-COMP-LEITE-INTEGRAL", ProductCategory.LATICINIOS, "LEITE INTEGRAL", 3),
    _r("LATI-COMP-LEITE-DESNATADO", ProductCategory.LATICINIOS, "LEITE DESNATADO", 3),
    _r("LATI-COMP-LEITE-SEMIDESNATADO", ProductCategory.LATICINIOS, "LEITE SEMIDESNATADO", 3),
    _r("LATI-COMP-LEITE-EM-PO", ProductCategory.LATICINIOS, "LEITE EM PO", 3),
    _r("LATI-COMP-LEITE-PO", ProductCategory.LATICINIOS, "LEITE PO", 3),
    _r("LATI-COMP-LEITE-FERMENTADO", ProductCategory.LATICINIOS, "LEITE FERMENTADO", 3),
    _r("LATI-COMP-LEITE-CONDENSADO", ProductCategory.LATICINIOS, "LEITE CONDENSADO", 3),
    _r("LATI-COMP-CREME-DE-LEITE", ProductCategory.LATICINIOS, "CREME DE LEITE", 3),
    _r("LATI-COMP-CREME-LEITE", ProductCategory.LATICINIOS, "CREME LEITE", 3),
    _r("LATI-COMP-QUEIJO-MUSSARELA", ProductCategory.LATICINIOS, "QUEIJO MUSSARELA", 3),
    _r("LATI-COMP-QUEIJO-PRATO", ProductCategory.LATICINIOS, "QUEIJO PRATO", 3),
    _r("LATI-COMP-QUEIJO-PARMESAO", ProductCategory.LATICINIOS, "QUEIJO PARMESAO", 3),
    _r("LATI-COMP-QUEIJO-MINAS", ProductCategory.LATICINIOS, "QUEIJO MINAS", 3),
    _r("LATI-COMP-REQUEIJAO-CREMOSO", ProductCategory.LATICINIOS, "REQUEIJAO CREMOSO", 3),
    _r("LATI-COMP-BEBIDA-LACTEA", ProductCategory.LATICINIOS, "BEBIDA LACTEA", 3),
    _r("LATI-COMP-IOGURTE-NATURAL", ProductCategory.LATICINIOS, "IOGURTE NATURAL", 3),
    _r("LATI-COMP-IOGURTE-GREGO", ProductCategory.LATICINIOS, "IOGURTE GREGO", 3),
    _r("LATI-HEAD-IOGURTE", ProductCategory.LATICINIOS, "IOGURTE", 2),
    _r("LATI-HEAD-REQUEIJAO", ProductCategory.LATICINIOS, "REQUEIJAO", 2),
    _r("LATI-HEAD-MANTEIGA", ProductCategory.LATICINIOS, "MANTEIGA", 2),
    _r("LATI-HEAD-MUSSARELA", ProductCategory.LATICINIOS, "MUSSARELA", 2),
    _r("LATI-HEAD-RICOTA", ProductCategory.LATICINIOS, "RICOTA", 2),
    _r("LATI-BASE-LEITE", ProductCategory.LATICINIOS, "LEITE", 1),
    _r("LATI-BASE-QUEIJO", ProductCategory.LATICINIOS, "QUEIJO", 1),
    _r("LATI-BASE-NATA", ProductCategory.LATICINIOS, "NATA", 1),
    # ------------------------------------------------------------------
    # 4. CEREAIS E GRÃOS
    # ------------------------------------------------------------------
    _r("CERE-COMP-ARROZ-BRANCO", ProductCategory.CEREAIS_E_GRAOS, "ARROZ BRANCO", 3),
    _r("CERE-COMP-ARROZ-INTEGRAL", ProductCategory.CEREAIS_E_GRAOS, "ARROZ INTEGRAL", 3),
    _r("CERE-COMP-ARROZ-PARBOILIZADO", ProductCategory.CEREAIS_E_GRAOS, "ARROZ PARBOILIZADO", 3),
    _r("CERE-COMP-FEIJAO-PRETO", ProductCategory.CEREAIS_E_GRAOS, "FEIJAO PRETO", 3),
    _r("CERE-COMP-FEIJAO-CARIOCA", ProductCategory.CEREAIS_E_GRAOS, "FEIJAO CARIOCA", 3),
    _r("CERE-COMP-FEIJAO-VERMELHO", ProductCategory.CEREAIS_E_GRAOS, "FEIJAO VERMELHO", 3),
    _r("CERE-COMP-GRAO-DE-BICO", ProductCategory.CEREAIS_E_GRAOS, "GRAO DE BICO", 3),
    _r("CERE-COMP-GRAO-BICO", ProductCategory.CEREAIS_E_GRAOS, "GRAO BICO", 3),
    _r("CERE-COMP-AVEIA-EM-FLOCOS", ProductCategory.CEREAIS_E_GRAOS, "AVEIA EM FLOCOS", 3),
    _r("CERE-COMP-AVEIA-FLOCOS", ProductCategory.CEREAIS_E_GRAOS, "AVEIA FLOCOS", 3),
    _r("CERE-COMP-FARINHA-DE-AVEIA", ProductCategory.CEREAIS_E_GRAOS, "FARINHA DE AVEIA", 3),
    _r("CERE-COMP-FARINHA-DE-TRIGO", ProductCategory.CEREAIS_E_GRAOS, "FARINHA DE TRIGO", 3),
    _r("CERE-COMP-FARINHA-TRIGO", ProductCategory.CEREAIS_E_GRAOS, "FARINHA TRIGO", 3),
    _r("CERE-COMP-FARINHA-DE-MANDIOCA", ProductCategory.CEREAIS_E_GRAOS, "FARINHA DE MANDIOCA", 3),
    _r("CERE-COMP-FARINHA-MANDIOCA", ProductCategory.CEREAIS_E_GRAOS, "FARINHA MANDIOCA", 3),
    _r("CERE-COMP-MILHO-DE-PIPOCA", ProductCategory.CEREAIS_E_GRAOS, "MILHO DE PIPOCA", 3),
    _r("CERE-COMP-MILHO-PIPOCA", ProductCategory.CEREAIS_E_GRAOS, "MILHO PIPOCA", 3),
    _r("CERE-COMP-AMIDO-DE-MILHO", ProductCategory.CEREAIS_E_GRAOS, "AMIDO DE MILHO", 3),
    _r("CERE-COMP-AMIDO-MILHO", ProductCategory.CEREAIS_E_GRAOS, "AMIDO MILHO", 3),
    _r("CERE-BASE-ARROZ", ProductCategory.CEREAIS_E_GRAOS, "ARROZ", 1),
    _r("CERE-BASE-FEIJAO", ProductCategory.CEREAIS_E_GRAOS, "FEIJAO", 1),
    _r("CERE-BASE-LENTILHA", ProductCategory.CEREAIS_E_GRAOS, "LENTILHA", 1),
    _r("CERE-BASE-AVEIA", ProductCategory.CEREAIS_E_GRAOS, "AVEIA", 1),
    _r("CERE-BASE-QUINOA", ProductCategory.CEREAIS_E_GRAOS, "QUINOA", 1),
    _r("CERE-BASE-CHIA", ProductCategory.CEREAIS_E_GRAOS, "CHIA", 1),
    _r("CERE-BASE-LINHACA", ProductCategory.CEREAIS_E_GRAOS, "LINHACA", 1),
    _r("CERE-BASE-GRANOLA", ProductCategory.CEREAIS_E_GRAOS, "GRANOLA", 1),
    _r("CERE-BASE-FUBA", ProductCategory.CEREAIS_E_GRAOS, "FUBA", 1),
    _r("CERE-BASE-ERVILHA", ProductCategory.CEREAIS_E_GRAOS, "ERVILHA", 1),
    # ------------------------------------------------------------------
    # 5. BEBIDAS
    # ------------------------------------------------------------------
    _r("BEBI-COMP-AGUA-MINERAL", ProductCategory.BEBIDAS, "AGUA MINERAL", 3),
    _r("BEBI-COMP-AGUA-COM-GAS", ProductCategory.BEBIDAS, "AGUA COM GAS", 3),
    _r("BEBI-COMP-AGUA-DE-COCO", ProductCategory.BEBIDAS, "AGUA DE COCO", 3),
    _r("BEBI-COMP-AGUA-COCO", ProductCategory.BEBIDAS, "AGUA COCO", 3),
    _r("BEBI-COMP-SUCO-INTEGRAL", ProductCategory.BEBIDAS, "SUCO INTEGRAL", 3),
    _r("BEBI-COMP-CAFE-TORRADO", ProductCategory.BEBIDAS, "CAFE TORRADO", 3),
    _r("BEBI-COMP-CAFE-MOIDO", ProductCategory.BEBIDAS, "CAFE MOIDO", 3),
    _r("BEBI-COMP-CAFE-SOLUVEL", ProductCategory.BEBIDAS, "CAFE SOLUVEL", 3),
    _r("BEBI-COMP-ERVA-MATE", ProductCategory.BEBIDAS, "ERVA MATE", 3),
    _r("BEBI-COMP-BEBIDA-DE-SOJA", ProductCategory.BEBIDAS, "BEBIDA DE SOJA", 3),
    _r("BEBI-COMP-LEITE-DE-AVEIA", ProductCategory.BEBIDAS, "LEITE DE AVEIA", 3),
    _r("BEBI-COMP-CHA-MATE", ProductCategory.BEBIDAS, "CHA MATE", 3),
    _r("BEBI-COMP-CHA-VERDE", ProductCategory.BEBIDAS, "CHA VERDE", 3),
    _r("BEBI-COMP-CHA-CAMOMILA", ProductCategory.BEBIDAS, "CHA CAMOMILA", 3),
    _r("BEBI-COMP-CHA-DE-CAMOMILA", ProductCategory.BEBIDAS, "CHA DE CAMOMILA", 3),
    _r("BEBI-HEAD-REFRIGERANTE", ProductCategory.BEBIDAS, "REFRIGERANTE", 2),
    _r("BEBI-HEAD-CERVEJA", ProductCategory.BEBIDAS, "CERVEJA", 2),
    _r("BEBI-HEAD-SUCO", ProductCategory.BEBIDAS, "SUCO", 2),
    _r("BEBI-HEAD-NECTAR", ProductCategory.BEBIDAS, "NECTAR", 2),
    _r("BEBI-HEAD-ENERGETICO", ProductCategory.BEBIDAS, "ENERGETICO", 2),
    _r("BEBI-HEAD-ISOTONICO", ProductCategory.BEBIDAS, "ISOTONICO", 2),
    _r("BEBI-HEAD-VINHO", ProductCategory.BEBIDAS, "VINHO", 2),
    _r("BEBI-HEAD-ESPUMANTE", ProductCategory.BEBIDAS, "ESPUMANTE", 2),
    _r("BEBI-HEAD-VODKA", ProductCategory.BEBIDAS, "VODKA", 2),
    _r("BEBI-HEAD-WHISKY", ProductCategory.BEBIDAS, "WHISKY", 2),
    _r("BEBI-BASE-CAFE", ProductCategory.BEBIDAS, "CAFE", 1),
    _r("BEBI-BASE-CHA", ProductCategory.BEBIDAS, "CHA", 1),
    # ------------------------------------------------------------------
    # 6. PRODUTOS INDUSTRIALIZADOS
    # ------------------------------------------------------------------
    _r("INDU-COMP-MACARRAO-INSTANTANEO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "MACARRAO INSTANTANEO", 3),
    _r("INDU-COMP-MACARRAO-ESPAGUETE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "MACARRAO ESPAGUETE", 3),
    _r("INDU-COMP-MACARRAO-PARAFUSO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "MACARRAO PARAFUSO", 3),
    _r("INDU-COMP-MOLHO-DE-TOMATE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "MOLHO DE TOMATE", 3),
    _r("INDU-COMP-MOLHO-TOMATE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "MOLHO TOMATE", 3),
    _r("INDU-COMP-EXTRATO-DE-TOMATE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "EXTRATO DE TOMATE", 3),
    _r("INDU-COMP-EXTRATO-TOMATE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "EXTRATO TOMATE", 3),
    _r("INDU-COMP-LEITE-DE-COCO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "LEITE DE COCO", 3),
    _r("INDU-COMP-LEITE-COCO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "LEITE COCO", 3),
    _r("INDU-COMP-PAO-DE-FORMA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "PAO DE FORMA", 3),
    _r("INDU-COMP-PAO-FORMA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "PAO FORMA", 3),
    _r("INDU-COMP-PAO-DE-QUEIJO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "PAO DE QUEIJO", 3),
    _r("INDU-COMP-PAO-QUEIJO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "PAO QUEIJO", 3),
    _r("INDU-COMP-CALDO-DE-CARNE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "CALDO DE CARNE", 3),
    _r("INDU-COMP-CALDO-CARNE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "CALDO CARNE", 3),
    _r("INDU-COMP-CALDO-DE-GALINHA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "CALDO DE GALINHA", 3),
    _r("INDU-COMP-CALDO-GALINHA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "CALDO GALINHA", 3),
    _r("INDU-COMP-OLEO-DE-SOJA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "OLEO DE SOJA", 3),
    _r("INDU-COMP-OLEO-SOJA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "OLEO SOJA", 3),
    _r("INDU-COMP-AZEITE-DE-OLIVA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "AZEITE DE OLIVA", 3),
    _r("INDU-COMP-AZEITE-OLIVA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "AZEITE OLIVA", 3),
    _r("INDU-COMP-ACUCAR-REFINADO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "ACUCAR REFINADO", 3),
    _r("INDU-COMP-ACUCAR-CRISTAL", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "ACUCAR CRISTAL", 3),
    _r("INDU-COMP-SAL-REFINADO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "SAL REFINADO", 3),
    _r("INDU-COMP-SAL-GROSSO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "SAL GROSSO", 3),
    _r("INDU-COMP-BISCOITO-RECHEADO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "BISCOITO RECHEADO", 3),
    _r("INDU-COMP-BATATA-PALHA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "BATATA PALHA", 3),
    _r("INDU-HEAD-BISCOITO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "BISCOITO", 2),
    _r("INDU-HEAD-BOLACHA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "BOLACHA", 2),
    _r("INDU-HEAD-CHOCOLATE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "CHOCOLATE", 2),
    _r("INDU-HEAD-ACHOCOLATADO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "ACHOCOLATADO", 2),
    _r("INDU-HEAD-SORVETE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "SORVETE", 2),
    _r("INDU-HEAD-SALGADINHO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "SALGADINHO", 2),
    _r("INDU-HEAD-MAIONESE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "MAIONESE", 2),
    _r("INDU-HEAD-KETCHUP", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "KETCHUP", 2),
    _r("INDU-HEAD-MOSTARDA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "MOSTARDA", 2),
    _r("INDU-HEAD-MARGARINA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "MARGARINA", 2),
    _r("INDU-HEAD-MACARRAO", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "MACARRAO", 2),
    _r("INDU-HEAD-LASANHA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "LASANHA", 3),
    _r("INDU-HEAD-PIZZA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "PIZZA", 3),
    _r("INDU-HEAD-NUGGETS", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "NUGGETS", 2),
    _r("INDU-HEAD-GELATINA", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "GELATINA", 2),
    _r("INDU-BASE-ACUCAR", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "ACUCAR", 1),
    _r("INDU-BASE-VINAGRE", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, "VINAGRE", 1),
    # ------------------------------------------------------------------
    # 7. LIMPEZA
    # ------------------------------------------------------------------
    _r("LIMP-COMP-DETERGENTE-LIQUIDO", ProductCategory.LIMPEZA, "DETERGENTE LIQUIDO", 3),
    _r("LIMP-COMP-DETERGENTE-NEUTRO", ProductCategory.LIMPEZA, "DETERGENTE NEUTRO", 3),
    _r("LIMP-COMP-SABAO-EM-PO", ProductCategory.LIMPEZA, "SABAO EM PO", 3),
    _r("LIMP-COMP-SABAO-PO", ProductCategory.LIMPEZA, "SABAO PO", 3),
    _r("LIMP-COMP-SABAO-LIQUIDO", ProductCategory.LIMPEZA, "SABAO LIQUIDO", 3),
    _r("LIMP-COMP-SAB-LIQ-ROUPAS", ProductCategory.LIMPEZA, "SAB LIQ ROUPAS", 3),
    _r("LIMP-COMP-SAB-LIQ-ROUPA", ProductCategory.LIMPEZA, "SAB LIQ ROUPA", 3),
    _r("LIMP-COMP-LAVA-ROUPAS", ProductCategory.LIMPEZA, "LAVA ROUPAS", 3),
    _r("LIMP-COMP-LAVA-LOUCAS", ProductCategory.LIMPEZA, "LAVA LOUCAS", 3),
    _r("LIMP-COMP-AGUA-SANITARIA", ProductCategory.LIMPEZA, "AGUA SANITARIA", 3),
    _r("LIMP-COMP-LIMPADOR-MULTIUSO", ProductCategory.LIMPEZA, "LIMPADOR MULTIUSO", 3),
    _r("LIMP-COMP-AMACIANTE-ROUPAS", ProductCategory.LIMPEZA, "AMACIANTE ROUPAS", 3),
    _r("LIMP-COMP-AMACIANTE-CONCENTRADO", ProductCategory.LIMPEZA, "AMACIANTE CONCENTRADO", 3),
    _r("LIMP-COMP-PALHA-DE-ACO", ProductCategory.LIMPEZA, "PALHA DE ACO", 3),
    _r("LIMP-COMP-PALHA-ACO", ProductCategory.LIMPEZA, "PALHA ACO", 3),
    _r("LIMP-COMP-LA-DE-ACO", ProductCategory.LIMPEZA, "LA DE ACO", 3),
    _r("LIMP-COMP-ESPONJA-DUPLA-FACE", ProductCategory.LIMPEZA, "ESPONJA DUPLA FACE", 3),
    _r("LIMP-COMP-SACO-PARA-LIXO", ProductCategory.LIMPEZA, "SACO PARA LIXO", 3),
    _r("LIMP-COMP-SACO-DE-LIXO", ProductCategory.LIMPEZA, "SACO DE LIXO", 3),
    _r("LIMP-COMP-SACO-LIXO", ProductCategory.LIMPEZA, "SACO LIXO", 3),
    _r("LIMP-COMP-PAPEL-TOALHA", ProductCategory.LIMPEZA, "PAPEL TOALHA", 3),
    _r("LIMP-COMP-LUVA-LATEX", ProductCategory.LIMPEZA, "LUVA LATEX", 3),
    _r("LIMP-HEAD-DETERGENTE", ProductCategory.LIMPEZA, "DETERGENTE", 2),
    _r("LIMP-HEAD-DESINFETANTE", ProductCategory.LIMPEZA, "DESINFETANTE", 2),
    _r("LIMP-HEAD-AMACIANTE", ProductCategory.LIMPEZA, "AMACIANTE", 2),
    _r("LIMP-HEAD-ALVEJANTE", ProductCategory.LIMPEZA, "ALVEJANTE", 2),
    _r("LIMP-HEAD-DESENGORDURANTE", ProductCategory.LIMPEZA, "DESENGORDURANTE", 2),
    _r("LIMP-HEAD-SAPONACEO", ProductCategory.LIMPEZA, "SAPONACEO", 2),
    _r("LIMP-HEAD-INSETICIDA", ProductCategory.LIMPEZA, "INSETICIDA", 2),
    # ------------------------------------------------------------------
    # 8. HIGIENE PESSOAL
    # ------------------------------------------------------------------
    _r("HIGI-COMP-PAPEL-HIGIENICO", ProductCategory.HIGIENE_PESSOAL, "PAPEL HIGIENICO", 3),
    _r("HIGI-COMP-CREME-DENTAL", ProductCategory.HIGIENE_PESSOAL, "CREME DENTAL", 3),
    _r("HIGI-COMP-PASTA-DE-DENTE", ProductCategory.HIGIENE_PESSOAL, "PASTA DE DENTE", 3),
    _r("HIGI-COMP-ESCOVA-DENTAL", ProductCategory.HIGIENE_PESSOAL, "ESCOVA DENTAL", 3),
    _r("HIGI-COMP-ESCOVA-DE-DENTE", ProductCategory.HIGIENE_PESSOAL, "ESCOVA DE DENTE", 3),
    _r("HIGI-COMP-FIO-DENTAL", ProductCategory.HIGIENE_PESSOAL, "FIO DENTAL", 3),
    _r("HIGI-COMP-ENXAGUANTE-BUCAL", ProductCategory.HIGIENE_PESSOAL, "ENXAGUANTE BUCAL", 3),
    _r("HIGI-COMP-ABSORVENTE-HIGIENICO", ProductCategory.HIGIENE_PESSOAL, "ABSORVENTE HIGIENICO", 3),
    _r("HIGI-COMP-SABONETE-LIQUIDO", ProductCategory.HIGIENE_PESSOAL, "SABONETE LIQUIDO", 3),
    _r("HIGI-COMP-SAB-LIQ-CORPORAL", ProductCategory.HIGIENE_PESSOAL, "SAB LIQ CORPORAL", 3),
    _r("HIGI-COMP-SAB-LIQ-INTIMO", ProductCategory.HIGIENE_PESSOAL, "SAB LIQ INTIMO", 3),
    _r("HIGI-COMP-SHAMPOO-ANTICASPA", ProductCategory.HIGIENE_PESSOAL, "SHAMPOO ANTICASPA", 3),
    _r("HIGI-COMP-LENCO-UMEDECIDO", ProductCategory.HIGIENE_PESSOAL, "LENCO UMEDECIDO", 3),
    _r("HIGI-COMP-HASTES-FLEXIVEIS", ProductCategory.HIGIENE_PESSOAL, "HASTES FLEXIVEIS", 3),
    _r("HIGI-COMP-FRALDA-DESCARTAVEL", ProductCategory.HIGIENE_PESSOAL, "FRALDA DESCARTAVEL", 3),
    _r("HIGI-HEAD-SHAMPOO", ProductCategory.HIGIENE_PESSOAL, "SHAMPOO", 2),
    _r("HIGI-HEAD-CONDICIONADOR", ProductCategory.HIGIENE_PESSOAL, "CONDICIONADOR", 2),
    _r("HIGI-HEAD-SABONETE", ProductCategory.HIGIENE_PESSOAL, "SABONETE", 2),
    _r("HIGI-HEAD-DESODORANTE", ProductCategory.HIGIENE_PESSOAL, "DESODORANTE", 2),
    _r("HIGI-HEAD-COTONETE", ProductCategory.HIGIENE_PESSOAL, "COTONETE", 2),
    # ------------------------------------------------------------------
    # 9. OUTROS (exclusivamente regras positivas e justificadas)
    # ------------------------------------------------------------------
    _r("OUTR-COMP-RACAO-CAES", ProductCategory.OUTROS, "RACAO CAES", 3),
    _r("OUTR-COMP-RACAO-PARA-CAES", ProductCategory.OUTROS, "RACAO PARA CAES", 3),
    _r("OUTR-COMP-RACAO-GATOS", ProductCategory.OUTROS, "RACAO GATOS", 3),
    _r("OUTR-COMP-RACAO-PARA-GATOS", ProductCategory.OUTROS, "RACAO PARA GATOS", 3),
    _r("OUTR-COMP-PILHA-ALCALINA", ProductCategory.OUTROS, "PILHA ALCALINA", 3),
    _r("OUTR-COMP-LAMPADA-LED", ProductCategory.OUTROS, "LAMPADA LED", 3),
    _r("OUTR-COMP-CARVAO-VEGETAL", ProductCategory.OUTROS, "CARVAO VEGETAL", 3),
    _r("OUTR-COMP-VELA-ANIVERSARIO", ProductCategory.OUTROS, "VELA ANIVERSARIO", 3),
    _r("OUTR-COMP-CADERNO-UNIVERSITARIO", ProductCategory.OUTROS, "CADERNO UNIVERSITARIO", 3),
    _r("OUTR-COMP-PAPEL-ALUMINIO", ProductCategory.OUTROS, "PAPEL ALUMINIO", 3),
    _r("OUTR-COMP-FILME-PVC", ProductCategory.OUTROS, "FILME PVC", 3),
    _r("OUTR-HEAD-RACAO", ProductCategory.OUTROS, "RACAO", 2),
    _r("OUTR-HEAD-LAMPADA", ProductCategory.OUTROS, "LAMPADA", 2),
    _r("OUTR-HEAD-PILHA", ProductCategory.OUTROS, "PILHA", 2),
    _r("OUTR-HEAD-ISQUEIRO", ProductCategory.OUTROS, "ISQUEIRO", 2),
    _r("OUTR-HEAD-CADERNO", ProductCategory.OUTROS, "CADERNO", 2),
)


def _contains_token_sequence(
    tokens: tuple[str, ...],
    pattern: tuple[str, ...],
) -> bool:
    pat_len = len(pattern)
    if pat_len == 0 or pat_len > len(tokens):
        return False
    return any(
        tokens[i : i + pat_len] == pattern for i in range(len(tokens) - pat_len + 1)
    )


def _count_informative_tokens(tokens: tuple[str, ...]) -> int:
    count = 0
    for tok in tokens:
        if tok in _STOPWORD_TOKENS:
            continue
        if _MEASUREMENT_TOKEN_RE.fullmatch(tok):
            continue
        count += 1
    return count


class DeterministicCategorizer:
    """Classificador determinístico auditável baseado em regras léxicas e precedência."""

    def __init__(
        self,
        *,
        rules: tuple[CategorizationRule, ...] = _DEFAULT_RULES,
        ambiguity_rules: tuple[AmbiguityRule, ...] = _AMBIGUITY_RULES,
        classifier_version: str = DETERMINISTIC_CLASSIFIER_VERSION,
    ) -> None:
        if not isinstance(classifier_version, str) or not classifier_version.strip():
            raise ValueError("classifier_version deve ser uma string não vazia.")
        if not isinstance(rules, tuple) or not all(
            isinstance(r, CategorizationRule) for r in rules
        ):
            raise TypeError("rules deve ser uma tupla de CategorizationRule.")
        if not isinstance(ambiguity_rules, tuple) or not all(
            isinstance(ar, AmbiguityRule) for ar in ambiguity_rules
        ):
            raise TypeError("ambiguity_rules deve ser uma tupla de AmbiguityRule.")

        self._rules = rules
        self._ambiguity_rules = ambiguity_rules
        self._version = classifier_version.strip()

    @property
    def classifier_version(self) -> str:
        """Versão identificadora do conjunto de regras determinísticas."""
        return self._version

    def classify(self, item: NFCeItem) -> ProductCategorizationResult:
        """Classifica um `NFCeItem` sem modificá-lo e sem recorrer a IA ou rede."""
        if not isinstance(item, NFCeItem):
            raise TypeError(
                f"item deve ser uma instância válida de NFCeItem, recebeu {type(item).__name__}."
            )

        norm = normalize_fiscal_description(item.description)
        tokens = norm.tokens

        if not tokens or _count_informative_tokens(tokens) == 0:
            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.UNCLASSIFIED,
                method=CategorizationMethod.NONE,
                confidence=ConfidenceLevel.LOW,
                justification=(
                    "Descrição fiscal sem termos nominais suficientes para classificação."
                ),
                classifier_version=self._version,
            )

        # 1) Contextos explícitos de homônimos não alimentares (ex.: vestuário)
        for non_food_seq in _NON_FOOD_HOMONYM_CONTEXTS:
            if _contains_token_sequence(tokens, non_food_seq):
                return ProductCategorizationResult(
                    category=None,
                    status=CategorizationStatus.UNCLASSIFIED,
                    method=CategorizationMethod.NONE,
                    confidence=ConfidenceLevel.LOW,
                    justification=(
                        f"Contexto de homônimo não alimentar identificado: "
                        f"'{' '.join(non_food_seq)}'."
                    ),
                    classifier_version=self._version,
                )

        # 2) Regras explícitas de agrupamento multi-categoria que bloqueiam categoria única
        for amb_rule in self._ambiguity_rules:
            if amb_rule.blocks_single_category and _contains_token_sequence(
                tokens, amb_rule.pattern
            ):
                return ProductCategorizationResult(
                    category=None,
                    status=CategorizationStatus.AMBIGUOUS,
                    method=CategorizationMethod.DETERMINISTIC_RULE,
                    confidence=ConfidenceLevel.LOW,
                    justification=f"Regra {amb_rule.rule_id}: {amb_rule.reason}",
                    classifier_version=self._version,
                )

        # 2) Coleta todas as ocorrências em fronteiras exatas de tokens
        raw_matches = self._find_all_matches(tokens)

        # 3) Remove correspondências integralmente cobertas por termos compostos mais específicos
        surviving_matches = self._filter_subsumed_matches(raw_matches)

        if not surviving_matches:
            for amb_rule in self._ambiguity_rules:
                if not amb_rule.blocks_single_category and _contains_token_sequence(
                    tokens, amb_rule.pattern
                ):
                    return ProductCategorizationResult(
                        category=None,
                        status=CategorizationStatus.AMBIGUOUS,
                        method=CategorizationMethod.DETERMINISTIC_RULE,
                        confidence=ConfidenceLevel.LOW,
                        justification=f"Regra {amb_rule.rule_id}: {amb_rule.reason}",
                        classifier_version=self._version,
                    )

            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.UNCLASSIFIED,
                method=CategorizationMethod.NONE,
                confidence=ConfidenceLevel.LOW,
                justification=(
                    "Nenhuma regra determinística aplicável à descrição normalizada."
                ),
                classifier_version=self._version,
            )

        # 4) Resolução por especificidade máxima e verificação de conflito entre categorias
        max_specificity = max(m.rule.specificity for m in surviving_matches)
        top_matches = [
            m for m in surviving_matches if m.rule.specificity == max_specificity
        ]
        top_categories = {m.rule.category for m in top_matches}

        if len(top_categories) > 1:
            ordered_conflicts = sorted(
                top_matches,
                key=lambda m: (m.start_idx, m.rule.category.value, m.rule.rule_id),
            )
            seen_cats: set[ProductCategory] = set()
            conflict_parts: list[str] = []
            for match in ordered_conflicts:
                if match.rule.category not in seen_cats:
                    seen_cats.add(match.rule.category)
                    conflict_parts.append(
                        f"{match.rule.rule_id} ('{' '.join(match.rule.pattern)}' -> "
                        f"{match.rule.category.value})"
                    )

            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.AMBIGUOUS,
                method=CategorizationMethod.DETERMINISTIC_RULE,
                confidence=ConfidenceLevel.LOW,
                justification=(
                    f"Conflito sem resolução inequívoca entre categorias de mesma "
                    f"especificidade ({max_specificity}): {'; '.join(conflict_parts)}."
                ),
                classifier_version=self._version,
            )

        winning_category = top_matches[0].rule.category
        best_match = max(
            top_matches,
            key=lambda m: (m.rule.specificity, len(m.rule.pattern), -m.start_idx),
        )

        # Se o produto principal é um alimento preparado/padaria não mapeado em regra
        # própria (ex.: PIPOCA, PASTEL, CROISSANT, PAO, BOLO), não classificar pelo
        # ingrediente, sabor ou recheio posterior.
        first_info_idx = next(
            (
                i
                for i, tok in enumerate(tokens)
                if tok not in _STOPWORD_TOKENS and not _MEASUREMENT_TOKEN_RE.fullmatch(tok)
            ),
            None,
        )
        if (
            first_info_idx is not None
            and tokens[first_info_idx] in _UNMAPPED_PREPARED_HEADS
            and not any(
                m.start_idx <= first_info_idx < m.end_idx for m in top_matches
            )
        ):
            return ProductCategorizationResult(
                category=None,
                status=CategorizationStatus.UNCLASSIFIED,
                method=CategorizationMethod.NONE,
                confidence=ConfidenceLevel.LOW,
                justification=(
                    f"Produto principal '{tokens[first_info_idx]}' não possui regra "
                    "determinística própria; ingrediente/sabor posterior ignorado."
                ),
                classifier_version=self._version,
            )

        lower_cross_matches = [
            m for m in surviving_matches if m.rule.category is not winning_category
        ]

        informative_count = _count_informative_tokens(tokens)
        if not lower_cross_matches and (
            max_specificity >= 3
            or (max_specificity == 2 and informative_count >= 2)
        ):
            confidence = ConfidenceLevel.HIGH
        else:
            confidence = ConfidenceLevel.MEDIUM

        justification = self._build_classified_justification(
            best_match=best_match,
            winning_category=winning_category,
            expansions=norm.expansions_applied,
            lower_cross_matches=lower_cross_matches,
        )

        return ProductCategorizationResult(
            category=winning_category,
            status=CategorizationStatus.CLASSIFIED,
            method=CategorizationMethod.DETERMINISTIC_RULE,
            confidence=confidence,
            justification=justification,
            classifier_version=self._version,
        )

    def _find_all_matches(self, tokens: tuple[str, ...]) -> list[_RuleMatch]:
        matches: list[_RuleMatch] = []
        total_tokens = len(tokens)
        for rule in self._rules:
            pat_len = len(rule.pattern)
            if pat_len > total_tokens:
                continue
            for start in range(total_tokens - pat_len + 1):
                if tokens[start : start + pat_len] == rule.pattern:
                    matches.append(
                        _RuleMatch(
                            rule=rule,
                            start_idx=start,
                            end_idx=start + pat_len,
                        )
                    )
        return matches

    @staticmethod
    def _filter_subsumed_matches(matches: list[_RuleMatch]) -> list[_RuleMatch]:
        surviving: list[_RuleMatch] = []
        for candidate in matches:
            cand_rank = (len(candidate.rule.pattern), candidate.rule.specificity)
            is_subsumed = False
            for other in matches:
                if other is candidate:
                    continue
                other_rank = (len(other.rule.pattern), other.rule.specificity)
                spans_subsumed = (
                    other.start_idx <= candidate.start_idx
                    and other.end_idx >= candidate.end_idx
                    and other_rank > cand_rank
                )
                vocabulary_subsumed = (
                    other.rule.specificity > candidate.rule.specificity
                    and len(other.rule.pattern) > len(candidate.rule.pattern)
                    and set(candidate.rule.pattern).issubset(other.rule.pattern)
                )
                if spans_subsumed or vocabulary_subsumed:
                    is_subsumed = True
                    break
            if not is_subsumed:
                surviving.append(candidate)
        return surviving

    @staticmethod
    def _build_classified_justification(
        *,
        best_match: _RuleMatch,
        winning_category: ProductCategory,
        expansions: tuple[str, ...],
        lower_cross_matches: list[_RuleMatch],
    ) -> str:
        parts = [
            f"Regra {best_match.rule.rule_id} (especificidade {best_match.rule.specificity}): "
            f"termo '{' '.join(best_match.rule.pattern)}' -> '{winning_category.value}'."
        ]
        if expansions:
            parts.append(f"Expansões fiscais: {', '.join(expansions)}.")
        if lower_cross_matches:
            secondary = sorted(
                lower_cross_matches,
                key=lambda m: (-m.rule.specificity, m.start_idx),
            )[0]
            parts.append(
                f"Precedência aplicada sobre termo secundário {secondary.rule.rule_id} "
                f"('{' '.join(secondary.rule.pattern)}')."
            )
        return " ".join(parts)
