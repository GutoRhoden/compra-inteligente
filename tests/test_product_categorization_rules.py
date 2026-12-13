"""Testes determinísticos e offline para a Subetapa 4.3.1 (modelos e regras de categorização)."""

from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import FrozenInstanceError
from decimal import Decimal
from pathlib import Path

import pytest

from src.models.nfce_document import DataProvenance, NFCeItem
from src.models.product_categorization import (
    CategorizationMethod,
    CategorizationStatus,
    ConfidenceLevel,
    ProductCategorizationResult,
    ProductCategory,
)
from src.services.deterministic_categorizer import (
    DETERMINISTIC_CLASSIFIER_VERSION,
    _DEFAULT_RULES,
    CategorizationRule,
    DeterministicCategorizer,
    normalize_fiscal_description,
)


def _item(
    description: str,
    *,
    code: str | None = "1001",
    ean: str | None = "7890000000011",
    quantity: Decimal | None = Decimal("1.000"),
    unit: str | None = "UN",
    unit_price: Decimal | None = Decimal("12.50"),
    total_price: Decimal | None = Decimal("12.50"),
    discount_amount: Decimal | None = Decimal("0.00"),
) -> NFCeItem:
    return NFCeItem(
        description=description,
        item_number=1,
        code=code,
        ean=ean,
        quantity=quantity,
        unit=unit,
        unit_price=unit_price,
        total_price=total_price,
        discount_amount=discount_amount,
        field_provenance={
            "description": DataProvenance.EXTRACTED_HTML,
            "total_price": DataProvenance.EXTRACTED_HTML,
        },
    )


# ---------------------------------------------------------------------------
# 1. Isolamento arquitetural e integridade da tabela de regras
# ---------------------------------------------------------------------------


def test_categorization_modules_respect_layer_isolation_and_no_asserts() -> None:
    root_dir = Path(__file__).resolve().parents[1]
    targets = [
        root_dir / "src" / "models" / "product_categorization.py",
        root_dir / "src" / "services" / "deterministic_categorizer.py",
    ]
    forbidden_roots = {
        "sqlite3",
        "requests",
        "google",
        "streamlit",
        "cv2",
        "zxingcpp",
        "bs4",
    }

    for file_path in targets:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[0] not in forbidden_roots
            elif isinstance(node, ast.Assert):
                pytest.fail(f"{file_path.name} não deve utilizar 'assert' em produção.")


def test_default_rule_table_has_unique_ids_unique_patterns_and_covers_all_9_categories() -> None:
    rule_ids = [r.rule_id for r in _DEFAULT_RULES]
    assert len(rule_ids) == len(set(rule_ids))

    patterns = [r.pattern for r in _DEFAULT_RULES]
    assert len(patterns) == len(set(patterns))

    covered_categories = {r.category for r in _DEFAULT_RULES}
    assert covered_categories == set(ProductCategory)
    assert len(ProductCategory) == 9


# ---------------------------------------------------------------------------
# 2. Modelos e invariantes de ProductCategorizationResult
# ---------------------------------------------------------------------------


def test_product_categorization_result_valid_combinations_and_immutability() -> None:
    classified = ProductCategorizationResult(
        category=ProductCategory.LATICINIOS,
        status=CategorizationStatus.CLASSIFIED,
        method=CategorizationMethod.DETERMINISTIC_RULE,
        confidence=ConfidenceLevel.HIGH,
        justification="Regra LATI-COMP-LEITE-UHT.",
        classifier_version="v1",
    )
    assert classified.category is ProductCategory.LATICINIOS

    with pytest.raises(FrozenInstanceError):
        classified.confidence = ConfidenceLevel.LOW  # type: ignore[misc]

    ambiguous = ProductCategorizationResult(
        category=None,
        status=CategorizationStatus.AMBIGUOUS,
        method=CategorizationMethod.DETERMINISTIC_RULE,
        confidence=ConfidenceLevel.LOW,
        justification="Conflito entre duas categorias.",
        classifier_version="v1",
    )
    assert ambiguous.category is None

    unclassified = ProductCategorizationResult(
        category=None,
        status=CategorizationStatus.UNCLASSIFIED,
        method=CategorizationMethod.NONE,
        confidence=ConfidenceLevel.LOW,
        justification=None,
        classifier_version="v1",
    )
    assert unclassified.status is CategorizationStatus.UNCLASSIFIED

    semantic_unclassified = ProductCategorizationResult(
        category=None,
        status=CategorizationStatus.UNCLASSIFIED,
        method=CategorizationMethod.GEMINI_SEMANTIC,
        confidence=ConfidenceLevel.LOW,
        justification="Modelo semântico sem confiança suficiente.",
        classifier_version="gemini-v1",
    )
    assert semantic_unclassified.method is CategorizationMethod.GEMINI_SEMANTIC

    fallback_unavail = ProductCategorizationResult(
        category=None,
        status=CategorizationStatus.FALLBACK_UNAVAILABLE,
        method=CategorizationMethod.NONE,
        confidence=ConfidenceLevel.LOW,
        justification="Serviço semântico indisponível.",
        classifier_version="v1",
    )
    assert fallback_unavail.status is CategorizationStatus.FALLBACK_UNAVAILABLE


@pytest.mark.parametrize(
    ("kwargs", "expected_exc"),
    [
        # CLASSIFIED sem categoria
        (
            {
                "category": None,
                "status": CategorizationStatus.CLASSIFIED,
                "method": CategorizationMethod.DETERMINISTIC_RULE,
                "confidence": ConfidenceLevel.HIGH,
                "justification": "Regra X",
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # CLASSIFIED com method=NONE
        (
            {
                "category": ProductCategory.BEBIDAS,
                "status": CategorizationStatus.CLASSIFIED,
                "method": CategorizationMethod.NONE,
                "confidence": ConfidenceLevel.HIGH,
                "justification": "Regra X",
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # CLASSIFIED com confidence=LOW
        (
            {
                "category": ProductCategory.BEBIDAS,
                "status": CategorizationStatus.CLASSIFIED,
                "method": CategorizationMethod.DETERMINISTIC_RULE,
                "confidence": ConfidenceLevel.LOW,
                "justification": "Regra X",
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # CLASSIFIED sem justificativa
        (
            {
                "category": ProductCategory.BEBIDAS,
                "status": CategorizationStatus.CLASSIFIED,
                "method": CategorizationMethod.DETERMINISTIC_RULE,
                "confidence": ConfidenceLevel.MEDIUM,
                "justification": None,
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # Justificativa apenas com espaços
        (
            {
                "category": ProductCategory.BEBIDAS,
                "status": CategorizationStatus.CLASSIFIED,
                "method": CategorizationMethod.DETERMINISTIC_RULE,
                "confidence": ConfidenceLevel.MEDIUM,
                "justification": "   ",
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # AMBIGUOUS com categoria preenchida
        (
            {
                "category": ProductCategory.OUTROS,
                "status": CategorizationStatus.AMBIGUOUS,
                "method": CategorizationMethod.DETERMINISTIC_RULE,
                "confidence": ConfidenceLevel.LOW,
                "justification": "Conflito",
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # AMBIGUOUS com method=NONE
        (
            {
                "category": None,
                "status": CategorizationStatus.AMBIGUOUS,
                "method": CategorizationMethod.NONE,
                "confidence": ConfidenceLevel.LOW,
                "justification": "Conflito",
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # AMBIGUOUS sem justificativa
        (
            {
                "category": None,
                "status": CategorizationStatus.AMBIGUOUS,
                "method": CategorizationMethod.DETERMINISTIC_RULE,
                "confidence": ConfidenceLevel.LOW,
                "justification": None,
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # UNCLASSIFIED com categoria preenchida
        (
            {
                "category": ProductCategory.OUTROS,
                "status": CategorizationStatus.UNCLASSIFIED,
                "method": CategorizationMethod.NONE,
                "confidence": ConfidenceLevel.LOW,
                "justification": None,
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # UNCLASSIFIED com method != NONE
        (
            {
                "category": None,
                "status": CategorizationStatus.UNCLASSIFIED,
                "method": CategorizationMethod.DETERMINISTIC_RULE,
                "confidence": ConfidenceLevel.LOW,
                "justification": "Sem match",
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # UNCLASSIFIED com confidence=HIGH
        (
            {
                "category": None,
                "status": CategorizationStatus.UNCLASSIFIED,
                "method": CategorizationMethod.NONE,
                "confidence": ConfidenceLevel.HIGH,
                "justification": None,
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # FALLBACK_UNAVAILABLE com method=GEMINI_SEMANTIC
        (
            {
                "category": None,
                "status": CategorizationStatus.FALLBACK_UNAVAILABLE,
                "method": CategorizationMethod.GEMINI_SEMANTIC,
                "confidence": ConfidenceLevel.LOW,
                "justification": "Timeout",
                "classifier_version": "v1",
            },
            ValueError,
        ),
        # classifier_version vazia
        (
            {
                "category": None,
                "status": CategorizationStatus.UNCLASSIFIED,
                "method": CategorizationMethod.NONE,
                "confidence": ConfidenceLevel.LOW,
                "justification": None,
                "classifier_version": "  ",
            },
            ValueError,
        ),
        # Tipos inválidos
        (
            {
                "category": "Bebidas",
                "status": CategorizationStatus.CLASSIFIED,
                "method": CategorizationMethod.DETERMINISTIC_RULE,
                "confidence": ConfidenceLevel.HIGH,
                "justification": "Regra",
                "classifier_version": "v1",
            },
            TypeError,
        ),
        (
            {
                "category": None,
                "status": "unclassified",
                "method": CategorizationMethod.NONE,
                "confidence": ConfidenceLevel.LOW,
                "justification": None,
                "classifier_version": "v1",
            },
            TypeError,
        ),
    ],
)
def test_product_categorization_result_rejects_contradictory_or_invalid_inputs(
    kwargs: dict[str, object],
    expected_exc: type[Exception],
) -> None:
    with pytest.raises(expected_exc):
        ProductCategorizationResult(**kwargs)  # type: ignore[arg-type]


def test_categorization_rule_validation() -> None:
    with pytest.raises(ValueError, match="specificity"):
        CategorizationRule("ID-1", ProductCategory.BEBIDAS, ("CAFE",), 4)
    with pytest.raises(ValueError, match="pattern"):
        CategorizationRule("ID-2", ProductCategory.BEBIDAS, ("cafe",), 1)


# ---------------------------------------------------------------------------
# 3. Normalização de descrições fiscais
# ---------------------------------------------------------------------------


def test_normalize_fiscal_description_handles_accents_punctuation_and_abbreviations() -> None:
    raw = "  Papel-Hig.Need/60m   (Folha-Dupla)  "
    norm = normalize_fiscal_description(raw)

    assert norm.original == raw
    assert norm.normalized == "PAPEL HIGIENICO NEED 60M FOLHA DUPLA"
    assert norm.tokens == ("PAPEL", "HIGIENICO", "NEED", "60M", "FOLHA", "DUPLA")
    assert norm.expansions_applied == ("PAPEL HIG -> PAPEL HIGIENICO",)


def test_normalize_fiscal_description_does_not_corrupt_regular_words_or_ambiguous_abbreviations() -> None:
    # 'REFRATARIO' não pode sofrer substituição por prefixo 'REFR'
    refratario = normalize_fiscal_description("Assadeira Vidro Refratário 2,5L")
    assert refratario.normalized == "ASSADEIRA VIDRO REFRATARIO 2 5L"
    assert refratario.expansions_applied == ()

    # 'SAB LIQ' não deve ser expandido arbitrariamente para sabão nem sabonete
    sab_liq = normalize_fiscal_description("SAB.LIQ. NEUTRO 500ML")
    assert sab_liq.tokens == ("SAB", "LIQ", "NEUTRO", "500ML")
    assert sab_liq.expansions_applied == ()

    # 'Maçã' perde acento sem virar 'MACARRAO'
    maca = normalize_fiscal_description("Maçã Gala Nacional kg")
    assert maca.tokens == ("MACA", "GALA", "NACIONAL", "KG")

    with pytest.raises(TypeError):
        normalize_fiscal_description(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Classificação determinística nas 9 categorias (descrições claras e abreviações)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "expected_category", "expected_confidence"),
    [
        # 1. Hortifruti
        ("BANANA PRATA KG", ProductCategory.HORTIFRUTI, ConfidenceLevel.HIGH),
        ("Maçã Fuji 1,2kg", ProductCategory.HORTIFRUTI, ConfidenceLevel.HIGH),
        ("BRÓCOLIS NINJA UN", ProductCategory.HORTIFRUTI, ConfidenceLevel.MEDIUM),
        # 2. Carnes e proteínas
        ("COXA SOBRE COXA TEMPE", ProductCategory.CARNES_E_PROTEINAS, ConfidenceLevel.HIGH),
        ("PEITO FGO RESF 1KG", ProductCategory.CARNES_E_PROTEINAS, ConfidenceLevel.HIGH),
        ("CARNE BOV MOIDA 500G", ProductCategory.CARNES_E_PROTEINAS, ConfidenceLevel.HIGH),
        ("LING.TOSCANA SADIA 800G", ProductCategory.CARNES_E_PROTEINAS, ConfidenceLevel.HIGH),
        # 3. Laticínios
        ("LEITE UHT INT. 1L", ProductCategory.LATICINIOS, ConfidenceLevel.HIGH),
        ("QJO MUSS FATIADO 200G", ProductCategory.LATICINIOS, ConfidenceLevel.HIGH),
        ("CR.DE LEITE ITALAC 200G", ProductCategory.LATICINIOS, ConfidenceLevel.HIGH),
        ("IOG GREGO TRADICIONAL 100G", ProductCategory.LATICINIOS, ConfidenceLevel.HIGH),
        # 4. Cereais e grãos
        ("ARROZ PARB. 5KG", ProductCategory.CEREAIS_E_GRAOS, ConfidenceLevel.HIGH),
        ("FEIJ.PRETO NAMORADO 1KG", ProductCategory.CEREAIS_E_GRAOS, ConfidenceLevel.HIGH),
        ("AVEIA FLOC. FINOS 200G", ProductCategory.CEREAIS_E_GRAOS, ConfidenceLevel.HIGH),
        ("FARINHA DE TRIGO VENTURA 1KG", ProductCategory.CEREAIS_E_GRAOS, ConfidenceLevel.HIGH),
        # 5. Bebidas
        ("REFRIG GUARANA ANTARCTICA 2L", ProductCategory.BEBIDAS, ConfidenceLevel.HIGH),
        ("AGUA MIN. S/ GAS 500ML", ProductCategory.BEBIDAS, ConfidenceLevel.HIGH),
        ("CAFÉ TORRADO E MOÍDO 500G", ProductCategory.BEBIDAS, ConfidenceLevel.HIGH),
        ("CERV. PILSEN LATA 350ML", ProductCategory.BEBIDAS, ConfidenceLevel.HIGH),
        # 6. Produtos industrializados
        ("BISC. RECHEADO BAUDUCCO 140G", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, ConfidenceLevel.HIGH),
        ("MAC.INST. NISSIN 85G", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, ConfidenceLevel.HIGH),
        ("MOLHO TOM. TRADICIONAL 300G", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, ConfidenceLevel.HIGH),
        ("PÃO DE FORMA INTEGRAL 450G", ProductCategory.PRODUTOS_INDUSTRIALIZADOS, ConfidenceLevel.HIGH),
        # 7. Limpeza
        ("DET.LIQ. YPÊ NEUTRO 500ML", ProductCategory.LIMPEZA, ConfidenceLevel.HIGH),
        ("AGUA SANIT. QBOA 2L", ProductCategory.LIMPEZA, ConfidenceLevel.HIGH),
        ("SAB.PO OMO LAVAGEM PERFEITA 1,6KG", ProductCategory.LIMPEZA, ConfidenceLevel.HIGH),
        ("AMAC.ROUPAS DOWNY 500ML", ProductCategory.LIMPEZA, ConfidenceLevel.HIGH),
        ("SAB LIQ ROUPAS OMO 3L", ProductCategory.LIMPEZA, ConfidenceLevel.HIGH),
        # 8. Higiene pessoal
        ("PAPEL HIG NEED 60 1 UN", ProductCategory.HIGIENE_PESSOAL, ConfidenceLevel.HIGH),
        ("CR.DENTAL COLGATE TOTAL 12 90G", ProductCategory.HIGIENE_PESSOAL, ConfidenceLevel.HIGH),
        ("SHAMP. ANTICASPA CLEAR 400ML", ProductCategory.HIGIENE_PESSOAL, ConfidenceLevel.HIGH),
        ("DESOD. AEROSOL REXONA 150ML", ProductCategory.HIGIENE_PESSOAL, ConfidenceLevel.HIGH),
        ("SAB LIQ CORPORAL NIVEA 250ML", ProductCategory.HIGIENE_PESSOAL, ConfidenceLevel.HIGH),
        # 9. Outros (regras positivas explícitas)
        ("RAÇÃO CÃES ADULTOS 3KG", ProductCategory.OUTROS, ConfidenceLevel.HIGH),
        ("PILHA ALCALINA DURACELL AA", ProductCategory.OUTROS, ConfidenceLevel.HIGH),
        ("LÂMPADA LED 9W BIVOLT", ProductCategory.OUTROS, ConfidenceLevel.HIGH),
        ("CARVÃO VEGETAL EUCALIPTO 3KG", ProductCategory.OUTROS, ConfidenceLevel.HIGH),
        ("PAPEL ALUMÍNIO WYDA 30CMX4M", ProductCategory.OUTROS, ConfidenceLevel.HIGH),
    ],
)
def test_deterministic_categorizer_classifies_all_nine_categories_accurately(
    description: str,
    expected_category: ProductCategory,
    expected_confidence: ConfidenceLevel,
) -> None:
    categorizer = DeterministicCategorizer()
    result = categorizer.classify(_item(description))

    assert result.status is CategorizationStatus.CLASSIFIED
    assert result.category is expected_category
    assert result.method is CategorizationMethod.DETERMINISTIC_RULE
    assert result.confidence is expected_confidence
    assert result.classifier_version == DETERMINISTIC_CLASSIFIER_VERSION
    assert result.justification is not None
    assert "Regra " in result.justification


# ---------------------------------------------------------------------------
# 5. Fronteiras de palavras e casos negativos (anti-falso-positivo)
# ---------------------------------------------------------------------------


def test_word_boundaries_prevent_substring_false_positives() -> None:
    categorizer = DeterministicCategorizer()

    # 'SALAME' contém 'SAL', mas é Carnes e proteínas
    salame = categorizer.classify(_item("SALAME ITALIANO FATIADO 100G"))
    assert salame.category is ProductCategory.CARNES_E_PROTEINAS

    # 'LUVA' contém 'UVA', mas 'LUVA LATEX' é Limpeza (nunca Hortifruti)
    luva = categorizer.classify(_item("LUVA LATEX MULTIUSO TAM M"))
    assert luva.category is ProductCategory.LIMPEZA

    # 'GALHO' e 'BARALHO' contêm 'ALHO', 'CHAVE' contém 'CHA', 'REFRATARIO' contém 'REFR'
    for negative_desc in (
        "GALHO DECORATIVO ARTIFICIAL",
        "BARALHO COPAG 139 TRADICIONAL",
        "CHAVE FENDA TRAMONTINA 1/4",
        "ASSADEIRA VIDRO REFRATARIO 2L",
    ):
        res = categorizer.classify(_item(negative_desc))
        assert res.status is CategorizationStatus.UNCLASSIFIED
        assert res.category is None
        assert res.method is CategorizationMethod.NONE
        assert res.confidence is ConfidenceLevel.LOW


# ---------------------------------------------------------------------------
# 6. Precedência de termos compostos/específicos e calibração de confiança
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "expected_category"),
    [
        ("LEITE DE COCO SOCOCO 200ML", ProductCategory.PRODUTOS_INDUSTRIALIZADOS),
        ("ÁGUA DE COCO KERO COCO 1L", ProductCategory.BEBIDAS),
        ("ÁGUA SANITÁRIA YPÊ 1L", ProductCategory.LIMPEZA),
        ("PÃO DE QUEIJO CONGELADO 400G", ProductCategory.PRODUTOS_INDUSTRIALIZADOS),
        ("CALDO DE CARNE KNORR 57G", ProductCategory.PRODUTOS_INDUSTRIALIZADOS),
        ("MOLHO DE TOMATE POMAROLA 300G", ProductCategory.PRODUTOS_INDUSTRIALIZADOS),
        ("LEITE DE AVEIA ORGÂNICO 1L", ProductCategory.BEBIDAS),
        ("ÓLEO DE SOJA LIZA 900ML", ProductCategory.PRODUTOS_INDUSTRIALIZADOS),
        ("BATATA PALHA YOKI 105G", ProductCategory.PRODUTOS_INDUSTRIALIZADOS),
    ],
)
def test_compound_terms_subsume_component_tokens_with_high_confidence(
    description: str,
    expected_category: ProductCategory,
) -> None:
    categorizer = DeterministicCategorizer()
    res = categorizer.classify(_item(description))

    assert res.status is CategorizationStatus.CLASSIFIED
    assert res.category is expected_category
    assert res.confidence is ConfidenceLevel.HIGH


def test_confidence_reflects_specificity_and_secondary_flavor_tokens() -> None:
    categorizer = DeterministicCategorizer()

    # Termo base único genérico (especificidade 1) -> confiança MEDIUM, não HIGH
    generic_rice = categorizer.classify(_item("ARROZ 1KG"))
    assert generic_rice.category is ProductCategory.CEREAIS_E_GRAOS
    assert generic_rice.confidence is ConfidenceLevel.MEDIUM

    # Termo de classe (especificidade 2) isolado sem contexto adicional -> MEDIUM
    bare_shampoo = categorizer.classify(_item("SHAMPOO 400ML"))
    assert bare_shampoo.category is ProductCategory.HIGIENE_PESSOAL
    assert bare_shampoo.confidence is ConfidenceLevel.MEDIUM

    # Termo de classe (especificidade 2) vence termo secundário de sabor/aroma (especificidade 1),
    # mas reduz confiança para MEDIUM e registra a precedência na justificativa
    det_limao = categorizer.classify(_item("DETERGENTE YPÊ LIMÃO 500ML"))
    assert det_limao.status is CategorizationStatus.CLASSIFIED
    assert det_limao.category is ProductCategory.LIMPEZA
    assert det_limao.confidence is ConfidenceLevel.MEDIUM
    assert det_limao.justification is not None
    assert "Precedência aplicada" in det_limao.justification

    racao_carne = categorizer.classify(_item("RAÇÃO PEDIGREE SABOR CARNE 1KG"))
    assert racao_carne.category is ProductCategory.OUTROS
    assert racao_carne.confidence is ConfidenceLevel.MEDIUM


# ---------------------------------------------------------------------------
# 7. Conflitos entre regras, ambiguidades e produtos desconhecidos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ambiguous_description",
    [
        "KIT DETERGENTE E SABONETE",
        "COMBINADO PRESUNTO E MUSSARELA 300G",
        "BANANA E ARROZ",
        "KIT LEITE INTEGRAL E CAFE TORRADO",
        "SAB.LIQ. NEUTRO 500ML",
        "CESTA BÁSICA ECONÔMICA COM ARROZ 15 ITENS",
        "KIT CHURRASCO FIM DE SEMANA",
    ],
)
def test_conflicting_rules_and_ambiguous_descriptions_return_ambiguous(
    ambiguous_description: str,
) -> None:
    categorizer = DeterministicCategorizer()
    res = categorizer.classify(_item(ambiguous_description))

    assert res.status is CategorizationStatus.AMBIGUOUS
    assert res.category is None
    assert res.method is CategorizationMethod.DETERMINISTIC_RULE
    assert res.confidence is ConfidenceLevel.LOW
    assert res.justification is not None


def test_multiple_matches_within_same_category_do_not_conflict() -> None:
    categorizer = DeterministicCategorizer()

    fruits = categorizer.classify(_item("SALADA BANANA E MAÇÃ"))
    assert fruits.status is CategorizationStatus.CLASSIFIED
    assert fruits.category is ProductCategory.HORTIFRUTI

    grains = categorizer.classify(_item("ARROZ E FEIJÃO"))
    assert grains.status is CategorizationStatus.CLASSIFIED
    assert grains.category is ProductCategory.CEREAIS_E_GRAOS


@pytest.mark.parametrize(
    "unknown_description",
    [
        "PRODUTO DIVERSOS",
        "MERCADORIA AVULSA",
        "XZQTRW IMPORTADO 250G",
        "001 500G 2UN",
        "---",
    ],
)
def test_unknown_or_insufficient_descriptions_return_unclassified_never_outros(
    unknown_description: str,
) -> None:
    categorizer = DeterministicCategorizer()
    res = categorizer.classify(_item(unknown_description))

    assert res.status is CategorizationStatus.UNCLASSIFIED
    assert res.category is None
    assert res.method is CategorizationMethod.NONE
    assert res.confidence is ConfidenceLevel.LOW
    assert res.justification is not None


# ---------------------------------------------------------------------------
# 8. Preservação integral de NFCeItem e rejeição de entradas inválidas
# ---------------------------------------------------------------------------


def test_classify_preserves_nfce_item_untouched_and_validates_input_type() -> None:
    categorizer = DeterministicCategorizer()
    original_item = _item(
        "  Papel-Hig.Need/60m 1 UN  ",
        code="7898272450165",
        ean="7898272450165",
        quantity=Decimal("1"),
        unit="UN",
        unit_price=Decimal("24.98"),
        total_price=Decimal("24.98"),
        discount_amount=Decimal("0.00"),
    )
    snapshot = deepcopy(original_item)

    result = categorizer.classify(original_item)
    assert result.category is ProductCategory.HIGIENE_PESSOAL
    assert original_item == snapshot
    assert original_item.description == "  Papel-Hig.Need/60m 1 UN  "

    with pytest.raises(TypeError, match="NFCeItem"):
        categorizer.classify("PAPEL HIG")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 9. Correções técnicas pós-auditoria (Subetapa 4.3.1.1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prepared_item_desc",
    [
        "PIPOCA MICROONDAS MANTEIGA",
        "PASTEL DE BACON",
        "CROISSANT CHOCOLATE",
        "PAO DE LEITE",
        "BOLO DE CENOURA",
    ],
)
def test_unmapped_prepared_products_do_not_misclassify_by_ingredient_or_flavor(
    prepared_item_desc: str,
) -> None:
    categorizer = DeterministicCategorizer()
    res = categorizer.classify(_item(prepared_item_desc))

    assert res.status is CategorizationStatus.UNCLASSIFIED
    assert res.category is None
    assert res.method is CategorizationMethod.NONE
    assert res.confidence is ConfidenceLevel.LOW


def test_legitimate_dairy_and_coconut_classifications_remain_preserved() -> None:
    categorizer = DeterministicCategorizer()

    manteiga = categorizer.classify(_item("MANTEIGA SEM SAL 200G"))
    assert manteiga.status is CategorizationStatus.CLASSIFIED
    assert manteiga.category is ProductCategory.LATICINIOS

    leite = categorizer.classify(_item("LEITE INTEGRAL 1L"))
    assert leite.status is CategorizationStatus.CLASSIFIED
    assert leite.category is ProductCategory.LATICINIOS

    leite_coco = categorizer.classify(_item("LEITE DE COCO 200ML"))
    assert leite_coco.status is CategorizationStatus.CLASSIFIED
    assert leite_coco.category is ProductCategory.PRODUTOS_INDUSTRIALIZADOS


def test_manga_homonym_separates_clothing_from_fruit() -> None:
    categorizer = DeterministicCategorizer()

    for clothing in ("CAMISA MANGA LONGA M", "CAMISA MANGA CURTA M"):
        res = categorizer.classify(_item(clothing))
        assert res.status is CategorizationStatus.UNCLASSIFIED
        assert res.category is None

    for fruit in ("MANGA TOMMY KG", "MANGA PALMER KG"):
        res = categorizer.classify(_item(fruit))
        assert res.status is CategorizationStatus.CLASSIFIED
        assert res.category is ProductCategory.HORTIFRUTI


@pytest.mark.parametrize(
    "prepared_dish",
    [
        "PIZZA MUSSARELA 460G",
        "PIZZA CALABRESA 460G",
        "LASANHA PRESUNTO 600G",
        "LASANHA BOLONHESA CARNE 600G",
    ],
)
def test_prepared_industrialized_dishes_prevail_over_filling_ingredients(
    prepared_dish: str,
) -> None:
    categorizer = DeterministicCategorizer()
    res = categorizer.classify(_item(prepared_dish))

    assert res.status is CategorizationStatus.CLASSIFIED
    assert res.category is ProductCategory.PRODUTOS_INDUSTRIALIZADOS


def test_unicode_nfd_combining_accents_are_normalized() -> None:
    categorizer = DeterministicCategorizer()

    maca_nfd = categorizer.classify(_item("MACA\u0303 FUJI 1KG"))
    assert maca_nfd.status is CategorizationStatus.CLASSIFIED
    assert maca_nfd.category is ProductCategory.HORTIFRUTI

    cafe_nfd = categorizer.classify(_item("CAFE\u0301 MOIDO 500G"))
    assert cafe_nfd.status is CategorizationStatus.CLASSIFIED
    assert cafe_nfd.category is ProductCategory.BEBIDAS


def test_custom_rules_injection_and_constructor_validation() -> None:
    custom_rule = CategorizationRule("CUST-1", ProductCategory.BEBIDAS, ("CHA", "MATE"), 3)
    categorizer = DeterministicCategorizer(
        rules=(custom_rule,),
        ambiguity_rules=(),
        classifier_version="custom-v1",
    )
    res = categorizer.classify(_item("CHA MATE 250G"))
    assert res.category is ProductCategory.BEBIDAS
    assert res.classifier_version == "custom-v1"

    with pytest.raises(ValueError, match="classifier_version"):
        DeterministicCategorizer(classifier_version="   ")
    with pytest.raises(TypeError, match="CategorizationRule"):
        DeterministicCategorizer(rules=["invalido"])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="AmbiguityRule"):
        DeterministicCategorizer(ambiguity_rules=("invalido",))  # type: ignore[arg-type]


def test_deterministic_categorizer_never_emits_gemini_or_fallback_unavailable() -> None:
    categorizer = DeterministicCategorizer()
    for desc in (
        "BANANA PRATA KG",
        "PIZZA MUSSARELA 460G",
        "KIT DETERGENTE E SABONETE",
        "PRODUTO DESCONHECIDO XYZ",
        "CAMISA MANGA LONGA M",
    ):
        res = categorizer.classify(_item(desc))
        assert res.method is not CategorizationMethod.GEMINI_SEMANTIC
        assert res.status is not CategorizationStatus.FALLBACK_UNAVAILABLE
