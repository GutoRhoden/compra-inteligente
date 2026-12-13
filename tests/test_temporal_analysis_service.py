from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from src.models.nfce_document import (
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeIssuer,
    NFCeItem,
)
from src.models.temporal_analysis import (
    UNIDENTIFIED_ISSUER_KEY,
    UNIDENTIFIED_ISSUER_NAME,
    UNNAMED_ISSUER_FALLBACK,
    IssuerSpendSummary,
    TemporalAnalysisResult,
    TimeGranularity,
    TimeSeriesPoint,
    TrendDirection,
)
from src.repositories.nfce_repository import StoredNFCeRecord
from src.services.nfce_workflow_service import NFCeWorkflowService
from src.services.temporal_analysis_service import TemporalAnalysisService


class _NullOffsetTz(tzinfo):
    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return None

    def dst(self, dt: datetime | None) -> timedelta | None:
        return None

    def tzname(self, dt: datetime | None) -> str | None:
        return "NULL"


def _make_record(
    *,
    document_id: int,
    issued_at: datetime | None,
    total_amount: Decimal | None = Decimal("10.00"),
    issuer_id: int | None = 1,
    cnpj: str | None = "03277101000100",
    issuer_name: str | None = "SUPERMERCADO TESTE",
    items: list[NFCeItem] | None = None,
) -> StoredNFCeRecord:
    doc = NFCeDocument(
        access_key=f"{document_id:044d}",
        issuer=NFCeIssuer(name=issuer_name, cnpj=cnpj),
        environment=NFCeEnvironment.PRODUCAO,
        issued_at=issued_at,
        total_amount=total_amount,
        items=list(items) if items is not None else [],
    )
    return StoredNFCeRecord(
        document_id=document_id,
        issuer_id=issuer_id,
        consultation_status=(
            NFCeConsultationStatus.SUCCESS
            if total_amount is not None
            else NFCeConsultationStatus.PARTIAL_SUCCESS
        ),
        source_url="https://www.sefaz.rs.gov.br/NFCE/NFCE-COM.aspx",
        created_at=datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc),
        document=doc,
    )


def _build_service(*, page_size: int = 500) -> tuple[TemporalAnalysisService, MagicMock]:
    wf = MagicMock(spec=NFCeWorkflowService)
    return TemporalAnalysisService(wf, page_size=page_size), wf


def test_empty_period_returns_empty_series_and_insufficient_data_trend() -> None:
    service, wf = _build_service()
    wf.list_history.return_value = []

    result = service.analyze_series(granularity=TimeGranularity.MONTHLY)

    assert result == TemporalAnalysisResult(
        granularity=TimeGranularity.MONTHLY,
        points=(),
        trend=TrendDirection.INSUFFICIENT_DATA,
        documents_without_date_count=0,
        without_date_confirmed_amount=Decimal("0.00"),
        without_date_unconfirmed_amount_count=0,
        issuers_breakdown=(),
    )


def test_daily_weekly_monthly_grouping_chronological_order_and_omitted_empty_periods() -> None:
    service, wf = _build_service()
    # Fora de ordem propositalmente e com lacuna em fevereiro (não deve criar 2026-02 com zero)
    records = [
        _make_record(
            document_id=3,
            issued_at=datetime(2026, 3, 18, 15, 0, tzinfo=timezone.utc),
            total_amount=Decimal("90.00"),
        ),
        _make_record(
            document_id=1,
            issued_at=datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc),  # Segunda 2026-W02
            total_amount=Decimal("30.00"),
        ),
        _make_record(
            document_id=2,
            issued_at=datetime(2026, 1, 11, 20, 0, tzinfo=timezone.utc),  # Domingo 2026-W02
            total_amount=Decimal("20.01"),
        ),
    ]
    wf.list_history.return_value = records

    daily = service.analyze_series(granularity=TimeGranularity.DAILY)
    assert [p.period_key for p in daily.points] == [
        "2026-01-05",
        "2026-01-11",
        "2026-03-18",
    ]
    assert daily.trend is TrendDirection.UP

    weekly = service.analyze_series(granularity=TimeGranularity.WEEKLY)
    assert [p.period_key for p in weekly.points] == ["2026-W02", "2026-W12"]
    assert weekly.points[0] == TimeSeriesPoint(
        period_key="2026-W02",
        documents_count=2,
        confirmed_documents_count=2,
        unconfirmed_documents_count=0,
        total_confirmed_amount=Decimal("50.01"),
        average_ticket=Decimal("25.01"),  # 50.01 / 2 = 25.005 -> ROUND_HALF_UP -> 25.01
    )
    # Apenas 2 semanas observadas (semanas vazias não são criadas) -> INSUFFICIENT_DATA
    assert weekly.trend is TrendDirection.INSUFFICIENT_DATA

    monthly = service.analyze_series(granularity=TimeGranularity.MONTHLY)
    assert [p.period_key for p in monthly.points] == ["2026-01", "2026-03"]
    assert "2026-02" not in [p.period_key for p in monthly.points]
    assert monthly.trend is TrendDirection.INSUFFICIENT_DATA


def test_weekly_iso_year_boundary_cross_year_weeks() -> None:
    service, wf = _build_service()
    # 2025-12-31 (quarta) e 2026-01-01 (quinta) pertencem ambos à semana ISO 2026-W01
    # 2027-01-01 (sexta) pertence à semana ISO 2026-W53
    wf.list_history.return_value = [
        _make_record(
            document_id=1,
            issued_at=datetime(2025, 12, 31, 10, 0, tzinfo=timezone.utc),
            total_amount=Decimal("40.00"),
        ),
        _make_record(
            document_id=2,
            issued_at=datetime(2026, 1, 1, 14, 0, tzinfo=timezone.utc),
            total_amount=Decimal("60.00"),
        ),
        _make_record(
            document_id=3,
            issued_at=datetime(2027, 1, 1, 9, 0, tzinfo=timezone.utc),
            total_amount=Decimal("25.00"),
        ),
    ]

    weekly = service.analyze_series(granularity=TimeGranularity.WEEKLY)
    assert [p.period_key for p in weekly.points] == ["2026-W01", "2026-W53"]
    assert weekly.points[0].documents_count == 2
    assert weekly.points[0].total_confirmed_amount == Decimal("100.00")
    assert weekly.points[1].documents_count == 1
    assert weekly.points[1].total_confirmed_amount == Decimal("25.00")


def test_aware_converted_to_utc_and_naive_preserved_without_invented_timezone() -> None:
    service, wf = _build_service()
    tz_brt = timezone(timedelta(hours=-3))
    # 2026-12-31 22:30:00-03:00 == 2027-01-01 01:30:00 UTC -> cai em 2027-01-01
    # 2026-12-31 22:30:00 naive -> permanece em 2026-12-31
    # tzinfo com utcoffset() == None -> tratado como naive (2026-12-30)
    wf.list_history.return_value = [
        _make_record(
            document_id=1,
            issued_at=datetime(2026, 12, 31, 22, 30, tzinfo=tz_brt),
            total_amount=Decimal("10.00"),
        ),
        _make_record(
            document_id=2,
            issued_at=datetime(2026, 12, 31, 22, 30),
            total_amount=Decimal("20.00"),
        ),
        _make_record(
            document_id=3,
            issued_at=datetime(2026, 12, 30, 23, 45, tzinfo=_NullOffsetTz()),
            total_amount=Decimal("30.00"),
        ),
    ]

    daily = service.analyze_series(granularity=TimeGranularity.DAILY)
    assert [(p.period_key, p.total_confirmed_amount) for p in daily.points] == [
        ("2026-12-30", Decimal("30.00")),
        ("2026-12-31", Decimal("20.00")),
        ("2027-01-01", Decimal("10.00")),
    ]


def test_trend_directions_insufficient_up_down_and_stable_with_intermediate_variations() -> None:
    service, wf = _build_service()

    # 1 e 2 pontos -> INSUFFICIENT_DATA
    r_jan = _make_record(
        document_id=1,
        issued_at=datetime(2026, 1, 10, tzinfo=timezone.utc),
        total_amount=Decimal("100.00"),
    )
    r_feb = _make_record(
        document_id=2,
        issued_at=datetime(2026, 2, 10, tzinfo=timezone.utc),
        total_amount=Decimal("500.00"),
    )
    wf.list_history.return_value = [r_jan]
    assert service.analyze_series(granularity=TimeGranularity.MONTHLY).trend is TrendDirection.INSUFFICIENT_DATA

    wf.list_history.return_value = [r_jan, r_feb]
    assert service.analyze_series(granularity=TimeGranularity.MONTHLY).trend is TrendDirection.INSUFFICIENT_DATA

    # UP: primeiro (100) < último (150), mesmo com pico intermediário (500)
    r_mar_up = _make_record(
        document_id=3,
        issued_at=datetime(2026, 3, 10, tzinfo=timezone.utc),
        total_amount=Decimal("150.00"),
    )
    wf.list_history.return_value = [r_jan, r_feb, r_mar_up]
    assert service.analyze_series(granularity=TimeGranularity.MONTHLY).trend is TrendDirection.UP

    # DOWN: primeiro (100) > último (80), mesmo com pico intermediário (500)
    r_mar_down = _make_record(
        document_id=4,
        issued_at=datetime(2026, 3, 10, tzinfo=timezone.utc),
        total_amount=Decimal("80.00"),
    )
    wf.list_history.return_value = [r_jan, r_feb, r_mar_down]
    assert service.analyze_series(granularity=TimeGranularity.MONTHLY).trend is TrendDirection.DOWN

    # STABLE: primeiro (100) == último (100), mesmo com intermediário diferente (500)
    r_mar_stable = _make_record(
        document_id=5,
        issued_at=datetime(2026, 3, 10, tzinfo=timezone.utc),
        total_amount=Decimal("100.00"),
    )
    wf.list_history.return_value = [r_jan, r_feb, r_mar_stable]
    assert service.analyze_series(granularity=TimeGranularity.MONTHLY).trend is TrendDirection.STABLE


def test_missing_dates_and_missing_amounts_accounting() -> None:
    service, wf = _build_service()
    wf.list_history.return_value = [
        # Com data e sem valor confirmado
        _make_record(
            document_id=1,
            issued_at=datetime(2026, 5, 1, tzinfo=timezone.utc),
            total_amount=None,
            issuer_id=10,
            issuer_name="MERCADO A",
        ),
        # Com data e com valor confirmado no dia seguinte
        _make_record(
            document_id=2,
            issued_at=datetime(2026, 5, 2, tzinfo=timezone.utc),
            total_amount=Decimal("60.00"),
            issuer_id=10,
            issuer_name="MERCADO A",
        ),
        # Sem data e com valor confirmado
        _make_record(
            document_id=3,
            issued_at=None,
            total_amount=Decimal("40.00"),
            issuer_id=20,
            issuer_name="MERCADO B",
        ),
        # Sem data e sem valor confirmado
        _make_record(
            document_id=4,
            issued_at=None,
            total_amount=None,
            issuer_id=20,
            issuer_name="MERCADO B",
        ),
    ]

    res = service.analyze_series(granularity=TimeGranularity.DAILY)

    assert len(res.points) == 2
    assert res.points[0] == TimeSeriesPoint(
        period_key="2026-05-01",
        documents_count=1,
        confirmed_documents_count=0,
        unconfirmed_documents_count=1,
        total_confirmed_amount=Decimal("0.00"),
        average_ticket=None,
    )
    assert res.points[1] == TimeSeriesPoint(
        period_key="2026-05-02",
        documents_count=1,
        confirmed_documents_count=1,
        unconfirmed_documents_count=0,
        total_confirmed_amount=Decimal("60.00"),
        average_ticket=Decimal("60.00"),
    )

    assert res.documents_without_date_count == 2
    assert res.without_date_confirmed_amount == Decimal("40.00")
    assert res.without_date_unconfirmed_amount_count == 1

    # Ambos entram no breakdown por estabelecimento e no denominador fiscal (60 + 40 = 100)
    by_issuer = {i.issuer_key: i for i in res.issuers_breakdown}
    assert by_issuer["issuer_id:10"].percentage_of_total_fiscal == Decimal("60.00")
    assert by_issuer["issuer_id:20"].percentage_of_total_fiscal == Decimal("40.00")
    assert by_issuer["issuer_id:20"].documents_count == 2
    assert by_issuer["issuer_id:20"].confirmed_documents_count == 1
    assert by_issuer["issuer_id:20"].unconfirmed_documents_count == 1


def test_all_documents_without_date_produces_empty_points_and_populates_issuers() -> None:
    service, wf = _build_service()
    wf.list_history.return_value = [
        _make_record(document_id=1, issued_at=None, total_amount=Decimal("25.00"), issuer_id=1),
        _make_record(document_id=2, issued_at=None, total_amount=None, issuer_id=1),
    ]

    res = service.analyze_series(granularity=TimeGranularity.MONTHLY)
    assert res.points == ()
    assert res.trend is TrendDirection.INSUFFICIENT_DATA
    assert res.documents_without_date_count == 2
    assert res.without_date_confirmed_amount == Decimal("25.00")
    assert res.without_date_unconfirmed_amount_count == 1
    assert len(res.issuers_breakdown) == 1
    assert res.issuers_breakdown[0].total_confirmed_amount == Decimal("25.00")
    assert res.issuers_breakdown[0].percentage_of_total_fiscal == Decimal("100.00")


def test_issuers_grouping_cnpj_name_tiebreak_unidentified_and_sorting() -> None:
    service, wf = _build_service()
    dt = datetime(2026, 6, 10, 12, 0, tzinfo=timezone.utc)
    # Item com preço diferente do total fiscal da nota para provar que soma de itens não é misturada
    mismatch_item = NFCeItem(
        description="ITEM COM DESCONTO GLOBAL",
        quantity=Decimal("1"),
        unit="UN",
        unit_price=Decimal("999.00"),
        total_price=Decimal("999.00"),
    )

    wf.list_history.return_value = [
        # 1) Agrupamento por issuer_id com nomes empatados -> desempate lexicográfico ("LOJA ALFA")
        _make_record(
            document_id=1,
            issued_at=dt,
            total_amount=Decimal("25.00"),
            issuer_id=5,
            cnpj=None,
            issuer_name="LOJA BETA",
            items=[mismatch_item],
        ),
        _make_record(
            document_id=2,
            issued_at=dt,
            total_amount=Decimal("25.00"),
            issuer_id=5,
            cnpj=None,
            issuer_name="LOJA ALFA",
        ),
        # 2) Agrupamento por CNPJ canônico/mascarado quando issuer_id é None + nome mais frequente
        _make_record(
            document_id=3,
            issued_at=dt,
            total_amount=Decimal("20.00"),
            issuer_id=None,
            cnpj="03.277.101/0001-00",
            issuer_name="ERTEL SUPERMERCADOS",
        ),
        _make_record(
            document_id=4,
            issued_at=dt,
            total_amount=Decimal("15.00"),
            issuer_id=None,
            cnpj="03277101000100",
            issuer_name="ERTEL SUPERMERCADOS",
        ),
        _make_record(
            document_id=5,
            issued_at=dt,
            total_amount=Decimal("15.00"),
            issuer_id=None,
            cnpj="03277101000100",
            issuer_name="ERTEL FILIAL",
        ),
        # 3) Emitente identificado sem nome -> fallback "Estabelecimento sem nome"
        _make_record(
            document_id=6,
            issued_at=dt,
            total_amount=Decimal("50.00"),
            issuer_id=9,
            cnpj=None,
            issuer_name="   ",
        ),
        # 4) Não identificados (sem issuer_id e CNPJ ausente/inválido) -> bucket único
        _make_record(
            document_id=7,
            issued_at=dt,
            total_amount=Decimal("30.00"),
            issuer_id=None,
            cnpj=None,
            issuer_name="PADARIA SEM CNPJ",
        ),
        _make_record(
            document_id=8,
            issued_at=None,
            total_amount=Decimal("10.00"),
            issuer_id=None,
            cnpj="CNPJ-INVALIDO",
            issuer_name="FEIRA LIVRE",
        ),
        _make_record(
            document_id=9,
            issued_at=None,
            total_amount=Decimal("10.00"),
            issuer_id=None,
            cnpj="٠٣٢٧٧١٠١٠٠٠١٠٠",  # dígitos Unicode não ASCII -> não identificado
            issuer_name="FEIRA UNICODE",
        ),
    ]

    res = service.analyze_series(granularity=TimeGranularity.MONTHLY)
    # Todos os 4 grupos têm total_confirmed_amount == 50.00 (total geral = 200.00 -> 25.00% cada).
    # Ordenação por: (-total_confirmed_amount, -documents_count, issuer_key):
    # 1. cnpj:03277101000100 (50.00, 3 docs, 'cnpj:...' < 'unidentified_issuer')
    # 2. unidentified_issuer (50.00, 3 docs)
    # 3. issuer_id:5         (50.00, 2 docs)
    # 4. issuer_id:9         (50.00, 1 doc)
    assert [i.issuer_key for i in res.issuers_breakdown] == [
        "cnpj:03277101000100",
        UNIDENTIFIED_ISSUER_KEY,
        "issuer_id:5",
        "issuer_id:9",
    ]

    by_key = {i.issuer_key: i for i in res.issuers_breakdown}
    assert by_key["cnpj:03277101000100"].issuer_name == "ERTEL SUPERMERCADOS"
    assert by_key["cnpj:03277101000100"].is_identified is True
    assert by_key["issuer_id:5"].issuer_name == "LOJA ALFA"
    assert by_key["issuer_id:9"].issuer_name == UNNAMED_ISSUER_FALLBACK
    assert by_key[UNIDENTIFIED_ISSUER_KEY].issuer_name == UNIDENTIFIED_ISSUER_NAME
    assert by_key[UNIDENTIFIED_ISSUER_KEY].is_identified is False
    assert all(i.percentage_of_total_fiscal == Decimal("25.00") for i in res.issuers_breakdown)


def test_issuers_zero_denominator_returns_zero_percentage() -> None:
    service, wf = _build_service()
    wf.list_history.return_value = [
        _make_record(
            document_id=1,
            issued_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
            total_amount=None,
            issuer_id=1,
        ),
        _make_record(
            document_id=2,
            issued_at=None,
            total_amount=Decimal("0.00"),
            issuer_id=None,
            cnpj=None,
        ),
    ]

    res = service.analyze_series(granularity=TimeGranularity.DAILY)
    assert all(i.percentage_of_total_fiscal == Decimal("0.00") for i in res.issuers_breakdown)

    # Dízima periódica (3 estabelecimentos com 0.33 -> 33.33% cada com ROUND_HALF_UP)
    wf.list_history.return_value = [
        _make_record(document_id=10, issued_at=None, total_amount=Decimal("0.33"), issuer_id=1),
        _make_record(document_id=11, issued_at=None, total_amount=Decimal("0.33"), issuer_id=2),
        _make_record(document_id=12, issued_at=None, total_amount=Decimal("0.33"), issuer_id=3),
    ]
    repeating = service.analyze_series(granularity=TimeGranularity.DAILY)
    assert [i.percentage_of_total_fiscal for i in repeating.issuers_breakdown] == [
        Decimal("33.33"),
        Decimal("33.33"),
        Decimal("33.33"),
    ]


def test_pagination_deduplication_filters_determinism_and_exceptions() -> None:
    service, wf = _build_service(page_size=2)
    r1 = _make_record(
        document_id=1,
        issued_at=datetime(2026, 1, 10, tzinfo=timezone.utc),
        total_amount=Decimal("10.00"),
        issuer_id=1,
        issuer_name="MERCADO Z",
    )
    r2 = _make_record(
        document_id=2,
        issued_at=datetime(2026, 2, 10, tzinfo=timezone.utc),
        total_amount=Decimal("20.00"),
        issuer_id=1,
        issuer_name="MERCADO A",
    )
    r3 = _make_record(
        document_id=3,
        issued_at=datetime(2026, 3, 10, tzinfo=timezone.utc),
        total_amount=Decimal("30.00"),
        issuer_id=2,
        issuer_name="MERCADO B",
    )
    r4 = _make_record(
        document_id=4,
        issued_at=None,
        total_amount=Decimal("40.00"),
        issuer_id=None,
        cnpj=None,
    )

    dt_from = datetime(2026, 1, 1, tzinfo=timezone.utc)
    dt_to = datetime(2026, 12, 31, tzinfo=timezone.utc)

    # r2 duplicado entre páginas + múltiplo exato de page_size exigindo página final vazia
    wf.list_history.side_effect = [
        [r1, r2],
        [r2, r3],
        [r4],
    ]
    res_a = service.analyze_series(
        granularity=TimeGranularity.MONTHLY,
        issuer_id=99,
        issued_from=dt_from,
        issued_to=dt_to,
    )
    assert wf.list_history.call_count == 3
    wf.list_history.assert_any_call(
        issuer_id=99,
        issued_from=dt_from,
        issued_to=dt_to,
        limit=2,
        offset=0,
    )
    wf.list_history.assert_any_call(
        issuer_id=99,
        issued_from=dt_from,
        issued_to=dt_to,
        limit=2,
        offset=4,
    )

    # Ordem invertida produz resultado idêntico (determinismo) e r2 não foi contado em dobro
    wf.list_history.side_effect = [[r4, r3], [r2, r1], []]
    res_b = service.analyze_series(granularity=TimeGranularity.MONTHLY)
    assert res_a == res_b
    assert [(p.period_key, p.total_confirmed_amount) for p in res_a.points] == [
        ("2026-01", Decimal("10.00")),
        ("2026-02", Decimal("20.00")),
        ("2026-03", Decimal("30.00")),
    ]
    assert res_a.without_date_confirmed_amount == Decimal("40.00")
    assert res_a.trend is TrendDirection.UP

    # Propagação de exceção do workflow
    wf.list_history.side_effect = RuntimeError("Falha no repositório")
    with pytest.raises(RuntimeError, match="Falha no repositório"):
        service.analyze_series(granularity=TimeGranularity.DAILY)


def test_service_and_model_invariants_reject_invalid_types_and_contradictory_states() -> None:
    service, _ = _build_service()

    # Validação de construtor e argumentos do serviço
    with pytest.raises(TypeError):
        TemporalAnalysisService("invalido")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TemporalAnalysisService(MagicMock(spec=NFCeWorkflowService), page_size=0)
    with pytest.raises(ValueError):
        TemporalAnalysisService(MagicMock(spec=NFCeWorkflowService), page_size=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        service.analyze_series(granularity="monthly")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        service.analyze_series(granularity=TimeGranularity.DAILY, issuer_id=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        service.analyze_series(granularity=TimeGranularity.DAILY, issued_from="2026-01-01")  # type: ignore[arg-type]

    # TimeSeriesPoint: rejeita bool, valores negativos/não finitos, inconsistência de ticket
    with pytest.raises(TypeError):
        TimeSeriesPoint(
            period_key="2026-01",
            documents_count=True,  # type: ignore[arg-type]
            confirmed_documents_count=1,
            unconfirmed_documents_count=0,
            total_confirmed_amount=Decimal("10.00"),
            average_ticket=Decimal("10.00"),
        )
    for bad_dec in (Decimal("-1.00"), Decimal("NaN"), Decimal("Infinity")):
        with pytest.raises(ValueError):
            TimeSeriesPoint(
                period_key="2026-01",
                documents_count=1,
                confirmed_documents_count=1,
                unconfirmed_documents_count=0,
                total_confirmed_amount=bad_dec,
                average_ticket=Decimal("10.00"),
            )
    with pytest.raises(ValueError):
        TimeSeriesPoint(
            period_key="2026-01",
            documents_count=1,
            confirmed_documents_count=0,
            unconfirmed_documents_count=1,
            total_confirmed_amount=Decimal("0.00"),
            average_ticket=Decimal("0.00"),
        )

    valid_pt_1 = TimeSeriesPoint(
        period_key="2026-01",
        documents_count=1,
        confirmed_documents_count=1,
        unconfirmed_documents_count=0,
        total_confirmed_amount=Decimal("10.00"),
        average_ticket=Decimal("10.00"),
    )
    valid_pt_2 = TimeSeriesPoint(
        period_key="2026-02",
        documents_count=1,
        confirmed_documents_count=1,
        unconfirmed_documents_count=0,
        total_confirmed_amount=Decimal("20.00"),
        average_ticket=Decimal("20.00"),
    )
    valid_issuer = IssuerSpendSummary(
        issuer_key="issuer_id:1",
        issuer_name="MERCADO",
        is_identified=True,
        documents_count=2,
        confirmed_documents_count=2,
        unconfirmed_documents_count=0,
        total_confirmed_amount=Decimal("30.00"),
        percentage_of_total_fiscal=Decimal("100.00"),
    )

    # Imutabilidade
    with pytest.raises(AttributeError):
        valid_pt_1.period_key = "2026-03"  # type: ignore[misc]

    # IssuerSpendSummary: rejeita bucket não identificado inconsistente e bool inválido
    with pytest.raises(TypeError):
        IssuerSpendSummary(
            issuer_key="issuer_id:1",
            issuer_name="MERCADO",
            is_identified=1,  # type: ignore[arg-type]
            documents_count=1,
            confirmed_documents_count=1,
            unconfirmed_documents_count=0,
            total_confirmed_amount=Decimal("10.00"),
            percentage_of_total_fiscal=Decimal("100.00"),
        )
    with pytest.raises(ValueError):
        IssuerSpendSummary(
            issuer_key="issuer_id:1",
            issuer_name="MERCADO",
            is_identified=False,
            documents_count=1,
            confirmed_documents_count=1,
            unconfirmed_documents_count=0,
            total_confirmed_amount=Decimal("10.00"),
            percentage_of_total_fiscal=Decimal("100.00"),
        )

    # TemporalAnalysisResult: rejeita lista mutável, períodos duplicados, fora de ordem e sem data inconsistente
    with pytest.raises(TypeError):
        TemporalAnalysisResult(
            granularity=TimeGranularity.MONTHLY,
            points=[valid_pt_1, valid_pt_2],  # type: ignore[arg-type]
            trend=TrendDirection.INSUFFICIENT_DATA,
            documents_without_date_count=0,
            without_date_confirmed_amount=Decimal("0.00"),
            without_date_unconfirmed_amount_count=0,
            issuers_breakdown=(valid_issuer,),
        )
    with pytest.raises(ValueError):
        TemporalAnalysisResult(
            granularity=TimeGranularity.MONTHLY,
            points=(valid_pt_1, valid_pt_1),
            trend=TrendDirection.INSUFFICIENT_DATA,
            documents_without_date_count=0,
            without_date_confirmed_amount=Decimal("0.00"),
            without_date_unconfirmed_amount_count=0,
            issuers_breakdown=(valid_issuer,),
        )
    with pytest.raises(ValueError):
        TemporalAnalysisResult(
            granularity=TimeGranularity.MONTHLY,
            points=(valid_pt_2, valid_pt_1),
            trend=TrendDirection.INSUFFICIENT_DATA,
            documents_without_date_count=0,
            without_date_confirmed_amount=Decimal("0.00"),
            without_date_unconfirmed_amount_count=0,
            issuers_breakdown=(valid_issuer,),
        )
    with pytest.raises(ValueError):
        TemporalAnalysisResult(
            granularity=TimeGranularity.MONTHLY,
            points=(),
            trend=TrendDirection.INSUFFICIENT_DATA,
            documents_without_date_count=1,
            without_date_confirmed_amount=Decimal("10.00"),
            without_date_unconfirmed_amount_count=1,  # 0 confirmados, mas valor > 0
            issuers_breakdown=(),
        )

    # Rejeita float em campos Decimal, chave inválida para granularidade, trend contraditória e soma cruzada inválida
    with pytest.raises(TypeError):
        TimeSeriesPoint(
            period_key="2026-01",
            documents_count=1,
            confirmed_documents_count=1,
            unconfirmed_documents_count=0,
            total_confirmed_amount=10.0,  # type: ignore[arg-type]
            average_ticket=Decimal("10.00"),
        )
    for bad_granularity, bad_key in (
        (TimeGranularity.DAILY, "2026-02-30"),
        (TimeGranularity.WEEKLY, "2025-W53"),
        (TimeGranularity.MONTHLY, "2026-13"),
    ):
        bad_pt = TimeSeriesPoint(
            period_key=bad_key,
            documents_count=1,
            confirmed_documents_count=1,
            unconfirmed_documents_count=0,
            total_confirmed_amount=Decimal("30.00"),
            average_ticket=Decimal("30.00"),
        )
        with pytest.raises(ValueError):
            TemporalAnalysisResult(
                granularity=bad_granularity,
                points=(bad_pt,),
                trend=TrendDirection.INSUFFICIENT_DATA,
                documents_without_date_count=0,
                without_date_confirmed_amount=Decimal("0.00"),
                without_date_unconfirmed_amount_count=0,
                issuers_breakdown=(
                    IssuerSpendSummary(
                        issuer_key="issuer_id:1",
                        issuer_name="MERCADO",
                        is_identified=True,
                        documents_count=1,
                        confirmed_documents_count=1,
                        unconfirmed_documents_count=0,
                        total_confirmed_amount=Decimal("30.00"),
                        percentage_of_total_fiscal=Decimal("100.00"),
                    ),
                ),
            )
    with pytest.raises(ValueError):
        TemporalAnalysisResult(
            granularity=TimeGranularity.MONTHLY,
            points=(valid_pt_1, valid_pt_2),
            trend=TrendDirection.UP,  # apenas 2 pontos -> exige INSUFFICIENT_DATA
            documents_without_date_count=0,
            without_date_confirmed_amount=Decimal("0.00"),
            without_date_unconfirmed_amount_count=0,
            issuers_breakdown=(valid_issuer,),
        )
    with pytest.raises(ValueError):
        TemporalAnalysisResult(
            granularity=TimeGranularity.MONTHLY,
            points=(valid_pt_1, valid_pt_2),
            trend=TrendDirection.INSUFFICIENT_DATA,
            documents_without_date_count=0,
            without_date_confirmed_amount=Decimal("0.00"),
            without_date_unconfirmed_amount_count=0,
            issuers_breakdown=(),  # inconsistente com os 2 documentos de points
        )


def test_compare_periods_increase_decrease_equal_and_incomplete_flag() -> None:
    service, wf = _build_service()
    p_from = datetime(2026, 11, 1, tzinfo=timezone.utc)
    p_to = datetime(2026, 11, 30, tzinfo=timezone.utc)
    c_from = datetime(2026, 12, 1, tzinfo=timezone.utc)
    c_to = datetime(2026, 12, 15, tzinfo=timezone.utc)

    # Aumento: anterior 100.00 (2 docs -> ticket 50.00), atual 150.00 (1 doc -> ticket 150.00)
    wf.list_history.side_effect = [
        [_make_record(document_id=3, issued_at=c_from, total_amount=Decimal("150.00"))],
        [
            _make_record(document_id=1, issued_at=p_from, total_amount=Decimal("40.00")),
            _make_record(document_id=2, issued_at=p_from, total_amount=Decimal("60.00")),
        ],
    ]
    up = service.compare_periods(
        current_from=c_from,
        current_to=c_to,
        previous_from=p_from,
        previous_to=p_to,
        is_current_incomplete=True,
    )
    assert up.amount_delta == Decimal("50.00")
    assert up.amount_delta_percentage == Decimal("50.00")
    assert up.documents_delta == -1
    assert up.average_ticket_delta == Decimal("100.00")
    assert up.average_ticket_delta_percentage == Decimal("200.00")
    assert up.is_current_incomplete is True

    # Redução: anterior 200.00, atual 150.00 -> -25.00%
    wf.list_history.side_effect = [
        [_make_record(document_id=3, issued_at=c_from, total_amount=Decimal("150.00"))],
        [_make_record(document_id=1, issued_at=p_from, total_amount=Decimal("200.00"))],
    ]
    down = service.compare_periods(
        current_from=c_from,
        current_to=c_to,
        previous_from=p_from,
        previous_to=p_to,
    )
    assert down.amount_delta == Decimal("-50.00")
    assert down.amount_delta_percentage == Decimal("-25.00")
    assert down.documents_delta == 0
    assert down.is_current_incomplete is False

    # Iguais: anterior 100.00, atual 100.00 -> 0.00%
    wf.list_history.side_effect = [
        [_make_record(document_id=3, issued_at=c_from, total_amount=Decimal("100.00"))],
        [_make_record(document_id=1, issued_at=p_from, total_amount=Decimal("100.00"))],
    ]
    eq = service.compare_periods(
        current_from=c_from,
        current_to=c_to,
        previous_from=p_from,
        previous_to=p_to,
    )
    assert eq.amount_delta == Decimal("0.00")
    assert eq.amount_delta_percentage == Decimal("0.00")


def test_compare_periods_zero_previous_missing_ticket_and_empty_periods() -> None:
    service, wf = _build_service()
    p_from = datetime(2026, 11, 1)
    p_to = datetime(2026, 11, 30)
    c_from = datetime(2026, 12, 1)
    c_to = datetime(2026, 12, 31)

    # Período anterior vazio (total = 0.00, ticket = None)
    wf.list_history.side_effect = [
        [_make_record(document_id=1, issued_at=c_from, total_amount=Decimal("50.00"))],
        [],
    ]
    res = service.compare_periods(
        current_from=c_from,
        current_to=c_to,
        previous_from=p_from,
        previous_to=p_to,
        issuer_id=7,
    )
    assert res.amount_delta == Decimal("50.00")
    assert res.amount_delta_percentage is None
    assert res.documents_delta == 1
    assert res.average_ticket_delta is None
    assert res.average_ticket_delta_percentage is None

    # Ticket anterior igual a zero (documento com total_amount=0.00)
    wf.list_history.side_effect = [
        [_make_record(document_id=2, issued_at=c_from, total_amount=Decimal("25.00"))],
        [_make_record(document_id=1, issued_at=p_from, total_amount=Decimal("0.00"))],
    ]
    zero_prev = service.compare_periods(
        current_from=c_from,
        current_to=c_to,
        previous_from=p_from,
        previous_to=p_to,
    )
    assert zero_prev.amount_delta_percentage is None
    assert zero_prev.average_ticket_delta == Decimal("25.00")
    assert zero_prev.average_ticket_delta_percentage is None


def test_compare_periods_validation_overlap_timezone_pagination_and_deduplication() -> None:
    service, wf = _build_service(page_size=2)
    c_from = datetime(2026, 12, 1, tzinfo=timezone.utc)
    c_to = datetime(2026, 12, 31, tzinfo=timezone.utc)
    p_from = datetime(2026, 11, 1, tzinfo=timezone.utc)
    p_to = datetime(2026, 11, 30, tzinfo=timezone.utc)

    # Limite inválido (start > end)
    with pytest.raises(ValueError):
        service.compare_periods(
            current_from=c_to,
            current_to=c_from,
            previous_from=p_from,
            previous_to=p_to,
        )

    # Mistura aware/naive no mesmo intervalo
    with pytest.raises(ValueError):
        service.compare_periods(
            current_from=c_from,
            current_to=datetime(2026, 12, 31),
            previous_from=p_from,
            previous_to=p_to,
        )

    # Sobreposição de intervalos
    with pytest.raises(ValueError):
        service.compare_periods(
            current_from=c_from,
            current_to=c_to,
            previous_from=datetime(2026, 11, 15, tzinfo=timezone.utc),
            previous_to=datetime(2026, 12, 5, tzinfo=timezone.utc),
        )

    # Paginação multi-página + documento não contabilizado em ambos os períodos
    r_curr_1 = _make_record(document_id=1, issued_at=c_from, total_amount=Decimal("30.00"))
    r_curr_2 = _make_record(document_id=2, issued_at=c_from, total_amount=Decimal("20.00"))
    r_prev = _make_record(document_id=3, issued_at=p_from, total_amount=Decimal("10.00"))
    wf.list_history.side_effect = [
        [r_curr_1, r_curr_2],
        [],
        [r_curr_1, r_prev],  # r_curr_1 repetido no anterior deve ser ignorado
        [],
    ]
    res = service.compare_periods(
        current_from=c_from,
        current_to=c_to,
        previous_from=p_from,
        previous_to=p_to,
    )
    assert res.current_overview.documents_count == 2
    assert res.previous_overview.documents_count == 1
    assert res.previous_overview.total_confirmed_amount == Decimal("10.00")

    # Propagação de exceção
    wf.list_history.side_effect = RuntimeError("Erro de rede")
    with pytest.raises(RuntimeError, match="Erro de rede"):
        service.compare_periods(
            current_from=c_from,
            current_to=c_to,
            previous_from=p_from,
            previous_to=p_to,
        )


def test_period_comparison_model_invariants() -> None:
    from src.models.financial_analysis import FinancialOverview
    from src.models.temporal_analysis import PeriodComparison

    ov_curr = FinancialOverview(1, 1, 0, Decimal("20.00"), Decimal("20.00"))
    ov_prev = FinancialOverview(1, 1, 0, Decimal("10.00"), Decimal("10.00"))

    with pytest.raises(TypeError):
        PeriodComparison(
            current_overview=ov_curr,
            previous_overview=ov_prev,
            amount_delta=Decimal("10.00"),
            amount_delta_percentage=Decimal("100.00"),
            documents_delta=False,  # type: ignore[arg-type]
            average_ticket_delta=Decimal("10.00"),
            average_ticket_delta_percentage=Decimal("100.00"),
            is_current_incomplete=False,
        )

    with pytest.raises(ValueError):
        PeriodComparison(
            current_overview=ov_curr,
            previous_overview=ov_prev,
            amount_delta=Decimal("NaN"),
            amount_delta_percentage=Decimal("100.00"),
            documents_delta=0,
            average_ticket_delta=Decimal("10.00"),
            average_ticket_delta_percentage=Decimal("100.00"),
            is_current_incomplete=False,
        )
