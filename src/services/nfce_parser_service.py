"""Parser HTML para extração estruturada de NFC-e da consulta pública SEFAZ-RS / SVRS.

Responsável exclusivamente por transformar o HTML estático retornado pela
consulta pública em `NFCeConsultationResult` / `NFCeDocument`, sem realizar
requisições HTTP, sem usar fallback de QR Code e sem utilizar `float`.
"""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal
from typing import Any

from bs4 import BeautifulSoup, Tag

from src.models.nfce_document import (
    DataProvenance,
    NFCeConsultationResult,
    NFCeConsultationStatus,
    NFCeDocument,
    NFCeEnvironment,
    NFCeIssuer,
    NFCeItem,
    NFCePayment,
)
from src.utils.decimal_parser import (
    DecimalParseError,
    parse_brl_money,
    parse_brl_quantity,
    parse_brl_unit_price,
)

_WHITESPACE_RE = re.compile(r"\s+")
_ACCESS_KEY_DIGITS_RE = re.compile(r"^\d{44}$")
_ITEM_ID_RE = re.compile(r"(\d+)$")
_CODE_RE = re.compile(r"Código\s*:\s*([^)\s]+)", re.IGNORECASE)
_NUMBER_SERIES_EMISSION_RE = re.compile(
    r"Número\s*:\s*(\d+)\s*Série\s*:\s*(\d+)\s*Emissão\s*:\s*(\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}:\d{2})",
    re.IGNORECASE,
)
_PROTOCOL_RE = re.compile(r"Protocolo\s+de\s+Autorização\s*:\s*(\d+)", re.IGNORECASE)

_CAPTCHA_MARKERS: tuple[str, ...] = (
    "g-recaptcha",
    "h-captcha",
    "cf-turnstile",
    "não sou um robô",
    "verificação de segurança",
)
_NOT_FOUND_MARKERS: tuple[str, ...] = (
    "nfc-e não encontrada",
    "nota fiscal não encontrada",
    "documento não encontrado",
    "chave de acesso inexistente",
)
_PENDING_CONTINGENCY_MARKERS: tuple[str, ...] = (
    "emitida em contingência",
    "aguardando transmissão",
    "pendente de autorização",
)


def _clean_text(raw: str | None) -> str:
    if not raw:
        return ""
    return _WHITESPACE_RE.sub(" ", raw.replace("\xa0", " ")).strip()


def _strip_label_prefix(text: str, prefix_pattern: str) -> str:
    cleaned = _clean_text(text)
    return re.sub(prefix_pattern, "", cleaned, count=1, flags=re.IGNORECASE).strip()


def _normalize_address(raw: str) -> str:
    cleaned = _clean_text(raw)
    parts = [part.strip(" ,") for part in cleaned.split(",")]
    non_empty = [part for part in parts if part]
    return ", ".join(non_empty)


def _detect_special_page(soup: BeautifulSoup) -> NFCeConsultationStatus | None:
    full_text = _clean_text(soup.get_text(" ")).lower()
    raw_html_lower = str(soup).lower()
    if any(marker in raw_html_lower or marker in full_text for marker in _CAPTCHA_MARKERS):
        return NFCeConsultationStatus.CAPTCHA_OR_BOT_BLOCK
    if any(marker in full_text for marker in _NOT_FOUND_MARKERS):
        return NFCeConsultationStatus.NOT_FOUND
    if any(marker in full_text for marker in _PENDING_CONTINGENCY_MARKERS):
        return NFCeConsultationStatus.PENDING_CONTINGENCY
    return None


def _has_sefaz_rs_layout_anchors(soup: BeautifulSoup) -> bool:
    return any(
        soup.select_one(selector) is not None
        for selector in ("#conteudo", "#tabResult", "#totalNota", "#infos")
    )


class NFCeParserService:
    """Serviço de parsing determinístico do HTML público da NFC-e RS/SVRS."""

    def parse_html(self, html: str) -> NFCeConsultationResult:
        """Extrai dados estruturados do HTML da consulta pública da NFC-e."""
        if not isinstance(html, str) or not html.strip():
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.EMPTY_RESPONSE,
                error_message="HTML vazio ou composto apenas por espaços em branco.",
            )

        soup = BeautifulSoup(html, "html.parser")

        if not _has_sefaz_rs_layout_anchors(soup):
            special_status = _detect_special_page(soup)
            if special_status is not None:
                return NFCeConsultationResult(
                    success=False,
                    status=special_status,
                    error_message=f"Página especial detectada na consulta ({special_status.value}).",
                )
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.LAYOUT_UNRECOGNIZED,
                error_message="HTML não possui os marcadores estruturais esperados da SEFAZ-RS.",
            )

        warnings: list[str] = []
        missing_fields: list[str] = []
        doc_provenance: dict[str, DataProvenance] = {}
        has_unconfirmed_or_item_failure = False

        access_key = self._extract_access_key(soup)
        if access_key is None:
            return NFCeConsultationResult(
                success=False,
                status=NFCeConsultationStatus.PARSE_ERROR,
                error_message="Chave de acesso ausente ou inválida no HTML da NFC-e.",
            )
        doc_provenance["access_key"] = DataProvenance.EXTRACTED_HTML

        issuer, issuer_unconfirmed = self._extract_issuer(soup, warnings, missing_fields)
        if issuer_unconfirmed:
            has_unconfirmed_or_item_failure = True

        (
            environment,
            number,
            series,
            issued_at,
            authorization_protocol,
            info_unconfirmed,
        ) = self._extract_general_info(soup, doc_provenance, warnings, missing_fields)
        if info_unconfirmed:
            has_unconfirmed_or_item_failure = True

        items, items_had_failure = self._extract_items(soup, warnings, missing_fields)
        if items_had_failure or not items:
            has_unconfirmed_or_item_failure = True
            if not items:
                warnings.append("Nenhum item válido pôde ser extraído da tabela de produtos.")

        declared_items_count, total_amount, totals_unconfirmed = self._extract_totals(
            soup, doc_provenance, warnings, missing_fields
        )
        if totals_unconfirmed or total_amount is None:
            has_unconfirmed_or_item_failure = True

        if declared_items_count is not None and declared_items_count != len(items):
            has_unconfirmed_or_item_failure = True
            warnings.append(
                f"Divergência entre quantidade declarada ({declared_items_count}) "
                f"e itens extraídos ({len(items)})."
            )

        payments, payments_unconfirmed = self._extract_payments(soup, warnings)
        if payments_unconfirmed:
            has_unconfirmed_or_item_failure = True

        doc_provenance.setdefault("qr_version", DataProvenance.ABSENT)
        doc_provenance["subtotal_amount"] = DataProvenance.ABSENT
        doc_provenance["discount_amount"] = DataProvenance.ABSENT
        missing_fields.extend(["subtotal_amount", "discount_amount"])

        document = NFCeDocument(
            access_key=access_key,
            environment=environment,
            qr_version=None,
            number=number,
            series=series,
            issued_at=issued_at,
            authorization_protocol=authorization_protocol,
            issuer=issuer,
            items=items,
            declared_items_count=declared_items_count,
            subtotal_amount=None,
            discount_amount=None,
            total_amount=total_amount,
            payments=payments,
            field_provenance=doc_provenance,
            missing_fields=missing_fields,
            warnings=list(warnings),
        )

        status = (
            NFCeConsultationStatus.PARTIAL_SUCCESS
            if has_unconfirmed_or_item_failure
            else NFCeConsultationStatus.SUCCESS
        )
        return NFCeConsultationResult(
            success=True,
            status=status,
            document=document,
            warnings=warnings,
        )

    def _extract_access_key(self, soup: BeautifulSoup) -> str | None:
        chave_el = soup.select_one("#infos span.chave") or soup.select_one("span.chave")
        if chave_el is None:
            return None
        digits = re.sub(r"\s+", "", chave_el.get_text())
        if not _ACCESS_KEY_DIGITS_RE.fullmatch(digits):
            return None
        return digits

    def _extract_issuer(
        self,
        soup: BeautifulSoup,
        warnings: list[str],
        missing_fields: list[str],
    ) -> tuple[NFCeIssuer, bool]:
        provenance: dict[str, DataProvenance] = {
            "ie": DataProvenance.ABSENT,
        }
        missing_fields.append("issuer.ie")
        unconfirmed = False

        name_el = soup.select_one("#conteudo #u20.txtTopo") or soup.select_one("#u20.txtTopo")
        name = _clean_text(name_el.get_text()) if name_el is not None else ""
        if name:
            provenance["name"] = DataProvenance.EXTRACTED_HTML
        else:
            name_val = None
            provenance["name"] = DataProvenance.ABSENT
            missing_fields.append("issuer.name")
        name_val = name if name else None

        cnpj_val: str | None = None
        address_val: str | None = None
        text_blocks = soup.select("#conteudo .txtCenter .text")
        for block in text_blocks:
            block_text = _clean_text(block.get_text(" "))
            if not block_text:
                continue
            if "cnpj" in block_text.lower() and cnpj_val is None:
                raw_cnpj = _strip_label_prefix(block_text, r"^CNPJ\s*:\s*")
                if raw_cnpj:
                    cnpj_val = raw_cnpj
                    provenance["cnpj"] = DataProvenance.EXTRACTED_HTML
                else:
                    provenance["cnpj"] = DataProvenance.UNCONFIRMED
                    unconfirmed = True
                    warnings.append("CNPJ do emitente presente no HTML, mas vazio/inválido.")
            elif address_val is None:
                normalized_addr = _normalize_address(block_text)
                if normalized_addr:
                    address_val = normalized_addr
                    provenance["address"] = DataProvenance.EXTRACTED_HTML

        if "cnpj" not in provenance:
            provenance["cnpj"] = DataProvenance.ABSENT
            missing_fields.append("issuer.cnpj")
        if "address" not in provenance:
            provenance["address"] = DataProvenance.ABSENT
            missing_fields.append("issuer.address")

        return (
            NFCeIssuer(
                name=name_val,
                cnpj=cnpj_val,
                ie=None,
                address=address_val,
                field_provenance=provenance,
            ),
            unconfirmed,
        )

    def _extract_general_info(
        self,
        soup: BeautifulSoup,
        doc_provenance: dict[str, DataProvenance],
        warnings: list[str],
        missing_fields: list[str],
    ) -> tuple[
        NFCeEnvironment | None,
        str | None,
        str | None,
        datetime | None,
        str | None,
        bool,
    ]:
        environment: NFCeEnvironment | None = None
        number: str | None = None
        series: str | None = None
        issued_at: datetime | None = None
        protocol: str | None = None
        unconfirmed = False

        general_li = self._find_collapsible_li(soup, "informações gerais da nota")
        if general_li is None:
            for field_name in (
                "environment",
                "number",
                "series",
                "issued_at",
                "authorization_protocol",
            ):
                doc_provenance[field_name] = DataProvenance.ABSENT
                missing_fields.append(field_name)
            return environment, number, series, issued_at, protocol, unconfirmed

        text = _clean_text(general_li.get_text(" "))
        lowered = text.lower()
        if "ambiente de produção" in lowered:
            environment = NFCeEnvironment.PRODUCAO
            doc_provenance["environment"] = DataProvenance.EXTRACTED_HTML
        elif "homologação" in lowered:
            environment = NFCeEnvironment.HOMOLOGACAO
            doc_provenance["environment"] = DataProvenance.EXTRACTED_HTML
        else:
            doc_provenance["environment"] = DataProvenance.ABSENT
            missing_fields.append("environment")

        match_nse = _NUMBER_SERIES_EMISSION_RE.search(text)
        if match_nse:
            number = match_nse.group(1)
            series = match_nse.group(2)
            doc_provenance["number"] = DataProvenance.EXTRACTED_HTML
            doc_provenance["series"] = DataProvenance.EXTRACTED_HTML
            try:
                issued_at = datetime.strptime(match_nse.group(3), "%d/%m/%Y %H:%M:%S")
                doc_provenance["issued_at"] = DataProvenance.EXTRACTED_HTML
            except ValueError:
                doc_provenance["issued_at"] = DataProvenance.UNCONFIRMED
                unconfirmed = True
                warnings.append("Data/hora de emissão presente no HTML em formato inválido.")
        else:
            for field_name in ("number", "series", "issued_at"):
                doc_provenance[field_name] = DataProvenance.ABSENT
                missing_fields.append(field_name)

        match_prot = _PROTOCOL_RE.search(text)
        if match_prot:
            protocol = match_prot.group(1)
            doc_provenance["authorization_protocol"] = DataProvenance.EXTRACTED_HTML
        else:
            doc_provenance["authorization_protocol"] = DataProvenance.ABSENT
            missing_fields.append("authorization_protocol")

        return environment, number, series, issued_at, protocol, unconfirmed

    @staticmethod
    def _find_collapsible_li(soup: BeautifulSoup, title_fragment: str) -> Tag | None:
        for block in soup.select("#infos div[data-role='collapsible']"):
            h4 = block.find("h4")
            if h4 is not None and title_fragment in _clean_text(h4.get_text()).lower():
                li = block.find("li")
                if isinstance(li, Tag):
                    return li
        return None

    def _extract_items(
        self,
        soup: BeautifulSoup,
        warnings: list[str],
        missing_fields: list[str],
    ) -> tuple[list[NFCeItem], bool]:
        table = soup.select_one("#tabResult")
        if table is None:
            return [], True

        items: list[NFCeItem] = []
        had_failure = False

        for idx, row in enumerate(table.find_all("tr"), start=1):
            item_provenance: dict[str, DataProvenance] = {
                "ean": DataProvenance.ABSENT,
                "discount_amount": DataProvenance.ABSENT,
            }

            desc_el = row.select_one("span.txtTit")
            description = _clean_text(desc_el.get_text()) if desc_el is not None else ""
            if not description:
                had_failure = True
                warnings.append(f"Item {idx} descartado: descrição ausente ou vazia.")
                missing_fields.append(f"items[{idx}]")
                continue
            item_provenance["description"] = DataProvenance.EXTRACTED_HTML

            item_number: int | None = None
            raw_id = row.get("id")
            if isinstance(raw_id, str):
                m_id = _ITEM_ID_RE.search(raw_id.strip())
                if m_id:
                    parsed_num = int(m_id.group(1))
                    if parsed_num > 0:
                        item_number = parsed_num
                        item_provenance["item_number"] = DataProvenance.EXTRACTED_HTML
                    else:
                        item_provenance["item_number"] = DataProvenance.UNCONFIRMED
                        had_failure = True
                        warnings.append(f"Item {idx}: número de item inválido ({raw_id!r}).")
            if "item_number" not in item_provenance:
                item_provenance["item_number"] = DataProvenance.ABSENT

            code: str | None = None
            code_el = row.select_one("span.RCod")
            if code_el is not None:
                m_code = _CODE_RE.search(_clean_text(code_el.get_text()))
                if m_code:
                    code = m_code.group(1)
                    item_provenance["code"] = DataProvenance.EXTRACTED_HTML
                else:
                    item_provenance["code"] = DataProvenance.UNCONFIRMED
                    had_failure = True
                    warnings.append(f"Item {idx}: código presente no HTML em formato inválido.")
            else:
                item_provenance["code"] = DataProvenance.ABSENT

            unit: str | None = None
            unit_el = row.select_one("span.RUN")
            if unit_el is not None:
                unit_val = _strip_label_prefix(unit_el.get_text(" "), r"^UN\s*:\s*")
                if unit_val:
                    unit = unit_val
                    item_provenance["unit"] = DataProvenance.EXTRACTED_HTML
                else:
                    item_provenance["unit"] = DataProvenance.UNCONFIRMED
                    had_failure = True
                    warnings.append(f"Item {idx}: unidade vazia.")
            else:
                item_provenance["unit"] = DataProvenance.ABSENT

            quantity, qty_failed = self._parse_optional_item_decimal(
                row.select_one("span.Rqtd"),
                prefix_pattern=r"^Qtde\.?\s*:\s*",
                parser_fn=parse_brl_quantity,
                field_name="quantity",
                item_idx=idx,
                item_provenance=item_provenance,
                warnings=warnings,
            )
            if qty_failed:
                had_failure = True

            unit_price, unit_price_failed = self._parse_optional_item_decimal(
                row.select_one("span.RvlUnit"),
                prefix_pattern=r"^Vl\.?\s*Unit\.?\s*:\s*",
                parser_fn=parse_brl_unit_price,
                field_name="unit_price",
                item_idx=idx,
                item_provenance=item_provenance,
                warnings=warnings,
            )
            if unit_price_failed:
                had_failure = True

            total_price, total_price_failed = self._parse_optional_item_decimal(
                row.select_one("span.valor"),
                prefix_pattern=None,
                parser_fn=parse_brl_money,
                field_name="total_price",
                item_idx=idx,
                item_provenance=item_provenance,
                warnings=warnings,
            )
            if total_price_failed:
                had_failure = True

            items.append(
                NFCeItem(
                    description=description,
                    item_number=item_number,
                    code=code,
                    ean=None,
                    quantity=quantity,
                    unit=unit,
                    unit_price=unit_price,
                    total_price=total_price,
                    discount_amount=None,
                    field_provenance=item_provenance,
                )
            )

        return items, had_failure

    @staticmethod
    def _parse_optional_item_decimal(
        element: Tag | None,
        *,
        prefix_pattern: str | None,
        parser_fn: Any,
        field_name: str,
        item_idx: int,
        item_provenance: dict[str, DataProvenance],
        warnings: list[str],
    ) -> tuple[Decimal | None, bool]:
        if element is None:
            item_provenance[field_name] = DataProvenance.ABSENT
            return None, False

        raw_text = element.get_text(" ")
        text = (
            _strip_label_prefix(raw_text, prefix_pattern)
            if prefix_pattern is not None
            else _clean_text(raw_text)
        )
        if not text:
            item_provenance[field_name] = DataProvenance.UNCONFIRMED
            warnings.append(f"Item {item_idx}: campo '{field_name}' presente, mas vazio.")
            return None, True

        try:
            value = parser_fn(text)
        except DecimalParseError:
            item_provenance[field_name] = DataProvenance.UNCONFIRMED
            warnings.append(
                f"Item {item_idx}: valor inválido para '{field_name}' ({text!r})."
            )
            return None, True

        item_provenance[field_name] = DataProvenance.EXTRACTED_HTML
        return value, False

    def _extract_totals(
        self,
        soup: BeautifulSoup,
        doc_provenance: dict[str, DataProvenance],
        warnings: list[str],
        missing_fields: list[str],
    ) -> tuple[int | None, Decimal | None, bool]:
        total_nota = soup.select_one("#totalNota")
        declared_items_count: int | None = None
        total_amount: Decimal | None = None
        unconfirmed = False

        if total_nota is None:
            doc_provenance["declared_items_count"] = DataProvenance.ABSENT
            doc_provenance["total_amount"] = DataProvenance.ABSENT
            missing_fields.extend(["declared_items_count", "total_amount"])
            return None, None, True

        for div in total_nota.find_all("div", recursive=False):
            classes = div.get("class") or []
            if "spcTop" in classes:
                continue
            label_el = div.find("label")
            value_el = div.select_one("span.totalNumb")
            if label_el is None or value_el is None:
                continue

            label_text = _clean_text(label_el.get_text()).lower()
            value_text = _clean_text(value_el.get_text())

            if "tributos" in label_text or "12.741" in label_text:
                continue

            if "qtd. total de itens" in label_text and declared_items_count is None:
                if value_text.isdigit():
                    declared_items_count = int(value_text)
                    doc_provenance["declared_items_count"] = DataProvenance.EXTRACTED_HTML
                else:
                    doc_provenance["declared_items_count"] = DataProvenance.UNCONFIRMED
                    unconfirmed = True
                    warnings.append(f"Quantidade total de itens inválida ({value_text!r}).")

            elif "valor a pagar" in label_text and total_amount is None:
                try:
                    total_amount = parse_brl_money(value_text)
                    doc_provenance["total_amount"] = DataProvenance.EXTRACTED_HTML
                except DecimalParseError:
                    doc_provenance["total_amount"] = DataProvenance.UNCONFIRMED
                    unconfirmed = True
                    warnings.append(f"Valor a pagar inválido ({value_text!r}).")

        if "declared_items_count" not in doc_provenance:
            doc_provenance["declared_items_count"] = DataProvenance.ABSENT
            missing_fields.append("declared_items_count")
        if "total_amount" not in doc_provenance:
            doc_provenance["total_amount"] = DataProvenance.ABSENT
            missing_fields.append("total_amount")

        return declared_items_count, total_amount, unconfirmed

    def _extract_payments(
        self,
        soup: BeautifulSoup,
        warnings: list[str],
    ) -> tuple[list[NFCePayment], bool]:
        total_nota = soup.select_one("#totalNota")
        if total_nota is None:
            return [], False

        linha_forma = total_nota.find("div", id="linhaForma")
        if linha_forma is None:
            return [], False

        payments: list[NFCePayment] = []
        unconfirmed = False

        for sibling in linha_forma.find_next_siblings("div"):
            classes = sibling.get("class") or []
            if "spcTop" in classes:
                continue
            label_el = sibling.select_one("label.tx")
            value_el = sibling.select_one("span.totalNumb")
            if label_el is None or value_el is None:
                continue

            method = _clean_text(label_el.get_text())
            if not method:
                unconfirmed = True
                warnings.append("Forma de pagamento presente no HTML, mas vazia.")
                continue

            raw_amount = _clean_text(value_el.get_text())
            try:
                amount = parse_brl_money(raw_amount)
                provenance = {"method": DataProvenance.EXTRACTED_HTML, "amount": DataProvenance.EXTRACTED_HTML}
            except DecimalParseError:
                amount = None
                provenance = {"method": DataProvenance.EXTRACTED_HTML, "amount": DataProvenance.UNCONFIRMED}
                unconfirmed = True
                warnings.append(f"Valor inválido para pagamento '{method}' ({raw_amount!r}).")

            payments.append(
                NFCePayment(
                    method=method,
                    amount=amount,
                    field_provenance=provenance,
                )
            )

        return payments, unconfirmed
