"""Neat tabular CSV (UTF-8 BOM) and styled native XLSX workbook export utilities."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from typing import Any, Sequence
from xml.sax.saxutils import escape

from django.http import HttpResponse

_INVALID_XML_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


def _clean_xml_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = _INVALID_XML_CHARS.sub("", text)
    return text.replace("\r\n", " ").replace("\n", " ").strip()


def _col_letter(idx_1_based: int) -> str:
    result = ""
    n = idx_1_based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result


def _format_csv_cell(value: Any) -> tuple[str, bool]:
    """Return clean string representation and whether value is numeric."""
    if value is None:
        return "-", False
    if isinstance(value, bool):
        return ("Yes" if value else "No"), False
    if isinstance(value, (int, float)):
        return str(value), True
    text = str(value).replace("\r\n", " ").replace("\n", " ").strip()
    return (text if text else "-"), False


def build_csv_response(
    filename: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> HttpResponse:
    """Build a UTF-8-BOM CSV with padded monospace columns so it looks tabular in both Excel & Word/text editors."""
    norm_headers = [str(h).strip() for h in headers]
    parsed_rows: list[list[tuple[str, bool]]] = [
        [_format_csv_cell(cell) for cell in row] for row in rows
    ]

    # Compute display width per column (accounting for quotes if a cell contains comma/quote)
    num_cols = len(norm_headers)
    col_widths = [len(h) for h in norm_headers]
    for p_row in parsed_rows:
        for idx in range(min(num_cols, len(p_row))):
            txt, _ = p_row[idx]
            needs_quote = ("," in txt) or ('"' in txt)
            vis_len = len(txt) + (2 + txt.count('"') if needs_quote else 0)
            if vis_len > col_widths[idx]:
                col_widths[idx] = vis_len

    def _render_row(cells: Sequence[tuple[str, bool]], is_header: bool = False) -> str:
        parts: list[str] = []
        for idx, (txt, is_num) in enumerate(cells):
            w = col_widths[idx] if idx < len(col_widths) else len(txt)
            is_last = idx == len(cells) - 1
            needs_quote = ("," in txt) or ('"' in txt)
            if needs_quote:
                escaped = txt.replace('"', '""')
                inner_w = max(0, w - 2)
                padded = escaped.ljust(inner_w) if not is_last else escaped
                parts.append(f'"{padded}"')
            elif is_last:
                parts.append(txt.rjust(w) if (is_num and not is_header) else txt)
            elif is_num and not is_header:
                parts.append(txt.rjust(w))
            else:
                parts.append(txt.ljust(w))
        return " , ".join(parts)

    lines = [_render_row([(h, False) for h in norm_headers], is_header=True)]
    for p_row in parsed_rows:
        lines.append(_render_row(p_row, is_header=False))

    payload = ("\ufeff" + "\r\n".join(lines) + "\r\n").encode("utf-8")
    response = HttpResponse(payload, content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


def build_xlsx_response(
    filename: str,
    sheet_name: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> HttpResponse:
    """Generate a styled, auto-fitted, frozen-header Office Open XML (.xlsx) workbook."""
    safe_sheet = re.sub(r"[\\/*?:\[\]]", "", sheet_name)[:31] or "Report"
    num_cols = max(len(headers), 1)
    num_rows = len(rows) + 1
    last_col = _col_letter(num_cols)

    # Auto-calculate clean column widths from header and data lengths
    col_widths = [len(str(h)) for h in headers]
    for row in rows:
        for idx, val in enumerate(row):
            if idx < len(col_widths):
                col_widths[idx] = max(col_widths[idx], len(str(val or "")))

    cols_xml = "".join(
        f'<col min="{i + 1}" max="{i + 1}" width="{min(42, max(11, w + 4))}" customWidth="1"/>'
        for i, w in enumerate(col_widths)
    )

    # Build sheet rows XML
    sheet_rows: list[str] = []

    # Row 1: Styled Header
    header_cells = []
    for c_idx, h in enumerate(headers, start=1):
        ref = f"{_col_letter(c_idx)}1"
        header_cells.append(
            f'<c r="{ref}" s="1" t="inlineStr"><is><t>{escape(_clean_xml_text(h))}</t></is></c>'
        )
    sheet_rows.append(f'<row r="1" ht="24" customHeight="1">{"".join(header_cells)}</row>')

    # Data rows with alternating zebra striping and numeric typing
    for r_offset, row in enumerate(rows, start=2):
        is_zebra = (r_offset % 2) == 1
        row_cells = []
        for c_idx, val in enumerate(row, start=1):
            ref = f"{_col_letter(c_idx)}{r_offset}"
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                style_id = 4 if is_zebra else 3
                row_cells.append(f'<c r="{ref}" s="{style_id}"><v>{val}</v></c>')
            else:
                style_id = 2 if is_zebra else 0
                txt = _clean_xml_text(val)
                row_cells.append(
                    f'<c r="{ref}" s="{style_id}" t="inlineStr"><is><t>{escape(txt)}</t></is></c>'
                )
        sheet_rows.append(f'<row r="{r_offset}" ht="20" customHeight="1">{"".join(row_cells)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        '</sheetView></sheetViews>'
        '<sheetFormatPr defaultRowHeight="20"/>'
        f'<cols>{cols_xml}</cols>'
        f'<sheetData>{"".join(sheet_rows)}</sheetData>'
        f'<autoFilter ref="A1:{last_col}{num_rows}"/>'
        '</worksheet>'
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/><color rgb="FF0F172A"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/><color rgb="FFFFFFFF"/></font>'
        '</fonts>'
        '<fills count="4">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF065F46"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFF1F5F9"/></patternFill></fill>'
        '</fills>'
        '<borders count="2">'
        '<border>'
        '<left style="thin"><color rgb="FFCBD5E1"/></left>'
        '<right style="thin"><color rgb="FFCBD5E1"/></right>'
        '<top style="thin"><color rgb="FFCBD5E1"/></top>'
        '<bottom style="thin"><color rgb="FFCBD5E1"/></bottom>'
        '</border>'
        '<border>'
        '<left style="thin"><color rgb="FF047857"/></left>'
        '<right style="thin"><color rgb="FF047857"/></right>'
        '<top style="thin"><color rgb="FF047857"/></top>'
        '<bottom style="medium"><color rgb="FF10B981"/></bottom>'
        '</border>'
        '</borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="5">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyBorder="1" applyAlignment="1"><alignment vertical="center" horizontal="left"/></xf>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center" horizontal="center"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="3" borderId="0" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center" horizontal="left"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyBorder="1" applyAlignment="1"><alignment vertical="center" horizontal="right"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="3" borderId="0" xfId="0" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center" horizontal="right"/></xf>'
        '</cellXfs>'
        '</styleSheet>'
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{escape(safe_sheet)}" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>'
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )

    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>'
    )

    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    response = HttpResponse(
        out_buf.getvalue(),
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response
