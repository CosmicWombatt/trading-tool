from collections.abc import Sequence
from io import BytesIO
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZipInfo

import httpx

PAGE = "https://www.worldbank.org/en/research/commodity-markets"
WORKBOOK = (
    "https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026"
    "/related/CMO-Historical-Data-Monthly.xlsx"
)
HOSTS = {"www.worldbank.org", "thedocs.worldbank.org"}
MONTHS = (
    ("2024M01", "2034.48", "23.08"),
    ("2024M02", "2023.27", "…"),
    ("2024M03", "2158.37", "24.64"),
)
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"


def pink_sheet(
    months: Sequence[tuple[str, str, str | None]] = MONTHS,
    *,
    sheet_name: str = "Monthly Prices",
    gold_name: str = "Gold",
) -> bytes:
    strings = [
        "World Bank Commodity Price Data (The Pink Sheet)",
        "Updated on December 02, 2026",
        gold_name,
        "Silver",
        "($/troy oz)",
        "…",
        *(period for period, _, _ in months),
    ]
    rows = [
        '<row r="1"><c r="A1" t="s"><v>0</v></c></row>',
        '<row r="4"><c r="A4" t="s"><v>1</v></c></row>',
        '<row r="5"><c r="BR5" t="s"><v>2</v></c><c r="BT5" t="s"><v>3</v></c></row>',
        '<row r="6"><c r="BR6" t="s"><v>4</v></c><c r="BT6" t="s"><v>4</v></c></row>',
    ]
    for index, (_, gold, silver) in enumerate(months, start=7):
        silver_cell = ""
        if silver == "…":
            silver_cell = f'<c r="BT{index}" t="s"><v>5</v></c>'
        elif silver is not None:
            silver_cell = f'<c r="BT{index}"><v>{silver}</v></c>'
        rows.append(
            f'<row r="{index}"><c r="A{index}" t="s"><v>{index - 1}</v></c>'
            f'<c r="BR{index}"><v>{gold}</v></c>{silver_cell}</row>'
        )

    content = BytesIO()
    with ZipFile(content, "w") as workbook:
        workbook.writestr(
            ZipInfo("xl/workbook.xml"),
            f'<workbook xmlns="{_MAIN}" xmlns:r="{_OFFICE}"><sheets>'
            '<sheet name="Mismatch Details" sheetId="1" state="hidden" r:id="rId1"/>'
            f'<sheet name="{sheet_name}" sheetId="2" r:id="rId5"/>'
            "</sheets></workbook>",
        )
        workbook.writestr(
            ZipInfo("xl/_rels/workbook.xml.rels"),
            f'<Relationships xmlns="{_PACKAGE}">'
            f'<Relationship Id="rId1" Type="{_OFFICE}/worksheet" Target="worksheets/sheet1.xml"/>'
            f'<Relationship Id="rId5" Type="{_OFFICE}/worksheet" Target="worksheets/sheet2.xml"/>'
            "</Relationships>",
        )
        entries = "".join(f"<si><t>{escape(value)}</t></si>" for value in strings)
        workbook.writestr(ZipInfo("xl/sharedStrings.xml"), f'<sst xmlns="{_MAIN}">{entries}</sst>')
        workbook.writestr(ZipInfo("xl/worksheets/sheet1.xml"), f'<worksheet xmlns="{_MAIN}"/>')
        workbook.writestr(
            ZipInfo("xl/worksheets/sheet2.xml"),
            f'<worksheet xmlns="{_MAIN}"><sheetData>{"".join(rows)}</sheetData></worksheet>',
        )
    return content.getvalue()


def worldbank_response(request: httpx.Request, workbook: bytes | None = None) -> httpx.Response:
    if str(request.url) == PAGE:
        return httpx.Response(
            200,
            html=f'<html><a href="{WORKBOOK}">Monthly prices</a>'
            '<a href="https://thedocs.worldbank.org/old/CMO-Historical-Data-Monthly.xlsx">Old</a>'
            "</html>",
        )
    assert str(request.url) == WORKBOOK
    return httpx.Response(200, content=pink_sheet() if workbook is None else workbook)
