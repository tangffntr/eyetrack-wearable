"""Excel workbooks (.xlsx) written without a spreadsheet library: tables of text and numbers.

    from eyetrack.xlsx import Sheet, write_workbook
    write_workbook(path, [Sheet('说明', [['项目', '内容']], rows, widths=[24, 90]), ...])

An .xlsx file is a zip of a few XML parts (ECMA-376). :func:`write_workbook` writes the ones a table
needs, and Excel, WPS, LibreOffice, pandas and statistical programs open the result: one part per
sheet, the workbook that lists them, the strings, and one style for the header rows. In every sheet
the header rows stay in place when it scrolls and a filter sits on the columns; the rows are written
as they are produced, so a sheet can hold every frame of a long recording.

A cell is text, a whole number, a decimal number, True/False, or None (left empty). Formulas, pictures
and formats beyond the header are not provided; those need a spreadsheet library.
"""
from __future__ import annotations
import math
import numbers
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

MAX_ROWS = 1_048_576            # rows a sheet can hold, Excel's limit
MAX_NAME = 31                   # characters a sheet's name can have
FORBIDDEN = re.compile(r'[\[\]:*?/\\]')      # characters a sheet's name cannot have
UNPRINTABLE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]')   # not allowed in XML

MAIN = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
DOCUMENT = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PACKAGE = 'http://schemas.openxmlformats.org/package/2006/relationships'
SHEET_TYPE = 'application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml'
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
# The first two fills (none, gray) have to be there; the third is the header's colour. Style 1 is the
# header row (bold, white on dark blue), style 0 is every other cell.
STYLES = (HEAD + f'<styleSheet xmlns="{MAIN}">'
          '<fonts count="2"><font><sz val="11"/></font><font><b/><sz val="11"/><color rgb="FFFFFFFF"/></font></fonts>'
          '<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
          '<fill><patternFill patternType="solid"><fgColor rgb="FF1F4E79"/><bgColor indexed="64"/></patternFill></fill></fills>'
          '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
          '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
          '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
          '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs>'
          '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')


class Sheet:
    """One worksheet: ``name`` (at most 31 characters), ``header`` one or two rows of column names,
    ``rows`` anything iterable that gives rows of cells, ``widths`` the width of each column in
    Excel's characters (shorter lists are fine; the rest keeps Excel's default). ``filt``: whether a
    filter sits over the columns (yes for tables, no for a page of notes)."""

    def __init__(self, name, header, rows, widths=(), filt=True):
        self.name, self.header, self.rows, self.widths, self.filt = name, list(header), rows, list(widths), filt


def letters(column):
    """A, B, … Z, AA, … for a column counted from 0."""
    name = ''
    column += 1
    while column:
        column, rest = divmod(column - 1, 26)
        name = chr(65 + rest) + name
    return name


def _sheet_name(name, taken):
    if not name or len(name) > MAX_NAME or FORBIDDEN.search(name) or name in taken:
        raise ValueError(f'工作表的名字不合适：{name!r}（最多 {MAX_NAME} 个字符，不能含 [ ] : * ? / \\，不能重复）')
    return name


class _Strings:
    """The shared strings of the workbook: every text once, numbered in the order it first comes."""

    def __init__(self):
        self.index_of, self.texts, self.uses = {}, [], 0

    def index(self, value):
        value = UNPRINTABLE.sub('', str(value))
        found = self.index_of.get(value)
        if found is None:
            found = self.index_of[value] = len(self.texts)
            self.texts.append(value)
        self.uses += 1
        return found

    def xml(self):
        body = ''.join(f'<si><t xml:space="preserve">{escape(text)}</t></si>' for text in self.texts)
        return (HEAD + f'<sst xmlns="{MAIN}" count="{self.uses}" uniqueCount="{len(self.texts)}">{body}</sst>').encode('utf8')


def _cell(column, number, value, strings, style):
    """One cell of row ``number`` in the column called ``column`` (A, B …); empty for None and ''."""
    if value is None or value == '':
        return ''
    reference = column + str(number)
    if value is True or value is False:
        return f'<c r="{reference}" t="b"><v>{int(value)}</v></c>'
    if isinstance(value, numbers.Integral):
        return f'<c r="{reference}"{style}><v>{int(value)}</v></c>'
    if isinstance(value, numbers.Real):
        value = float(value)
        if not math.isfinite(value): return ''               # NaN and infinity are no number a sheet can hold
        return f'<c r="{reference}"{style}><v>{value!r}</v></c>'
    return f'<c r="{reference}"{style} t="s"><v>{strings.index(value)}</v></c>'


def _worksheet(sheet, strings):
    """The XML of one worksheet, in the order the format asks for, as pieces."""
    frozen = len(sheet.header)
    yield HEAD + f'<worksheet xmlns="{MAIN}">'
    yield (f'<sheetViews><sheetView workbookViewId="0"><pane ySplit="{frozen}" topLeftCell="A{frozen + 1}" activePane="bottomLeft" state="frozen"/>'
           f'<selection pane="bottomLeft" activeCell="A{frozen + 1}" sqref="A{frozen + 1}"/></sheetView></sheetViews>')
    columns = []
    for column, width in enumerate(sheet.widths):
        if width: columns.append(f'<col min="{column + 1}" max="{column + 1}" width="{width:g}" customWidth="1"/>')
    if columns: yield '<cols>' + ''.join(columns) + '</cols>'
    yield '<sheetData>'
    names = [letters(column) for column in range(max(len(values) for values in sheet.header))]
    def row(number, values, style):
        while len(names) < len(values): names.append(letters(len(names)))
        return f'<row r="{number}">' + ''.join(_cell(names[column], number, value, strings, style) for column, value in enumerate(values)) + '</row>'
    for number, values in enumerate(sheet.header, 1):
        yield row(number, values, ' s="1"')
    count = 0
    for values in sheet.rows:
        count += 1
        if count > MAX_ROWS - frozen: raise ValueError(f'工作表“{sheet.name}”的行数超过了 Excel 的上限（{MAX_ROWS} 行）。')
        yield row(frozen + count, values, '')
    yield '</sheetData>'
    if count and sheet.filt:
        yield f'<autoFilter ref="A{frozen}:{names[-1]}{frozen + count}"/>'
    yield '</worksheet>'


def write_workbook(path, sheets):
    """Write ``sheets`` (a list of :class:`Sheet`) to ``path`` as one .xlsx file. Written to a file
    beside it first, so that a failure leaves no half workbook behind. Returns ``path``."""
    path = Path(path); sheets = list(sheets)
    names, taken = [], set()
    for sheet in sheets:
        if not 1 <= len(sheet.header) <= 2: raise ValueError('工作表的表头要有一行或两行。')
        names.append(_sheet_name(sheet.name, taken)); taken.add(names[-1])
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.part')
    try:
        with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as archive:
            parts = [f'/xl/worksheets/sheet{number}.xml' for number in range(1, len(sheets) + 1)]
            archive.writestr('[Content_Types].xml', HEAD + f'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                             '<Default Extension="xml" ContentType="application/xml"/>'
                             f'<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                             '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
                             '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
                             + ''.join(f'<Override PartName="{part}" ContentType="{SHEET_TYPE}"/>' for part in parts) + '</Types>')
            archive.writestr('_rels/.rels', HEAD + f'<Relationships xmlns="{PACKAGE}">'
                             f'<Relationship Id="rId1" Type="{DOCUMENT}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
            count = len(sheets)
            archive.writestr('xl/workbook.xml', HEAD + f'<workbook xmlns="{MAIN}" xmlns:r="{DOCUMENT}">'
                             '<bookViews><workbookView xWindow="0" yWindow="0" windowWidth="24000" windowHeight="14000"/></bookViews><sheets>' +
                             ''.join(f'<sheet name={quoteattr(name)} sheetId="{number}" r:id="rId{number}"/>' for number, name in enumerate(names, 1)) +
                             '</sheets></workbook>')
            # Every part the workbook uses has to be listed here, styles included, or Excel cannot open the file
            archive.writestr('xl/_rels/workbook.xml.rels', HEAD + f'<Relationships xmlns="{PACKAGE}">' +
                             ''.join(f'<Relationship Id="rId{number}" Type="{DOCUMENT}/worksheet" Target="worksheets/sheet{number}.xml"/>'
                                     for number in range(1, count + 1)) +
                             f'<Relationship Id="rId{count + 1}" Type="{DOCUMENT}/styles" Target="styles.xml"/>' +
                             f'<Relationship Id="rId{count + 2}" Type="{DOCUMENT}/sharedStrings" Target="sharedStrings.xml"/></Relationships>')
            archive.writestr('xl/styles.xml', STYLES)
            strings = _Strings()
            for part, sheet in zip(parts, sheets):
                with archive.open(part[1:], 'w') as stream:        # the rows go in as they are made
                    for piece in _worksheet(sheet, strings): stream.write(piece.encode('utf8'))
            archive.writestr('xl/sharedStrings.xml', strings.xml())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path
