"""The workbook writer: what goes into an .xlsx file, read back from the file itself. (Whether Excel itself
opens the result without repairing it was checked by hand on 2026-12-14 with Excel 16, the strict way.)"""
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from eyetrack.xlsx import MAX_ROWS, Sheet, letters, write_workbook

MAIN = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def read(path):
    """The sheets of a workbook as lists of Python values, read from the XML: ``{name: (rows, sheet root)}``.
    A cell comes back as text, as a float, as True/False, or as None."""
    archive = zipfile.ZipFile(path)
    assert archive.testzip() is None
    strings = [''.join(t.text or '' for t in si.iter(MAIN + 't')) for si in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
    names = [sheet.get('name') for sheet in ET.fromstring(archive.read('xl/workbook.xml')).iter(MAIN + 'sheet')]
    out = {}
    for number, name in enumerate(names, 1):
        root = ET.fromstring(archive.read(f'xl/worksheets/sheet{number}.xml'))
        rows = []
        for row in root.iter(MAIN + 'row'):
            values = {}
            for cell in row:
                value = cell.find(MAIN + 'v')
                if cell.get('t') == 's': value = strings[int(value.text)]
                elif cell.get('t') == 'b': value = value.text == '1'
                elif value is not None: value = float(value.text)
                column = 0
                for char in cell.get('r'):
                    if char.isalpha(): column = column * 26 + ord(char) - 64
                values[column - 1] = value
            rows.append([values.get(k) for k in range(max(values) + 1)] if values else [])
        out[name] = (rows, root)
    return out


def test_text_numbers_and_blanks_come_back_as_they_were_written(tmp_path):
    path = tmp_path / 'book.xlsx'
    rows = [['甲 & 乙 <丙> "丁"', 12.5, 7, None, True, False], ['', 0.0, -3, 'x\ty', np.float64(1.25), np.int64(9)],
            ['  两头有空格  ', float('nan'), float('inf'), 1e-05, 12345678901, ' contrôl\x00 ', '中文']]
    write_workbook(path, [Sheet('表一', [['序号', '值'], ['number', 'value']], rows, [10, 20])])
    table, root = read(path)['表一']
    assert table[0] == ['序号', '值'] and table[1] == ['number', 'value']
    assert table[2][:6] == ['甲 & 乙 <丙> "丁"', 12.5, 7.0, None, True, False]
    assert table[3][:6] == [None, 0.0, -3.0, 'x\ty', 1.25, 9.0]                 # numpy's numbers are numbers, too
    assert table[4][:6] == ['  两头有空格  ', None, None, 1e-05, 12345678901.0, ' contrôl ']   # NaN and infinity stay empty; what XML cannot hold is dropped
    # a text that looks like a number stays text
    write_workbook(tmp_path / 'text.xlsx', [Sheet('t', [['a']], [['007', '1e3']])])
    assert read(tmp_path / 'text.xlsx')['t'][0] == [['a'], ['007', '1e3']]


def test_every_part_a_workbook_needs_is_there_and_linked(tmp_path):
    path = tmp_path / 'book.xlsx'
    write_workbook(path, [Sheet('一', [['a']], [[1]]), Sheet('二', [['a', 'b']], [[1, 2], [3, 4]])])
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        types = archive.read('[Content_Types].xml').decode('utf8')
        workbook_rels = archive.read('xl/_rels/workbook.xml.rels').decode('utf8')
        root_rels = archive.read('_rels/.rels').decode('utf8')
        workbook = archive.read('xl/workbook.xml').decode('utf8')
    assert names[0] == '[Content_Types].xml'
    assert {'_rels/.rels', 'xl/workbook.xml', 'xl/_rels/workbook.xml.rels', 'xl/styles.xml', 'xl/sharedStrings.xml',
            'xl/worksheets/sheet1.xml', 'xl/worksheets/sheet2.xml'} <= set(names)
    for part in ('/xl/workbook.xml', '/xl/styles.xml', '/xl/sharedStrings.xml', '/xl/worksheets/sheet1.xml', '/xl/worksheets/sheet2.xml'):
        assert f'PartName="{part}"' in types, part                           # every part says what it is
    assert workbook_rels.count(f'Type="{REL}/worksheet"') == 2 and f'Target="styles.xml"' in workbook_rels \
        and f'Target="sharedStrings.xml"' in workbook_rels                    # without the styles, Excel will not open the file
    assert f'Type="{REL}/officeDocument" Target="xl/workbook.xml"' in root_rels
    assert 'name="一" sheetId="1" r:id="rId1"' in workbook and 'name="二" sheetId="2" r:id="rId2"' in workbook
    for name in names:
        if name.endswith('.xml') or name.endswith('.rels'): ET.fromstring(zipfile.ZipFile(path).read(name))   # well-formed, all of it


def test_the_header_stays_put_the_columns_are_wide_and_a_filter_sits_on_them(tmp_path):
    path = tmp_path / 'book.xlsx'
    write_workbook(path, [Sheet('数据', [['时间（秒）', '值'], ['t_s', 'value']], [[1., 2.], [3., None], [5., 6.]], [12.5, 30]),
                          Sheet('说明', [['项目']], [['a']], filt=False)])
    (rows, root), (notes, note_root) = read(path)['数据'], read(path)['说明']
    assert len(rows) == 5
    pane = root.find(f'.//{MAIN}pane')
    assert pane.get('ySplit') == '2' and pane.get('topLeftCell') == 'A3' and pane.get('state') == 'frozen'
    assert root.find(f'{MAIN}autoFilter').get('ref') == 'A2:B5'                 # from the last header row to the last row
    columns = root.findall(f'.//{MAIN}col')
    assert [(c.get('min'), c.get('width')) for c in columns] == [('1', '12.5'), ('2', '30')]
    assert all(cell.get('s') == '1' for cell in root.find(f'{MAIN}sheetData')[0])     # the header rows carry the header style
    assert note_root.find(f'{MAIN}autoFilter') is None and note_root.find(f'.//{MAIN}pane').get('ySplit') == '1'
    assert all(cell.get('s') is None for row in note_root.find(f'{MAIN}sheetData')[1:] for cell in row)   # only the header is styled


def test_column_names_and_sheet_names_are_checked(tmp_path):
    assert [letters(k) for k in (0, 1, 25, 26, 27, 51, 52, 701, 702)] == ['A', 'B', 'Z', 'AA', 'AB', 'AZ', 'BA', 'ZZ', 'AAA']
    with pytest.raises(ValueError, match='工作表的名字'):
        write_workbook(tmp_path / 'a.xlsx', [Sheet('x' * 32, [['a']], [])])
    with pytest.raises(ValueError, match='工作表的名字'):
        write_workbook(tmp_path / 'b.xlsx', [Sheet('一/二', [['a']], [])])
    with pytest.raises(ValueError, match='工作表的名字'):
        write_workbook(tmp_path / 'c.xlsx', [Sheet('同', [['a']], []), Sheet('同', [['a']], [])])
    with pytest.raises(ValueError, match='表头'):
        write_workbook(tmp_path / 'd.xlsx', [Sheet('一', [], [])])
    assert not list(tmp_path.iterdir())                                     # nothing half-made is left behind


def test_a_sheet_cannot_hold_more_rows_than_excel_allows(tmp_path, monkeypatch):
    monkeypatch.setattr('eyetrack.xlsx.MAX_ROWS', 10)
    with pytest.raises(ValueError, match='上限'):
        write_workbook(tmp_path / 'big.xlsx', [Sheet('一', [['a'], ['a']], ([k] for k in range(20)))])
    assert not list(tmp_path.iterdir())
    write_workbook(tmp_path / 'nine.xlsx', [Sheet('一', [['a'], ['a']], ([k] for k in range(8)))])   # header rows and rows together: ten
    assert len(read(tmp_path / 'nine.xlsx')['一'][0]) == 10


def test_many_rows_come_from_a_generator_and_are_all_written(tmp_path):
    path = tmp_path / 'many.xlsx'
    write_workbook(path, [Sheet('一', [['a', 'b'], ['a', 'b']], ((k, k * .5) for k in range(20000)))])
    (rows, root) = read(path)['一']
    assert len(rows) == 20002 and rows[-1] == [19999.0, 9999.5] and root.find(f'{MAIN}autoFilter').get('ref') == 'A2:B20002'
    assert MAX_ROWS == 1_048_576
