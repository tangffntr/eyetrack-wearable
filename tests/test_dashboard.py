"""The dashboard's data, the standalone page, and the three PNG figures."""
import numpy as np
import pytest

from eyetrack import dashboard, metrics
from eyetrack.metrics import PARAMS, core

CALIBRATION = {'method_zh': '卡片标定', 'fit_points': 8, 'in_sample': 4., 'cross_validated': 9., 'held_out': None}


def plan_rows(seconds=4., centre=(600., 400.)):
    rows = []
    steps = int(seconds * 120)
    for k in range(steps):
        wobble = np.random.default_rng(k).normal(0, 3)
        rows.append({'eye_frame': k + 1, 'host_us': 10_000 + int(k / 120 * 1e6), 'pupil_ok': True, 'gaze_ok': True,
                     'mapping_status': 'mapped_in_support', 'x': centre[0] + wobble, 'y': centre[1] + wobble,
                     'pupil': 58. + wobble * .1})
    return rows, [r['host_us'] / 1e6 - 0.01 for r in rows]


@pytest.fixture
def computed():
    rows, times = plan_rows()
    params = dict(PARAMS)
    summary, fixations, saccades, gaps, stretches, windows, objects = core(rows, times, (1920., 1080.), params, CALIBRATION)
    return rows, times, summary, fixations, saccades, gaps, stretches, windows, objects


def test_build_carries_everything_the_page_needs(computed):
    rows, times, summary, fixations, saccades, gaps, stretches, windows, objects = computed
    figures = {'scene': 'data:image/jpeg;base64,AAA', 'heatmap': 'data:image/jpeg;base64,BBB'}
    data = dashboard.build(summary, fixations, saccades, gaps, stretches, windows, rows, times, figures, None, {}, name='demo')
    assert data['recording'] == 'demo' and data['meta']['param_zh']['radius_px']
    assert data['headline']['fixations'] >= 1 and data['fixations'][0]['ms'] > 0
    assert len(data['timeline']['pupil']) == len(data['timeline']['pupil_t'])
    assert data['windows'] == windows and data['grid'] is not None and data['objects'] is None
    assert data['images']['scene'].startswith('data:image/jpeg')
    assert data['quality']['gaze_valid_rate'] == summary['quality']['gaze_valid_rate'] and data['quality']['levels']
    assert data['excel'] is None                                               # said by the metrics step once the workbook is written


def test_the_page_reads_only_fields_that_build_writes(computed):
    """dashboard.js reads the data by name. A field it reads that build() does not write makes the page stop
    half-way (2026-12-11: 'quality' was missing; the dashboard said it could not reach the service)."""
    import re
    rows, times, summary, fixations, saccades, gaps, stretches, windows, objects = computed
    data = dashboard.build(summary, fixations, saccades, gaps, stretches, windows, rows, times, {'scene': '', 'heatmap': ''}, None, {}, name='demo')
    script = (dashboard.WEB / 'dashboard.js').read_text(encoding='utf8')
    read = set(re.findall(r'\b(?:this\.data|self2?\.data|d)\.([A-Za-z_]\w*)', script))
    assert 'quality' in read and 'self2' not in script                            # the check sees what once went wrong
    assert not [name for name in sorted(read) if name not in data]


def test_build_carries_the_quality_block_with_and_without_objects(computed):
    rows, times, summary, fixations, saccades, gaps, stretches, windows, objects = computed
    looked = {'rows': [{'id': 3, 'class': 'cup', 'first_seen_s': 1., 'visible_ms': 2000, 'first_fix_s': 1.2, 'fixations': 2, 'fix_ms': 400, 'share': .5, 'revisits': 1,
                        'class_votes': 'cup 9, bowl 1'}],
              'classes': [{'class': 'cup', 'objects': 1, 'fixations': 2, 'fix_ms': 400}], 'transitions': [{'from': 3, 'to': 4, 'count': 1}],
              'objects_seen': 4, 'objects_looked': 1, 'time_share': .5, 'coverage': .93, 'elsewhere': {'not_in_a_box': 700}}
    data = dashboard.build(summary, fixations, saccades, gaps, stretches, windows, rows, times, {'scene': '', 'heatmap': ''}, looked, {'3': 'data:image/jpeg;base64,AAA'})
    assert data['quality']['levels']['eye_fps'] == 'ok'
    assert data['objects']['rows'][0]['thumb'].startswith('data:image/jpeg') and data['objects']['objects_seen'] == 4
    assert data['objects']['coverage'] == .93 and data['objects']['elsewhere'] == {'not_in_a_box': 700}      # what the page says about the time off the objects


def test_the_standalone_page_contains_the_data(tmp_path, computed):
    rows, times, summary, fixations, saccades, gaps, stretches, windows, objects = computed
    data = dashboard.build(summary, fixations, saccades, gaps, stretches, windows, rows, times,
                           {'scene': 'data:image/jpeg;base64,AAA', 'heatmap': 'data:image/jpeg;base64,BBB'}, None, {}, name='demo')
    dashboard.write_dashboard(tmp_path, data)
    saved = (tmp_path / 'dashboard.json').read_text(encoding='utf8')
    assert '"recording": "demo"' in saved and '"gaps": []' in saved
    page = (tmp_path / '数据大屏.html').read_text(encoding='utf8')
    assert 'DASHBOARD_DATA' in page and '.dash' in page and 'fetchAndRender' in page and '</html>' in page
    assert page.index('<style>') < page.index('<script')                       # styles come before the code


def test_the_figures_are_written_and_returned(tmp_path, computed):
    rows, times, summary, fixations, saccades, gaps, stretches, windows, objects = computed
    middle = np.zeros((1080, 1920, 3), np.uint8); middle[:, :, 2] = 40          # a dark reddish scene frame
    figures = dashboard.write_figures(tmp_path, rows, times, fixations, saccades, gaps, stretches, middle, dict(PARAMS))
    assert figures['scene'].startswith('data:image/jpeg;base64,') and len(figures['heatmap']) > 1000
    for name in ('落点分布.png', '扫视路径.png', '时间轴.png'):
        assert (tmp_path / name).stat().st_size > 5000, name


def test_a_segment_without_one_gaze_point_still_gets_its_dashboard(tmp_path):
    """Until 2026-12-16 a task segment with nothing valid in it stopped at the report: no dashboard was written."""
    from test_metrics import build
    rows, times = build([('blink', .5), ('out', 1.0), ('blink', .5)])
    summary, fixations, saccades, gaps, stretches, windows, objects = core(rows, times, (1920., 1080.), dict(PARAMS), CALIBRATION)
    assert summary['fixations']['count'] == 0 and fixations == [] and windows
    middle = np.zeros((1080, 1920, 3), np.uint8)
    figures = dashboard.write_figures(tmp_path, rows, times, fixations, saccades, gaps, stretches, middle, dict(PARAMS))
    data = dashboard.build(summary, fixations, saccades, gaps, stretches, windows, rows, times, figures, None, {}, name='empty')
    assert data['fixations'] == [] and data['headline']['fixations'] == 0 and data['quality']['support_share'] is None
    dashboard.write_dashboard(tmp_path, data)
    assert (tmp_path / '数据大屏.html').is_file()


def test_a_target_thumbnail_becomes_a_data_url(tmp_path):
    import cv2
    image = np.full((40, 60, 3), 90, np.uint8)
    cv2.imwrite(str(tmp_path / 'thumb_1.jpg'), image)
    url = dashboard.data_url_image(tmp_path / 'thumb_1.jpg')
    assert url and url.startswith('data:image/jpeg;base64,')
