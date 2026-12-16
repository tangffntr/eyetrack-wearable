"""眼动数据.xlsx on eye samples made to a known plan: every frame is a row that says what it belongs to,
the tables hold what the CSV files hold, and the notes explain the range, the columns and the values."""
import pytest

from test_metrics import build
from test_xlsx import read

from eyetrack import workbook
from eyetrack.metrics import PARAMS, core, sample_objects

CALIBRATION = {'method_zh': '卡片标定', 'fit_points': 8, 'in_sample': 4., 'cross_validated': 9., 'held_out': 11.}
SHEETS = ['说明', '指标汇总', '逐帧数据', '注视', '扫视', '不可观测间隔', '眨眼与丢失', '时间窗', '阈值灵敏度']
OBJECT_SHEETS = ['目标兴趣', '目标类别', '目标转移']


def made(with_objects=True):
    """The plan with two fixations on two objects, a saccade and a blink between them, as metrics.compute
    them, with the eye rows beside them the way eye/samples.csv holds them."""
    rows, times = build([('fix', .5, 500, 400), ('sac', .1, 500, 400, 1000, 400), ('fix', .5, 1000, 400), ('blink', .1), ('fix', .4, 1000, 400)])
    detections = None
    if with_objects:
        detections = [{'t': r['t'], 'boxes': [{'id': 1 if r['x'] < 700 else 2, 'class': 'bottle' if r['x'] < 700 else 'cup', 'conf': .8,
                                               'xyxy': [0, 0, 640, 640] if r['x'] < 700 else [700, 100, 1300, 700]}]} for r in rows if r['gaze_ok']]
    for row in rows:
        seen = row['status_2d'] == 'valid'
        row['raw'] = {'confidence_2d': '.95' if seen else '', 'pupil_x_px': '160.25' if seen else '0.0', 'pupil_y_px': '118.5' if seen else '0.0',
                      'ellipse_axis0_px': '58.4' if seen else '0.0', 'ellipse_axis1_px': '60.2' if seen else '0.0', 'ellipse_angle_deg': '30.0' if seen else '-90.0',
                      'status_3d': 'model_estimate' if seen else 'invalid_2d', 'model_confidence': '1.0' if seen else '',
                      'normal_x': '.1', 'normal_y': '-.2', 'normal_z': '-.975', 'model_yaw_deg': '5.86', 'model_pitch_deg': '-11.54',
                      'sphere_x': '.8407', 'sphere_y': '.3021', 'sphere_z': '29.5629', 'sphere_radius': '10.3923'}
    summary, fixations, saccades, gaps, stretches, windows, objects = core(rows, times, (1920., 1080.), dict(PARAMS), CALIBRATION, detections)
    return rows, times, summary, fixations, saccades, gaps, stretches, windows, objects, detections


def written(tmp_path, with_objects=True):
    rows, times, summary, fixations, saccades, gaps, stretches, windows, objects, detections = made(with_objects)
    path = tmp_path / workbook.NAME
    workbook.write(path, name='demo', summary=summary, fixations=fixations, saccades=saccades, gaps=gaps, stretches=stretches, windows=windows,
                   rows=rows, times=times, scene_of=[k + 1 for k in range(len(rows))],
                   hits=sample_objects(rows, times, detections) if detections else None, objects=objects)
    book = read(path)
    keys = [column[0] for column in workbook.FRAMES]
    table = book['逐帧数据'][0]
    assert table[0] == [column[1] for column in workbook.FRAMES] and table[1] == keys    # Chinese names over the English ones
    # a row stops at its last cell that holds something; the rest is read as empty here
    frames = [row + [None] * (len(keys) - len(row)) for row in table[2:]]
    everything = (rows, times, summary, fixations, saccades, gaps, stretches, windows, objects, detections)
    return {key: index for index, key in enumerate(keys)}, frames, book, everything


def test_every_frame_is_a_row_that_says_what_it_belongs_to(tmp_path):
    column, frames, book, (rows, times, summary, fixations, saccades, gaps, stretches, windows, objects, detections) = written(tmp_path)
    pick = lambda name: [row[column[name]] for row in frames]
    assert list(book) == SHEETS[:8] + OBJECT_SHEETS + SHEETS[8:]
    assert len(frames) == len(rows) and all(len(row) == len(column) for row in frames)
    assert pick('frame_index') == [float(k + 1) for k in range(len(rows))] and pick('scene_frame') == pick('frame_index')
    assert pick('t_task_s')[0] == 0. and abs(pick('t_s')[-1] - times[-1]) < 1e-3 and pick('time_window') == [1.] * len(rows)
    # a fixation takes as many frames as its table says; every saccade, every gap and every pupil-less stretch is there
    where = {name: [k for k, value in enumerate(pick(name)) if value] for name in ('fixation_id', 'saccade_id', 'loss_id', 'gap_id')}
    assert sorted(set(pick('fixation_id')) - {None}) == [float(f['id']) for f in fixations]
    assert sum(1 for value in pick('fixation_id') if value) == sum(f['n'] for f in fixations)
    assert sorted(set(pick('saccade_id')) - {None}) == [float(s['id']) for s in saccades]
    assert sorted(set(pick('loss_id')) - {None}) == [float(k + 1) for k in range(len(stretches))]
    assert sorted(set(pick('gap_id')) - {None}) == [float(g['id']) for g in gaps]
    # what a frame is called follows from whether it has a gaze point: fixation and saccade frames have one, the others do not
    assert all(frames[k][column['gaze_valid']] == 1.0 for k, value in enumerate(pick('event')) if value in ('saccade', 'fixation'))
    assert all(frames[k][column['gaze_valid']] == 0.0 for k, value in enumerate(pick('event')) if value in ('gap', 'blink', 'loss', 'no_eyes'))
    assert {frames[k][column['event']] for k in where['saccade_id'] if frames[k][column['gaze_valid']]} == {'saccade'}   # the frames seen across a blink: no saccade is named there
    assert where['gap_id'] and all(frames[k][column['event']] == 'blink' for k in where['gap_id'])   # the gap here is a blink: the stretch names its frames
    # the frames without a pupil: event, blanks where there is nothing to give
    for k in where['loss_id']:
        assert frames[k][column['event']] == 'blink' and frames[k][column['gaze_valid']] == 0.0
        assert all(frames[k][column[name]] is None for name in ('gaze_x_px', 'gaze_y_px', 'gaze_speed_px_s', 'pupil_x_px', 'pupil_axis0_px', 'pupil_diameter_px'))
    # what the eye rows hold comes through column by column
    seen = [k for k, value in enumerate(pick('fixation_id')) if value]
    first = frames[seen[0]]
    assert first[column['pupil_status']] == 'valid' and first[column['pupil_x_px']] == 160.25
    assert first[column['pupil_axis0_px']] == 58.4 and first[column['pupil_axis1_px']] == 60.2
    assert first[column['pupil_diameter_px']] == rows[seen[0]]['pupil']                    # the size the metrics go by
    assert first[column['model_status']] == 'model_estimate' and first[column['normal_z']] == -.975 and first[column['sphere_z']] == 29.5629
    assert first[column['mapping_status']] == 'mapped_in_support' and first[column['gaze_valid']] == 1.0 and abs(first[column['gaze_x_px']] - 500) < 5
    assert first[column['fixation_offset_px']] is not None and first[column['fixation_blink_like']] == 0.0 and first[column['fixation_offset_px']] < 10
    # the object under the gaze point, the same one the fixations were given
    for fixation in fixations:
        inside = [k for k in seen if pick('fixation_id')[k] == fixation['id']]
        assert {frames[k][column['object_id']] for k in inside} == {float(fixation['object_id'])}
    assert {frames[k][column['object_class']] for k in seen} == {'bottle', 'cup'}


def test_the_frame_sheet_and_gaze_events_csv_say_the_same_of_every_frame(tmp_path):
    """Until 2026-12-16 the CSV named only saccades and fixations, and its object columns were always empty."""
    from eyetrack import metrics
    column, frames, book, (rows, times, summary, fixations, saccades, gaps, stretches, windows, objects, detections) = written(tmp_path)
    hits = sample_objects(rows, times, detections)
    metrics.write_tables(tmp_path / 'csv', summary, fixations, saccades, gaps, stretches, windows, rows, times, objects, hits)
    lines = (tmp_path / 'csv' / 'gaze_events.csv').read_text(encoding='utf-8-sig').splitlines()
    assert lines[0].endswith('event,fixation_id,saccade_id,loss_id,gap_id,object_id,object_class') and len(lines) == len(frames) + 1
    for k, line in enumerate(lines[1:]):
        *_, event, fixation, saccade, loss, gap, object_id, object_class = line.split(',')
        assert event == frames[k][column['event']]
        for text, name in ((fixation, 'fixation_id'), (saccade, 'saccade_id'), (loss, 'loss_id'), (gap, 'gap_id'), (object_id, 'object_id')):
            assert (float(text) if text else None) == frames[k][column[name]], (k, name)
        assert object_class == (frames[k][column['object_class']] or '')
    assert ',bottle' in '\n'.join(lines) and ',cup' in '\n'.join(lines)                 # the object of every frame on one


def test_the_event_tables_hold_what_the_csv_tables_hold(tmp_path):
    column, frames, book, (rows, times, summary, fixations, saccades, gaps, stretches, windows, objects, detections) = written(tmp_path)
    fix_table, sac_table, gap_table, loss_table, win_table = (book[name][0] for name in ('注视', '扫视', '不可观测间隔', '眨眼与丢失', '时间窗'))
    assert len(fix_table) == len(fixations) + 2 and len(sac_table) == len(saccades) + 2 and len(gap_table) == len(gaps) + 2
    assert len(loss_table) == len(stretches) + 2 and len(win_table) == len(windows) + 2
    for row, f in zip(fix_table[2:], fixations):
        assert row[:9] == [float(f['id']), round(f['start'], 3), round(f['end'], 3), float(round((f['end'] - f['start']) * 1000)), round(f['x'], 1), round(f['y'], 1),
                           round(f['rms'], 1), float(f['n']), round(f['support_share'] * 100, 1)]
        assert row[9] == float(f['blink_like']) and row[12] == float(f['object_id']) and row[13] == f['object_class']
        assert row[14:18] == [float(f['object_hits']), float(f['object_samples']), 100.0, 'on']      # how sure the object is
    assert fix_table[2][10] is None and fix_table[2][11] == 1.0 and fix_table[3][10] == 1.0      # the saccade runs from the first fixation to the second
    assert fix_table[3][11] is None and fix_table[4][10] is None and fix_table[4][11] is None   # the blink between the second and the third is no saccade
    assert sac_table[2][:9] == [1.0, round(saccades[0]['start'], 3), round(saccades[0]['end'], 3), float(round((saccades[0]['end'] - saccades[0]['start']) * 1000)),
                                round(saccades[0]['amplitude'], 1), float(round(saccades[0]['peak'])), 1.0, 2.0, round(fixations[0]['x'], 1)]
    assert sac_table[2][12:] == [float(saccades[0]['valid_samples']), float(saccades[0]['samples'])]
    assert gap_table[0][:3] == ['间隔编号', '开始（秒）', '结束（秒）'] and len(gap_table[2:]) == 1
    assert gap_table[2] == [1.0, round(gaps[0]['start'], 3), round(gaps[0]['end'], 3), float(round((gaps[0]['end'] - gaps[0]['start']) * 1000)), 2.0, 3.0,
                            float(gaps[0]['valid_samples']), float(gaps[0]['samples'])]
    assert loss_table[2] == [1.0, 'blink', round(stretches[0]['start'], 3), round(stretches[0]['end'], 3), float(round(stretches[0]['ms']))]
    assert win_table[2][:8] == [1.0, windows[0]['start'], windows[0]['end'], float(windows[0]['fixations']), float(windows[0]['mean_fixation_ms']),
                                float(windows[0]['saccades']), float(windows[0]['blinks']), float(windows[0]['pupil_mean_px'])]
    assert win_table[2][8] == pytest.approx(windows[0]['gaze_valid_share'] * 100, abs=.1)
    looked, classes, moves = book['目标兴趣'][0], book['目标类别'][0], book['目标转移'][0]
    # the same numbers as the object tables, the object looked at longest first (the third fixation lies on the cup, too)
    for row, source in zip(looked[2:], objects['rows']):
        assert row[:7] == [float(source['id']), source['class'], float(source['first_seen_s']), float(source['visible_ms']),
                           float(source['first_fix_s']), float(source['fixations']), float(source['fix_ms'])]
        assert row[7] == round(source['share'] * 100, 1) and row[8] == float(source['revisits'])
    assert looked[0][9] == '检测器给过的类别和次数'
    assert looked[2][1] == 'cup' and looked[2][5:7] == [2.0, float(objects['rows'][0]['fix_ms'])] and looked[3][5] == 1.0
    assert sorted(row[0] for row in classes[2:]) == ['bottle', 'cup'] and moves[2] == [1.0, 'bottle', 2.0, 'cup', 1.0]
    assert book['阈值灵敏度'][0][2:] == [[r['radius_px'], r['min_fixation_ms'], float(r['fixations']), None if r['mean_ms'] is None else float(r['mean_ms'])]
                                      for r in summary['sensitivity']]


def test_the_summary_says_what_the_dashboard_says(tmp_path):
    column, frames, book, (rows, times, summary, fixations, saccades, gaps, stretches, windows, objects, detections) = written(tmp_path)
    table = [row for row in book['指标汇总'][0] if len(row) >= 5 and row[4]]
    by_key = {row[4]: row for row in table}
    q = summary['quality']
    assert by_key['fixations.count'][:4] == ['注视', '次数', float(summary['fixations']['count']), '次']
    assert by_key['fixations.mean_ms'][2] == summary['fixations']['mean_ms'] and by_key['fixations.mean_ms'][3] == '毫秒'
    assert by_key['quality.gaze_valid_rate'][2] == round(q['gaze_valid_rate'] * 100, 1) and by_key['quality.gaze_valid_rate'][3] == '%'   # rates are percent
    assert by_key['quality.precision_px'][2] == q['precision_px'] and by_key['quality.precision_px'][5]                  # a note says what it is
    assert by_key['objects.objects_seen'][2:4] == [2.0, '个'] and by_key['calibration.held_out'][2] == 11.0
    assert by_key['gaps.count'][:4] == ['扫视', '不可观测间隔', float(summary['gaps']['count']), '段']
    assert by_key['objects.coverage'][2] == 100.0 and by_key['params.saccade_max_ms'][2:4] == [150.0, '毫秒']
    assert by_key['params.radius_px'][:4] == ['事件识别参数', '注视离散度半径', 50.0, '像素']
    assert sum(1 for key in by_key if key.startswith('distribution.grid')) == 9                         # the nine cells, each named once
    assert len(by_key) == len(table)                                                                  # every metric named once


def test_the_notes_explain_the_range_the_columns_and_the_values(tmp_path):
    column, frames, book, _ = written(tmp_path)
    notes = book['说明'][0]
    assert notes[0] == ['项目', '内容'] and notes[1] == ['录像', 'demo']
    first = {row[0]: row[1] for row in notes if len(row) == 2}
    assert first['任务段（秒）'].startswith('0.0 – 1.5') and first['标定方式'] == '卡片标定' and '目标检测叠加视频' in first['目标']
    assert '过半' in first['目标'] and '150 毫秒' in first['扫视'] and '不算扫视' in first['不可观测间隔']
    for key, label, note in workbook.FRAMES:
        assert first[key] == (f'{label}：{note}' if note else label), key                        # every column of the frame sheet is explained
    for value in ('mapped_in_support', 'extrapolated', 'gap', 'blink', 'no_eyes', 'model_estimate', 'on', 'not_in_a_box'):
        assert f'    {value}' in first, value                                                    # and every value it can hold
    assert 'skiprows=[0]' in first['用 pandas 读'] and first['    blink'].startswith('疑似眨眼')


def test_without_object_detection_there_are_no_object_sheets(tmp_path):
    column, frames, book, _ = written(tmp_path, with_objects=False)
    assert list(book) == SHEETS
    assert all(row[column['object_id']] is None and row[column['object_class']] is None for row in frames)
    assert not any(row and row[0] == '目标' for row in book['说明'][0])


def test_a_recording_longer_than_a_sheet_gets_a_second_frame_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr(workbook, 'FRAMES_PER_SHEET', 100)
    column, frames, book, _ = written(tmp_path)
    assert list(book) == ['说明', '指标汇总', '逐帧数据', '逐帧数据2', '注视', '扫视', '不可观测间隔', '眨眼与丢失', '时间窗'] + OBJECT_SHEETS + ['阈值灵敏度']
    second = book['逐帧数据2'][0]
    assert len(frames) == 100 and frames[-1][column['frame_index']] == 100.                            # the first sheet is filled to its limit ...
    assert second[:2] == book['逐帧数据'][0][:2]                                                     # ... the next has the same two header rows
    assert second[2][column['frame_index']] == 101. and second[-1][column['frame_index']] == float(100 + len(second) - 2)   # ... and goes on where it ended
