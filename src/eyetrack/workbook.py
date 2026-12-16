"""眼动数据.xlsx: the data of one task segment as one Excel workbook, for later research.

    from eyetrack import workbook
    workbook.write(metrics / '眼动数据.xlsx', name=..., summary=..., fixations=..., saccades=..., stretches=...,
                   windows=..., rows=..., times=..., scene_of=..., hits=..., objects=...)

:mod:`eyetrack.metrics` calls it once the tables are computed, so the workbook says the same as the CSV
files and the dashboard and covers the same range (the task segment). Its sheets:

- 说明 — the recording, the range, the calibration, the parameters, and what every column and value means;
- 指标汇总 — every metric with its unit, as the dashboard's headline and quality rows have it;
- 逐帧数据 — one row per eye frame: the pupil, the 3D eye model, the gaze point, its speed, the event
  the frame belongs to, and the object it lies in;
- 注视, 扫视, 不可观测间隔, 眨眼与丢失, 时间窗 — one row per event or per window (an unobservable gap is the
  stretch between two fixations that is not a saccade: too long, or the gaze point is mostly missing);
- 目标兴趣, 目标类别, 目标转移 — only when objects were detected; 阈值灵敏度.

The data sheets have two header rows: the Chinese name with its unit, and under it the English name
(``pandas.read_excel(path, sheet_name='逐帧数据', skiprows=[0])`` then takes the English one). Positions
are pixels (of the scene picture, or of the eye camera's for the pupil), durations milliseconds, rates
percent — nothing is converted to degrees or millimetres.
"""
from __future__ import annotations
import math
import unicodedata
from itertools import islice

from .metrics import OBJECT_MIN_SAMPLES, OBJECT_RESULT_ZH, PARAM_ZH, sample_labels
from .xlsx import Sheet, write_workbook

NAME = '眼动数据.xlsx'
FRAMES_PER_SHEET = 1_000_000        # a sheet holds 1,048,576 rows; a longer recording gets a second 逐帧数据 sheet
GRADES = {'ok': '好', 'mid': '一般', 'bad': '差'}
# 逐帧数据: English name, Chinese name with its unit, what it means
FRAMES = [
    ('frame_index', '序号', '这段里的第几个眼帧，从 1 起'),
    ('eye_frame', '眼帧号', '录像里眼相机的帧号（eye-frames.csv 的 frame），从 1 起'),
    ('t_s', '时间（秒）', '从第一个场景帧算起，录像开头是 0'),
    ('t_task_s', '任务段内时间（秒）', '从任务段起点算起'),
    ('host_batch_us', '主机时间戳（微秒）', '手机收到这一帧的时间，和 eye-frames.csv 里的一样'),
    ('scene_frame', '场景帧号', '这一帧之前最近的场景帧（environment-frames.csv 的 frame）'),
    ('pupil_status', '瞳孔检测状态', '二维瞳孔检测的结果；取值见“说明”'),
    ('pupil_confidence', '瞳孔检测置信度（0–1）', ''),
    ('pupil_x_px', '瞳孔中心 X（像素）', '眼相机画面里的位置，原点在左上角；没有检出瞳孔时为空'),
    ('pupil_y_px', '瞳孔中心 Y（像素）', '同上'),
    ('pupil_axis0_px', '瞳孔椭圆轴 0（像素）', '二维椭圆的一条直径；没有检出瞳孔时为空'),
    ('pupil_axis1_px', '瞳孔椭圆轴 1（像素）', '二维椭圆的另一条直径；没有检出瞳孔时为空'),
    ('pupil_diameter_px', '瞳孔长轴（像素）', '两条轴里较长的一条；各项“瞳孔大小”指标用的就是它'),
    ('pupil_angle_deg', '瞳孔椭圆角度（度）', '没有检出瞳孔时为空'),
    ('model_status', '三维眼模型状态', '三维眼模型对这一帧的结果；取值见“说明”'),
    ('model_confidence', '三维眼模型置信度（0–1）', ''),
    ('normal_x', '光轴方向 X', '眼球光轴（瞳孔平面的法线）在眼相机坐标系里的方向：X 向右、Y 向下、Z 指向眼睛；直视前方时约为 (0, 0, -1)'),
    ('normal_y', '光轴方向 Y', '同上'),
    ('normal_z', '光轴方向 Z', '同上'),
    ('model_yaw_deg', '光轴水平角（度）', '由光轴方向算出，只作诊断，不是标定后的视线角'),
    ('model_pitch_deg', '光轴垂直角（度）', '同上'),
    ('sphere_x', '眼球中心 X', '三维眼模型估计的眼球中心，眼相机坐标系；尺度是模型内部的，没有标定成毫米'),
    ('sphere_y', '眼球中心 Y', '同上'),
    ('sphere_z', '眼球中心 Z', '同上'),
    ('sphere_radius', '眼球半径', '三维眼模型估计的眼球半径，尺度同上'),
    ('mapping_status', '注视点状态', '瞳孔位置映射到场景画面的结果；取值见“说明”'),
    ('gaze_valid', '注视点有效（1 是，0 否）', '注视点状态是“标定范围内”或“外推”，也就是视频里画出来的点'),
    ('gaze_x_px', '注视点 X（像素）', '场景画面里的位置，原点在左上角；无效时为空'),
    ('gaze_y_px', '注视点 Y（像素）', '同上'),
    ('gaze_speed_px_s', '注视速度（像素/秒）', '离上一个有效注视点的距离除以时间差（40 毫秒以内）'),
    ('fixation_offset_px', '离注视中心的距离（像素）', '在注视里时离这个注视中心的距离；不在注视里为空'),
    ('event', '事件', 'fixation 注视、saccade 扫视、gap 不可观测间隔、blink 疑似眨眼、loss 信号丢失、no_eyes 未见眼睛；空是没有归类的帧。没有注视点的帧按瞳孔丢失段算。和 gaze_events.csv 的“事件”一列相同'),
    ('fixation_id', '注视编号', '“注视”表里的编号'),
    ('fixation_blink_like', '这个注视疑似眨眼（1 是）', '被标为疑似眨眼的注视，没有计入注视统计'),
    ('saccade_id', '扫视编号', '“扫视”表里的编号'),
    ('loss_id', '瞳孔丢失段编号', '“眨眼与丢失”表里的编号；这段时间没有检出瞳孔'),
    ('gap_id', '间隔编号', '“不可观测间隔”表里的编号；两个注视之间不算扫视的间隔'),
    ('time_window', '时间窗序号', '“时间窗”表里的序号'),
    ('object_id', '目标编号', '注视点落在哪个检出目标的框里；“目标兴趣”表里的编号'),
    ('object_class', '目标类别', '检出目标的类别，COCO 的 80 类之一，英文'),
]
PUPIL_STATES = ('valid', 'no_pupil', 'low_confidence', 'implausible_axes', 'invalid_ellipse', 'nonfinite_detection',
                'center_out_of_frame', 'not_processed')
MODEL_STATES = ('model_estimate', 'warmup_estimate', 'post_gap_estimate', 'model_out_of_range', 'low_3d_detection_confidence',
                'invalid_model_geometry', 'nonfinite_model', 'invalid_2d', 'not_requested', 'processing_error')
MAPPING_STATES = ('mapped_in_support', 'extrapolated', 'out_of_scene', 'nonfinite_input', 'nonfinite_mapping')
EVENTS = ('fixation', 'saccade', 'gap', 'blink', 'loss', 'no_eyes')
OBJECT_RESULTS = ('on', 'no_detection', 'not_in_a_box', 'few_hits')
STATE_ZH = {
    'valid': '已检出瞳孔', 'no_pupil': '没有检出瞳孔', 'low_confidence': '置信度低，没有采用',
    'implausible_axes': '瞳孔大小异常（椭圆两轴不合常理），没有采用', 'invalid_ellipse': '没有检出瞳孔',
    'nonfinite_detection': '检测结果无效', 'center_out_of_frame': '瞳孔出画', 'not_processed': '没有处理',
    'mapped_in_support': '标定范围内', 'extrapolated': '外推：在标定范围以外，由映射模型外推，误差比范围内的大',
    'out_of_scene': '出画：映射到场景画面之外', 'nonfinite_input': '瞳孔位置无效', 'nonfinite_mapping': '映射结果无效',
    'model_estimate': '有估计', 'warmup_estimate': '模型还在预热，估计不稳', 'post_gap_estimate': '中断之后恢复的估计',
    'model_out_of_range': '超出模型的范围', 'low_3d_detection_confidence': '二维检测的置信度低',
    'invalid_model_geometry': '模型几何无效', 'nonfinite_model': '结果不是有限数', 'invalid_2d': '二维检测无效，没有建模',
    'not_requested': '没有要求三维模型', 'processing_error': '处理出错',
    'fixation': '注视', 'saccade': '扫视（两个注视之间，短，且多数采样点有注视点）',
    'gap': '不可观测间隔（两个注视之间太长，或多数采样点没有注视点；不算扫视）',
    'blink': '疑似眨眼（瞳孔消失 40–400 毫秒）',
    'loss': '信号丢失（瞳孔消失 0.4–2 秒）', 'no_eyes': '未见眼睛（瞳孔消失超过 2 秒）',
    'on': '看了这个目标', 'no_detection': '没有检测结果：这段时间附近没有检测样本，不能判断看没看目标',
    'not_in_a_box': '注视点不在任何一个检出目标的框里', 'few_hits': '落在同一个框里的采样点太少',
}
UNITS = {'_px': '像素', '_ms': '毫秒', '_s': '秒'}
GRID = ('左上', '中上', '右上', '左中', '正中', '右中', '左下', '正下', '右下')
# 事件表: title, Chinese names, English names, how many units wide a column is at least
FIXATIONS = (['注视编号', '开始（秒）', '结束（秒）', '时长（毫秒）', '注视中心 X（像素）', '注视中心 Y（像素）', '离散度（像素）', '样本数',
              '标定范围内样本占比（%）', '疑似眨眼（1 是）', '进入前的扫视编号', '离开时的扫视编号', '目标编号', '目标类别',
              '落在目标框内的采样点数', '这段注视的采样点数', '有检测结果的采样点占比（%）', '目标判定'],
             ['fixation_id', 'start_s', 'end_s', 'duration_ms', 'x_px', 'y_px', 'rms_px', 'n_samples', 'support_share_pct',
              'suspected_blink', 'saccade_before', 'saccade_after', 'object_id', 'object_class',
              'object_hits', 'object_samples', 'object_covered_pct', 'object_result'])
SACCADES = (['扫视编号', '开始（秒）', '结束（秒）', '时长（毫秒）', '幅度（像素）', '峰值速度（像素/秒）', '起点注视编号', '终点注视编号',
             '起点 X（像素）', '起点 Y（像素）', '终点 X（像素）', '终点 Y（像素）', '有注视点的采样点数', '采样点数'],
            ['saccade_id', 'start_s', 'end_s', 'duration_ms', 'amplitude_px', 'peak_speed_px_s', 'from_fixation', 'to_fixation',
             'from_x_px', 'from_y_px', 'to_x_px', 'to_y_px', 'valid_samples', 'samples'])
GAPS = (['间隔编号', '开始（秒）', '结束（秒）', '时长（毫秒）', '起点注视编号', '终点注视编号', '有注视点的采样点数', '采样点数'],
        ['gap_id', 'start_s', 'end_s', 'duration_ms', 'from_fixation', 'to_fixation', 'valid_samples', 'samples'])
LOSSES = (['编号', '类别', '开始（秒）', '结束（秒）', '时长（毫秒）'], ['loss_id', 'kind', 'start_s', 'end_s', 'duration_ms'])
WINDOWS = (['时间窗序号', '开始（秒）', '结束（秒）', '注视次数', '平均注视时长（毫秒）', '扫视次数', '眨眼次数', '瞳孔大小（像素）', '注视有效率（%）'],
           ['time_window', 'start_s', 'end_s', 'fixation_count', 'mean_fixation_ms', 'saccade_count', 'blink_count', 'pupil_mean_px', 'gaze_valid_pct'])
OBJECTS = (['目标编号', '类别', '第一次检出（秒）', '第一次到最后一次检出的间隔（毫秒）', '首次注视（秒）', '注视次数', '注视时长（毫秒）', '占全部注视时间的比例（%）', '回看次数',
            '检测器给过的类别和次数'],
           ['object_id', 'object_class', 'first_seen_s', 'visible_ms', 'first_fix_s', 'fixations', 'fix_ms', 'share_pct', 'revisits', 'class_votes'])
CLASSES = (['类别', '目标数', '注视次数', '注视时长（毫秒）'], ['object_class', 'objects', 'fixations', 'fix_ms'])
TRANSITIONS = (['从目标编号', '从目标类别', '到目标编号', '到目标类别', '次数'], ['from_object', 'from_class', 'to_object', 'to_class', 'count'])
SENSITIVITY = (['离散度半径（像素）', '最短注视时长（毫秒）', '注视次数', '平均时长（毫秒）'], ['radius_px', 'min_fixation_ms', 'fixations', 'mean_ms'])
SUMMARY = (['类别', '指标', '数值', '单位', '英文名', '分档或说明'], ['group', 'metric', 'value', 'unit', 'key', 'note'])


def percent(value):
    return None if value is None else round(value * 100, 1)


def _number(text, digits=None):
    """A number out of a cell of eye/samples.csv (text); None when the cell is empty or holds no number."""
    if text in (None, ''): return None
    try: value = float(text)
    except (TypeError, ValueError): return None
    return round(value, digits) if digits is not None else value


def width(label):
    """A column wide enough for its header: a CJK character counts as two."""
    size = sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in str(label))
    return max(9, size + 2)


def frame_rows(rows, times, fixations, labels, window_s, scene_of, hits):
    """The rows of 逐帧数据, one list per eye frame, in the order of ``FRAMES``. ``labels`` comes from
    :func:`eyetrack.metrics.sample_labels`: the event of every frame and the four ids, the same as in the CSV."""
    centre = {f['id']: (f['x'], f['y']) for f in fixations}
    blink_like = {f['id']: int(f['blink_like']) for f in fixations}
    begin = times[0]
    count = max(1, math.ceil((times[-1] - begin) / window_s - 1e-9))       # as many windows as the windows table has
    for index, (row, t) in enumerate(zip(rows, times)):
        raw = row.get('raw') or {}
        seen = row['status_2d'] == 'valid'                       # only a detected pupil has a position and a size
        ellipse = raw if seen else {}
        event, fixation, saccade, loss, gap = labels[index]      # named the way the CSV names it (metrics.sample_labels)
        hit = hits[index] if hits else None
        valid = row['gaze_ok']
        offset = None
        if fixation and valid:
            offset = round(math.hypot(row['x'] - centre[fixation][0], row['y'] - centre[fixation][1]), 1)
        yield [
            index + 1, row.get('eye_frame', index + 1), round(t, 4), round(t - begin, 4), row.get('host_us'),
            scene_of[index] if scene_of else None,
            row['status_2d'], _number(raw.get('confidence_2d'), 3),
            _number(ellipse.get('pupil_x_px'), 2), _number(ellipse.get('pupil_y_px'), 2),
            _number(ellipse.get('ellipse_axis0_px'), 2), _number(ellipse.get('ellipse_axis1_px'), 2),
            round(row['pupil'], 2) if row['pupil'] is not None else None, _number(ellipse.get('ellipse_angle_deg'), 1),
            raw.get('status_3d'), _number(raw.get('model_confidence'), 3),
            _number(raw.get('normal_x'), 4), _number(raw.get('normal_y'), 4), _number(raw.get('normal_z'), 4),
            _number(raw.get('model_yaw_deg'), 2), _number(raw.get('model_pitch_deg'), 2),
            _number(raw.get('sphere_x'), 4), _number(raw.get('sphere_y'), 4), _number(raw.get('sphere_z'), 4),
            _number(raw.get('sphere_radius'), 4),
            row['mapping_status'], int(valid),
            round(row['x'], 2) if valid else None, round(row['y'], 2) if valid else None,
            round(row['speed'], 1) if row.get('speed') is not None else None,
            offset,
            event,
            fixation, blink_like.get(fixation), saccade, loss, gap,
            min(int((t - begin) // window_s), count - 1) + 1,
            hit[0] if hit else None, hit[1] if hit else None,
        ]


def fixation_rows(fixations, saccades):
    """注视, one row per fixation; the three object columns say how sure the object is."""
    before = {s['to']: s['id'] for s in saccades}; after = {s['from']: s['id'] for s in saccades}
    return [[f['id'], round(f['start'], 3), round(f['end'], 3), round((f['end'] - f['start']) * 1000), round(f['x'], 1), round(f['y'], 1),
             round(f['rms'], 1), f['n'], percent(f.get('support_share')), int(f['blink_like']),
             before.get(f['id']), after.get(f['id']), f.get('object_id'), f.get('object_class'),
             f.get('object_hits'), f.get('object_samples'), percent(f.get('object_covered')), f.get('object_result') or ''] for f in fixations]


def saccade_rows(fixations, saccades):
    by_id = {f['id']: f for f in fixations}
    def spot(number, axis): return round(by_id[number][axis], 1) if number in by_id else None
    return [[s['id'], round(s['start'], 3), round(s['end'], 3), round((s['end'] - s['start']) * 1000), round(s['amplitude'], 1),
             round(s['peak']) if s['peak'] is not None else None, s['from'], s['to'],
             spot(s['from'], 'x'), spot(s['from'], 'y'), spot(s['to'], 'x'), spot(s['to'], 'y'), s['valid_samples'], s['samples']] for s in saccades]


def gap_rows(gaps):
    return [[g['id'], round(g['start'], 3), round(g['end'], 3), round((g['end'] - g['start']) * 1000), g['from'], g['to'],
             g['valid_samples'], g['samples']] for g in gaps]


def loss_rows(stretches):
    return [[number, s['kind'], round(s['start'], 3), round(s['end'], 3), round(s['ms'])] for number, s in enumerate(stretches, 1)]


def window_rows(windows):
    return [[number, w['start'], w['end'], w['fixations'], w['mean_fixation_ms'], w['saccades'], w['blinks'], w['pupil_mean_px'],
             percent(w['gaze_valid_share'])] for number, w in enumerate(windows, 1)]


def object_rows(objects):
    """The three object tables, with the class named beside every number in the transitions."""
    names = {r['id']: r['class'] for r in objects['rows']}
    looked = [[r['id'], r['class'], r.get('first_seen_s'), r.get('visible_ms'), r['first_fix_s'], r['fixations'], r['fix_ms'],
               percent(r['share']), r['revisits'], r.get('class_votes') or ''] for r in objects['rows']]
    classes = [[c['class'], c['objects'], c['fixations'], c['fix_ms']] for c in objects['classes']]
    moves = [[t['from'], names.get(t['from']), t['to'], names.get(t['to']), t['count']] for t in objects['transitions']]
    return looked, classes, moves


def summary_rows(summary, objects):
    """指标汇总: every metric, the way metrics_overview.csv names it."""
    q, f, s, b, p = summary['quality'], summary['fixations'], summary['saccades'], summary['blinks'], summary['pupil']
    c, params = summary['calibration'], summary['params']
    levels = q.get('levels') or {}
    rows = []
    def add(group, name, value, unit, key, note=''):
        rows.append([group, name, value, unit, key, note])
    def grade(key): return GRADES.get(levels.get(key), '')
    add('任务段', '起点', summary['range_s'][0], '秒', 'range_s.0', '从第一个场景帧算起')
    add('任务段', '终点', summary['range_s'][1], '秒', 'range_s.1')
    add('任务段', '时长', summary['duration_s'], '秒', 'duration_s')
    add('数据质量', '眼帧数', q['eye_frames'], '帧', 'quality.eye_frames')
    add('数据质量', '眼相机帧率', q['eye_fps'], '帧/秒', 'quality.eye_fps', grade('eye_fps'))
    add('数据质量', '瞳孔检出率', percent(q['pupil_rate']), '%', 'quality.pupil_rate', grade('pupil_rate'))
    add('数据质量', '注视有效率', percent(q['gaze_valid_rate']), '%', 'quality.gaze_valid_rate', grade('gaze_valid_rate'))
    add('数据质量', '标定范围内占比', percent(q['support_share']), '%', 'quality.support_share', grade('support_share') + '；占有效注视点的比例')
    add('数据质量', '注视稳定度', q['precision_px'], '像素', 'quality.precision_px', '各注视离散度的中位数，越小越稳')
    add('数据质量', '信号丢失', q['loss_s'], '秒', 'quality.loss_s', '瞳孔消失 0.4–2 秒的时间')
    add('数据质量', '未见眼睛', q['no_eyes_s'], '秒', 'quality.no_eyes_s', '瞳孔消失超过 2 秒的时间')
    add('注视', '次数', f['count'], '次', 'fixations.count')
    add('注视', '每分钟次数', f['per_minute'], '次/分', 'fixations.per_minute')
    add('注视', '平均时长', f['mean_ms'], '毫秒', 'fixations.mean_ms')
    add('注视', '中位时长', f['median_ms'], '毫秒', 'fixations.median_ms')
    add('注视', '时长标准差', f['std_ms'], '毫秒', 'fixations.std_ms')
    add('注视', '最长时长', f['max_ms'], '毫秒', 'fixations.max_ms')
    add('注视', '总时长', f['total_s'], '秒', 'fixations.total_s')
    add('注视', '时间占比', percent(f['time_share']), '%', 'fixations.time_share', '注视总时长占任务段时长的比例')
    add('注视', '疑似眨眼的注视', f['blink_like'], '个', 'fixations.blink_like', '被标为疑似眨眼，没有计入注视统计')
    add('扫视', '次数', s['count'], '次', 'saccades.count')
    add('扫视', '每分钟次数', s['per_minute'], '次/分', 'saccades.per_minute')
    add('扫视', '平均幅度', s['mean_amplitude_px'], '像素', 'saccades.mean_amplitude_px')
    add('扫视', '中位幅度', s['median_amplitude_px'], '像素', 'saccades.median_amplitude_px')
    add('扫视', '平均时长', s['mean_ms'], '毫秒', 'saccades.mean_ms')
    add('扫视', '峰值速度中位数', s['peak_median'], '像素/秒', 'saccades.peak_median', f"只统计幅度不小于 {params['peak_speed_min_px']:g} 像素的扫视")
    add('扫视', '峰值速度最大值', s['peak_max'], '像素/秒', 'saccades.peak_max')
    add('扫视', '路径总长', s['path_px'], '像素', 'saccades.path_px')
    add('扫视', '路径效率', s['efficiency'], '', 'saccades.efficiency', '首尾直线距离除以路径总长，1 为一直走过去')
    add('扫视', '不可观测间隔', summary['gaps']['count'], '段', 'gaps.count', '两个注视之间不算扫视的间隔（太长，或多数采样点没有注视点）')
    add('扫视', '不可观测间隔总时长', summary['gaps']['total_s'], '秒', 'gaps.total_s')
    add('眨眼（疑似）', '次数', b['count'], '次', 'blinks.count')
    add('眨眼（疑似）', '每分钟次数', b['per_minute'], '次/分', 'blinks.per_minute')
    add('眨眼（疑似）', '平均时长', b['mean_ms'], '毫秒', 'blinks.mean_ms')
    add('眨眼（疑似）', '中位时长', b['median_ms'], '毫秒', 'blinks.median_ms')
    add('瞳孔', '平均大小', p['mean_px'], '像素', 'pupil.mean_px', '椭圆长轴')
    add('瞳孔', '中位大小', p['median_px'], '像素', 'pupil.median_px')
    add('瞳孔', '大小标准差', p['std_px'], '像素', 'pupil.std_px')
    for cell, (name, share) in enumerate(zip(GRID, summary['distribution']['grid'])):
        add('九宫格：注视时间占比', name, percent(share), '%', f'distribution.grid.{cell}')
    if objects:
        add('目标兴趣', '检出目标数', objects['objects_seen'], '个', 'objects.objects_seen')
        add('目标兴趣', '被注视过的目标数', objects['objects_looked'], '个', 'objects.objects_looked')
        add('目标兴趣', '落在目标上的注视时间占比', percent(objects['time_share']), '%', 'objects.time_share')
        add('目标兴趣', '有检测结果的时间占有效注视点的比例', percent(objects.get('coverage')), '%', 'objects.coverage', '其余时间不能判断看没看目标')
        for kind, ms in (objects.get('elsewhere') or {}).items():
            if ms: add('目标兴趣', f'没有落到目标上的注视时间：{OBJECT_RESULT_ZH.get(kind, kind)}', ms, '毫秒', f'objects.elsewhere.{kind}')
    add('标定', '方式', c.get('method_zh'), '', 'calibration.method_zh')
    add('标定', '拟合点数', c.get('fit_points'), '个', 'calibration.fit_points')
    add('标定', '拟合点误差中位数', c.get('in_sample'), '像素', 'calibration.in_sample')
    add('标定', '留一交叉验证误差中位数', c.get('cross_validated'), '像素', 'calibration.cross_validated')
    add('标定', '独立检验误差中位数', c.get('held_out'), '像素', 'calibration.held_out', '没有独立检验点时为空')
    for key, value in params.items():
        unit = next((name for ending, name in UNITS.items() if key.endswith(ending)), '')
        add('事件识别参数', PARAM_ZH[key], value, unit, f'params.{key}')
    return rows


def note_rows(name, summary, has_objects):
    """说明: what the file holds and how to read it."""
    q, c, params = summary['quality'], summary['calibration'], summary['params']
    def shown(value): return '—' if value is None else value
    rows = [['录像', name],
            ['任务段（秒）', f'{summary["range_s"][0]} – {summary["range_s"][1]}，从第一个场景帧算起，录像开头是 0'],
            ['任务段时长（秒）', summary['duration_s']],
            ['眼帧数', q['eye_frames']],
            ['标定方式', c.get('method_zh') or ''],
            ['标定拟合点数', shown(c.get('fit_points'))],
            ['标定误差中位数（像素）',
             f'拟合 {shown(c.get("in_sample"))}，留一交叉验证 {shown(c.get("cross_validated"))}，独立检验 {shown(c.get("held_out"))}；只对标定时的距离有效'],
            [],
            ['这份文件是什么', '这次分析的任务段里每一个眼帧的眼动数据（“逐帧数据”）和各项指标（其余各表）。数据大屏和 metrics 文件夹里的 CSV 表是同一批数字；'
                                'CSV 的表头只有英文，这里多了中文名称。'],
            ['范围', '和数据大屏一致，只含任务段。要整段录像的逐帧数据，把任务段的起点设为 0 再重新计算。'],
            ['单位', '位置是像素：注视点在场景画面里，瞳孔在眼相机画面里，原点都在左上角；时长是毫秒，比率是百分数。没有换算成角度或毫米。'],
            ['注视', f'注视点在 {params["radius_px"]:g} 像素内持续至少 {params["min_fixation_ms"]:g} 毫秒算一次注视，'
                     f'中间不到 {params["gap_ms"]:g} 毫秒的中断不打断它。戴着眼镜转头盯着同一个东西也算注视。'],
            ['扫视', f'两个注视之间的那段眼动，时长不超过 {params["saccade_max_ms"]:g} 毫秒，并且至少 {params["saccade_min_valid"]:.0%} 的眼帧有注视点；'
                      '峰值速度只对幅度足够大的扫视给出。'],
            ['不可观测间隔', f'两个注视之间不算扫视的间隔：超过 {params["saccade_max_ms"]:g} 毫秒，或者有注视点的眼帧不到 {params["saccade_min_valid"]:.0%}。'
                               '眨眼、低头、出画时眼睛怎么动的，数据里没有；这些间隔不计入扫视的次数、时长和路径。'],
            ['眨眼', f'按“瞳孔消失 {params["blink_min_ms"]:g}–{params["blink_max_ms"]:g} 毫秒”数出来的疑似事件，没有和眼睑图像核对；'
                     '低头、遮挡也会造成瞳孔短暂消失，眨眼率偏高时对着时间轴核对。'],
            ['注视点状态', '标定范围外（extrapolated）的点是外推，误差比范围内的大，离得越远越不可靠；出画（out_of_scene）的点没有画出来，也不计入。'],
            ['事件', '每个眼帧归入一个事件。没有注视点的帧按它所在的瞳孔丢失段算（blink、loss、no_eyes）；有注视点的帧按扫视、注视的次序算，'
                     '再是瞳孔丢失段、不可观测间隔。编号列给出它属于哪一个，和 gaze_events.csv 的同一列逐行相同。没有归类的帧“事件”为空。'
                     '一个眼帧可以既在注视里又在瞳孔丢失段里（注视中间夹着的一次短眨眼）。']]
    if has_objects:
        rows.append(['目标', f'“目标编号”“目标类别”是注视点所落的检出目标（取离这一帧最近的检测样本，50 毫秒以内）。一段注视算看了某个目标，'
                            f'要有至少 {OBJECT_MIN_SAMPLES} 个采样点、并且过半的采样点落在它的框里；这段时间没有检测样本时不判断。'
                            '检测模型是通用的 YOLO11n（COCO 的 80 类），会漏检和认错，目标一栏当参考，配合目标检测叠加视频核对。'])
    rows += [['用 pandas 读', 'pd.read_excel(path, sheet_name="逐帧数据", skiprows=[0])：第一行是中文名称，第二行是英文名；其余各张数据表也是这样。'],
             [], ['逐帧数据的列', '']]
    rows += [[key, f'{label}：{note}' if note else label] for key, label, note in FRAMES]
    rows += [[], ['取值的含义', '']]
    meanings = dict(STATE_ZH)
    meanings['saccade'] = f'扫视（两个注视之间，{params["saccade_max_ms"]:g} 毫秒以内，且至少 {params["saccade_min_valid"]:.0%} 的眼帧有注视点）'
    meanings['gap'] = f'不可观测间隔（两个注视之间，超过 {params["saccade_max_ms"]:g} 毫秒，或有注视点的眼帧不到 {params["saccade_min_valid"]:.0%}；不算扫视）'
    meanings['few_hits'] = f'落在同一个框里的采样点太少（不到 {OBJECT_MIN_SAMPLES} 个，或不过半）'
    for column, title, values in (('pupil_status', '瞳孔检测状态', PUPIL_STATES), ('model_status', '三维眼模型状态', MODEL_STATES),
                                  ('mapping_status', '注视点状态', MAPPING_STATES), ('event', '事件', EVENTS),
                                  ('object_result', '目标判定（“注视”表）', OBJECT_RESULTS)):
        rows.append([f'取值：{title}', f'“{column}”这一列可以有的取值'])
        rows += [[f'    {value}', meanings.get(value, value)] for value in values]
        if column == 'mapping_status':
            rows.append(['    （其余）', '没有注视点：这里写着瞳孔检测状态的取值，见上面'])
    return rows


def write(path, *, name, summary, fixations, saccades, gaps, stretches, windows, rows, times, scene_of, hits, objects=None):
    """Write the workbook to ``path``. ``rows`` and ``times`` are the samples of the range, ``scene_of`` the
    scene frame shown at each of them, ``hits`` what :func:`eyetrack.metrics.sample_objects` found per
    sample (None without object detection), ``objects`` the tables of ``core`` when objects were detected."""
    labels = sample_labels(rows, times, fixations, saccades, gaps, stretches)
    frames = frame_rows(rows, times, fixations, labels, summary['params']['window_s'], scene_of, hits)
    names = [column[1] for column in FRAMES]
    sheets = [Sheet('说明', [['项目', '内容']], note_rows(name, summary, objects is not None),
                     [max(24, max(width(column[0]) for column in FRAMES)), 110], filt=False),
              Sheet('指标汇总', [SUMMARY[0]], summary_rows(summary, objects), [width(label) for label in SUMMARY[0]])]
    # The frame rows come from one generator, so each sheet takes the next million of them as it is written
    for begin in range(0, len(rows), FRAMES_PER_SHEET):
        sheets.append(Sheet('逐帧数据' if begin == 0 else f'逐帧数据{begin // FRAMES_PER_SHEET + 1}', [names, [column[0] for column in FRAMES]],
                            islice(frames, min(FRAMES_PER_SHEET, len(rows) - begin)), [width(label) for label in names]))
    def table(title, spec, rows_out):
        sheets.append(Sheet(title, list(spec), rows_out, [width(label) for label in spec[0]]))
    table('注视', FIXATIONS, fixation_rows(fixations, saccades))
    table('扫视', SACCADES, saccade_rows(fixations, saccades))
    table('不可观测间隔', GAPS, gap_rows(gaps))
    table('眨眼与丢失', LOSSES, loss_rows(stretches))
    table('时间窗', WINDOWS, window_rows(windows))
    if objects:
        looked, classes, moves = object_rows(objects)
        table('目标兴趣', OBJECTS, looked); table('目标类别', CLASSES, classes); table('目标转移', TRANSITIONS, moves)
    table('阈值灵敏度', SENSITIVITY, [[r['radius_px'], r['min_fixation_ms'], r['fixations'], r['mean_ms']] for r in summary['sensitivity']])
    write_workbook(path, sheets)
    return path
