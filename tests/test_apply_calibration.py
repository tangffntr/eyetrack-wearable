import json

import numpy as np
import pytest
from eyetrack.cli import digest
from eyetrack.mapping import fit_model
from eyetrack.apply_calibration import (calibration_context,load_eye_samples,map_eye_samples,map_sample,render,support_hull)


def example():
    x=np.array([[0,0],[10,0],[0,10],[10,10]],float)
    model=fit_model(x,x/10,kind='affine',ridge=0)
    model['output_scale']=[1920,1080];model['fit_target_ids']=['C1','C2','C3','C4']
    correspondence=[{'role':'fit','target_id':f'C{i+1}','eye_median':v.tolist()} for i,v in enumerate(x)]
    return model,correspondence


def test_uses_only_actual_used_calibration_points():
    model,rows=example();rows.append({'role':'fit','target_id':'C5','eye_median':[100,100]})
    hull=support_hull(model,rows)
    assert np.max(hull)==10
    _,status,_=map_sample(model,{'status_2d':'valid','pupil_x_px':5,'pupil_y_px':5},hull)
    assert status=='mapped_in_support'


def test_extrapolation_is_distinct_from_valid_and_offscreen():
    model,rows=example();model['output_scale']=[1920,1080]
    # Compress outputs, allowing an out-of-support pupil to remain on screen.
    coef=np.asarray(model['coefficients']);coef[1:]*=.5;coef[0]=[.5,.5];model['coefficients']=coef.tolist()
    hull=support_hull(model,rows)
    point,status,d=map_sample(model,{'status_2d':'valid','pupil_x_px':11,'pupil_y_px':5},hull)
    assert point is not None and status=='extrapolated' and d<0
    assert map_sample(model,{'status_2d':'low_confidence'},hull)==(None,'low_confidence',None)


def test_degenerate_support_fails():
    with pytest.raises(ValueError):support_hull({'fit_target_ids':[]},[])


def write_recording(root,scene_times_us,eye_times_us,size=(64,48),eye_size=(32,24)):
    """Minimal indexed MJPEG recording: uniform JPEGs, one index row per frame."""
    import csv
    import cv2
    from eyetrack.recording import read_index
    for name,times,shape in (('environment',scene_times_us,size),('eye',eye_times_us,eye_size)):
        image=np.full((shape[1],shape[0],3),90,np.uint8);offset=0;rows=[]
        with (root/f'{name}.mjpeg').open('wb') as stream:
            for frame,host in enumerate(times,1):
                ok,jpeg=cv2.imencode('.jpg',image);assert ok
                stream.write(jpeg.tobytes());rows.append([frame,offset,len(jpeg),host,-1]);offset+=len(jpeg)
        with (root/f'{name}-frames.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['frame','offset_bytes','size_bytes','host_batch_us','camera_pts_ticks']);writer.writerows(rows)
    return read_index(root/'eye-frames.csv'),read_index(root/'environment-frames.csv')


def eye_row(frame,host,pupil=(5.,5.)):
    return {'frame':str(frame),'host_batch_us':str(host),'timestamp_s':host/1e6,'status_2d':'valid','pupil_x_px':pupil[0],'pupil_y_px':pupil[1],
            'ellipse_axis0_px':40.,'ellipse_axis1_px':50.,'ellipse_angle_deg':0.}


def test_every_eye_sample_is_mapped_or_statused(tmp_path):
    model,rows=example();hull=support_hull(model,rows)
    eye=[eye_row(1,1000),dict(eye_row(2,2000),status_2d='low_confidence'),eye_row(3,3000)]
    shifted=dict(model,coefficients=[[1.,1.],[0.,0.],[0.,0.]])
    mapped,counts=map_eye_samples(model,hull,eye,tmp_path/'gaze.csv',[shifted])
    assert [m['mapping_status'] for m in mapped]==['mapped_in_support','low_confidence','mapped_in_support']
    assert counts=={'mapped_in_support':2,'low_confidence':1}
    assert float(mapped[0]['x_scene_px'])==pytest.approx(960.) and float(mapped[0]['y_scene_px'])==pytest.approx(540.)
    # Disagreement is reported per sample and left empty where there is no estimate.
    assert float(mapped[0]['model_spread_px'])==pytest.approx(np.hypot(960.,540.)) and mapped[1]['model_spread_px']==''
    assert (tmp_path/'gaze.csv').read_text().count('\n')==4


def test_eye_results_must_belong_to_the_recording(tmp_path):
    eyes,_=write_recording(tmp_path,[1000],[1000,2000])
    run=tmp_path/'run';run.mkdir()
    (run/'samples.csv').write_text('frame,host_batch_us\n1,1000\n2,2000\n')
    (run/'metadata.json').write_text(json.dumps({'video_sha256':'0'*64,'index_sha256':'0'*64}))
    with pytest.raises(ValueError,match='another recording'):
        load_eye_samples(tmp_path,run)
    (run/'samples.csv').write_text('frame,host_batch_us\n1,1000\n7,2000\n')
    (run/'metadata.json').write_text(json.dumps({'video_sha256':digest(tmp_path/'eye.mjpeg'),'index_sha256':digest(tmp_path/'eye-frames.csv')}))
    with pytest.raises(ValueError,match='do not match'):
        load_eye_samples(tmp_path,run)


def test_context_reads_only_the_report_beside_the_mapping(tmp_path):
    run=tmp_path/'run';run.mkdir()
    assert calibration_context(run/'mapping.json',tmp_path/'UVC-dual-1')['same_recording_as_calibration'] is False
    (run/'report.json').write_text(json.dumps({'sources':{'data/UVC-dual-1/eye.mjpeg':'x'},'fit_points':8,
                                               'independent_unseen_target_center_errors':{'samples':4,'median_px':31.,'max_px':57.}}))
    context=calibration_context(run/'mapping.json',tmp_path/'UVC-dual-1')
    assert context['same_recording_as_calibration'] and context['fit_points']==8
    assert context['unseen_target_center_error_px']['median_px']==31.


def test_render_range_keeps_original_samples_and_frame_count(tmp_path):
    import csv
    import cv2
    from collections import Counter
    eyes,scenes=write_recording(tmp_path,[1000,34000,67000,100000,133333],[1000+k*8000 for k in range(17)])
    model,rows=example();model['output_scale']=[64.,48.];model['coefficients']=[[0.,0.],[0.,0.],[0.,0.]]
    hull=support_hull(model,rows)
    eye=[eye_row(r.frame,r.host_batch_us) for r in eyes]
    mapped,_=map_eye_samples(model,hull,eye,tmp_path/'gaze.csv')
    out=tmp_path/'out';out.mkdir()
    summary=render(tmp_path,eye,eyes,scenes,mapped,model,out,video='clip.mp4',title='t',legend='l',footer='f',start_s=.05,trail=3)
    assert (summary['first_scene_frame'],summary['last_scene_frame'],summary['decoded_scene_inputs'])==(3,5,3)
    cap=cv2.VideoCapture(str(out/'clip.mp4'));count=0
    while True:
        ok,image=cap.read()
        if not ok:break
        # Scene on top, caption band below: nothing can cover an estimate.
        assert image.shape==(844,1280,3);count+=1
    cap.release()
    assert count==summary['output_frames']==2
    with (out/'scene_associations.csv').open(newline='') as f:assoc=list(csv.DictReader(f))
    assert Counter(r['status'] for r in assoc)=={'mapped_in_support':2}
    # Output times 0 and 33.3 ms after the range start select scene frames 3 and 4 by nearest time.
    assert [int(r['scene_frame']) for r in assoc]==[3,4]
    assert [float(r['scene_relative_s']) for r in assoc]==pytest.approx([.066,.099])
    with pytest.raises(ValueError,match='fewer than two'):
        render(tmp_path,eye,eyes,scenes,mapped,model,out,video='none.mp4',title='t',legend='l',footer='f',start_s=.2)


def test_the_status_line_in_both_languages():
    from eyetrack.apply_calibration import status_line,status_line_zh
    # the English diagnostic overlays keep their line, the target's role and code included
    assert status_line(30,'extrapolated',190000,'fit','C3')=='fit C3 | t=1.00s | extrapolated | host delta +190.00ms'
    assert status_line(30,'out_of_scene',-13000)=='t=1.00s | out_of_scene | host delta -13.00ms'
    # the console's 标定验证叠加视频 names the segment and the status in Chinese and keeps the code
    assert status_line_zh(30,'mapped_in_support',2650,'validation_repeated_center','V5')=='检验点（重看中心） V5 ｜ t=1.00 秒 ｜ 标定范围内 ｜ 眼帧时间差 +2.65 毫秒'
    assert status_line_zh(0,'extrapolated',0,'fit','C1')=='拟合点 C1 ｜ t=0.00 秒 ｜ 外推 ｜ 眼帧时间差 +0.00 毫秒'
    assert status_line_zh(0,'time_uncertain',30000,'something_new','X9')=='something_new X9 ｜ t=0.00 秒 ｜ 眼帧与场景帧时间差过大 ｜ 眼帧时间差 +30.00 毫秒'
    assert status_line_zh(0,'low_confidence',0).startswith('t=0.00 秒 ｜ 置信度低（low_confidence）')


def test_the_chinese_captions_sit_in_the_band_under_the_picture(tmp_path):
    import cv2
    from eyetrack.apply_calibration import INSET,SCENE_HEIGHT
    eyes,scenes=write_recording(tmp_path,[1000,34000,67000],[1000+k*8000 for k in range(17)])
    model,rows=example();model['output_scale']=[64.,48.];model['coefficients']=[[0.,0.],[0.,0.],[0.,0.]]
    hull=support_hull(model,rows)
    eye=[eye_row(r.frame,r.host_batch_us) for r in eyes]
    out=tmp_path/'out';out.mkdir()
    mapped,_=map_eye_samples(model,hull,eye,out/'gaze.csv')
    segments=[{'start_host_us':scenes[0].host_batch_us,'end_host_us':scenes[-1].host_batch_us,'role':'validation_unseen','target_id':'V2'}]
    render(tmp_path,eye,eyes,scenes,mapped,model,out,video='zh.mp4',title='标定验证',legend='橙色虚线圈',footer='4 点仿射拟合。',segments=segments,chinese=True)
    cap=cv2.VideoCapture(str(out/'zh.mp4'));ok,image=cap.read();cap.release()
    assert ok and image.shape==(844,1280,3)
    band=image[SCENE_HEIGHT:]
    # four lines, one under the other, to the right of the eye inset; nothing below the last one
    # (the dark background of the band comes back from the video as values near 18, not as zero)
    for top,bottom in ((8,30),(34,56),(60,82),(88,108)):assert band[top:bottom,INSET[0]:].max()>200
    assert band[112:,INSET[0]:].max()<60
