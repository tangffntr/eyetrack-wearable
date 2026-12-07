import csv
import json
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pytest

from eyetrack import presentation as p
from eyetrack.apply_calibration import load_eye_samples, map_eye_samples, support_hull
from eyetrack.cli import digest
from eyetrack.zh import Captions
from test_apply_calibration import example, eye_row, write_recording

FIELDS=['frame','host_batch_us','timestamp_s','status_2d','pupil_x_px','pupil_y_px','ellipse_axis0_px','ellipse_axis1_px','ellipse_angle_deg','confidence_2d',
        'status_3d','confidence_3d','model_confidence','sphere_x','sphere_y','sphere_z','sphere_radius','circle_center_x','circle_center_y','circle_center_z',
        'normal_x','normal_y','normal_z','pupil_radius_model']


def model_row(**overrides):
    """A row that passes the model gate: a 12-unit sphere with the pupil facing the eye camera."""
    row=dict(eye_row(1,1000,(16.,12.)),status_3d='model_estimate',confidence_3d=.9,model_confidence=1.,sphere_x=0.,sphere_y=1.,sphere_z=30.,sphere_radius=12.,
             circle_center_x=1.,circle_center_y=2.,circle_center_z=18.5,normal_x=-.08,normal_y=-.16,normal_z=-.98,pupil_radius_model=2.)
    row.update(overrides)
    return row


def write_run(recording,rows):
    """A results folder for ``rows`` that passes the recording check."""
    run=recording.parent/'run';run.mkdir()
    with (run/'samples.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader()
        for row in rows:writer.writerow({k:row.get(k,'') for k in FIELDS})
    (run/'metadata.json').write_text(json.dumps({'video_sha256':digest(recording/'eye.mjpeg'),'index_sha256':digest(recording/'eye-frames.csv')}))
    return load_eye_samples(recording,run)


def read_video(path):
    cap=cv2.VideoCapture(str(path));frames=[]
    while True:
        ok,image=cap.read()
        if not ok:break
        frames.append(image)
    cap.release()
    return frames


def green_pixels(image):
    """Pixels that are clearly green whatever the lossy encoder did to them."""
    data=image.astype(int)
    return int(((data[...,1]>data[...,0]+40)&(data[...,1]>data[...,2]+40)&(data[...,1]>110)).sum())


def near_grey(pixel):
    return all(abs(int(v)-90)<=6 for v in pixel)


def test_captions_draw_chinese_text_and_leave_the_rest_of_the_frame():
    image=np.zeros((120,400,3),np.uint8);c=Captions(image)
    c.text('二维瞳孔检测',(10,10),24,(0,255,0));c.text('右对齐',(390,10),24,(0,0,255),anchor='rt')
    assert image.max()==0          # nothing is written before close
    cv2.circle(image,(200,90),20,(255,255,0),-1)      # drawn between two captions
    c.text('左下',(10,70),24,(255,255,255),anchor='ls')
    c.close()
    assert image[:45,:200].any() and image[50:,260:].max()==0 and image[:45,200:260].max()==0
    # The second caption is red and ends at the right edge; nothing red sits left of it.
    assert image[:45,300:,2].max()>200 and image[:45,300:,1].max()<60 and image[:45,:300,2].max()==0 and image[:45,385:,2].max()>0
    # A shape drawn on the frame while captions are open survives.
    assert image[75,200].tolist()==[255,255,0] and image[85,215].tolist()==[255,255,0]
    blank=np.zeros((8,8,3),np.uint8);Captions(blank).close();assert blank.max()==0


def test_cfr_rows_fill_no_gaps():
    # One frame per 1/30 s slot that has one: nothing between 0.07 and 0.5 s, so that gap stays empty.
    times=[0.,.01,.02,.03,.05,.06,.07,.5,.51]
    assert p.cfr_rows([{'timestamp_s':t} for t in times])==[0,4,6,7]
    assert p.cfr_rows([{'timestamp_s':''},{'timestamp_s':None}])==[]


def test_pupil_video_draws_the_ellipse_only_where_the_detection_passed(tmp_path):
    recording=tmp_path/'UVC-dual-test';recording.mkdir()
    times=[1000+k*33333 for k in range(31)]
    eyes,_=write_recording(recording,[1000],times,eye_size=(320,240))
    rows=[eye_row(n,t,(160.,120.)) for n,t in enumerate(times,1)]
    for row in rows[10:20]:row.update(status_2d='low_confidence',pupil_x_px='',pupil_y_px='')
    eye,_=write_run(recording,rows)
    # Frames spaced 33333 us drift against the 30 fps grid: the second one shares the first slot,
    # so 31 frames give 30; every tenth row between 10 and 19 is among them.
    summary=p.pupil_video(recording,eye,eyes,tmp_path,video='pupil.mp4',scale=1)
    assert (summary['output_frames'],summary['frames_with_ellipse'],summary['size_px'])==(30,20,[320,240])
    frames=read_video(tmp_path/'pupil.mp4')
    assert len(frames)==30
    # The ellipse passes through (180,120): green on valid frames, untouched grey on rejected ones.
    # With row 1 skipped, video frame k shows row k+1, so frames 9 to 18 are the rejected rows.
    assert all(green_pixels(frames[i][119:122,178:183])>6 for i in (0,8,19,29))
    assert all(near_grey(frames[i][120,180]) for i in range(9,19))
    assert green_pixels(frames[0])>green_pixels(frames[9])+20


def test_model_frame_draws_the_sphere_only_for_a_model_estimate():
    eye=np.full((240,320),90,np.uint8)
    frame,drawn=p.model_frame(eye,model_row(),width=480)
    assert drawn and frame.shape==(270,480,3) and green_pixels(frame[:,240:])>100
    for status in ('warmup_estimate','post_gap_estimate','model_out_of_range','invalid_2d'):
        frame,drawn=p.model_frame(eye,model_row(status_3d=status),width=480)
        assert not drawn and green_pixels(frame)==0 and frame[60:200,20:220].min()==90     # eye crop still shown
    frame,drawn=p.model_frame(eye,eye_row(1,1000),width=480)
    assert not drawn and green_pixels(frame)==0


def test_bubble_follows_smoothly_and_trails_only_while_moving():
    bubble=p.GazeBubble(p.BUBBLE);bubble.start((0.,0.));bubble.chase((300.,0.))
    xs=[]
    for _ in range(60):
        bubble.advance(1/30);xs.append(float(bubble.xy[0]))
    # A damped spring: the first frame covers a small part of the way, no overshoot, then it settles.
    assert 0<xs[0]<60 and all(b>=a for a,b in zip(xs,xs[1:])) and xs[-1]==pytest.approx(300,abs=1.)
    fast=p.GazeBubble(p.BUBBLE);fast.start((0.,0.));fast.chase((300.,0.))
    for _ in range(5):fast.advance(1/30)
    assert fast.motion>.5 and any(w>0 for _,w in fast.trail()[1:])     # a trail while it moves
    for _ in range(120):bubble.advance(1/30)
    assert all(w<1e-3 for _,w in bubble.trail()[1:]) and np.linalg.norm(bubble.v)<1.
    # Opacity after a lost sample: full while fresh, dim through a blink, then gone.
    assert p.bubble_opacity(0.)==1. and p.bubble_opacity(.1)==p.HOLD_OPACITY and p.bubble_opacity(.25)==pytest.approx(p.HOLD_OPACITY*.5) and p.bubble_opacity(.5)==0.


def test_bubble_changes_only_its_own_pixels_and_is_amber():
    frame=np.full((720,1280,3),(70,110,140),np.uint8);before=frame.copy()
    bubble=p.GazeBubble(p.BUBBLE);bubble.start((640.,360.));bubble.advance(1/30)
    p.draw_bubble(frame,bubble,0.);assert np.array_equal(frame,before)
    p.draw_bubble(frame,bubble,1.)
    changed=(frame!=before).any(axis=2);ys,xs=np.nonzero(changed)
    assert len(ys)>1000 and np.hypot(xs-640,ys-360).max()<200 and not changed[360,500] and not changed[150,640]
    assert frame[360,640].mean()<60                       # dark inside
    rim=frame[288:302,640].astype(int)                    # bright amber rim above the centre
    assert rim.max()>200 and rim[:,2].max()>rim[:,0].max()+20


def test_gaze_video_shows_holds_and_hides_the_bubble(tmp_path):
    recording=tmp_path/'UVC-dual-test';recording.mkdir()
    scene_times=[1000+k*33333 for k in range(91)];eye_times=[1000+k*8130 for k in range(369)]
    eyes,scenes=write_recording(recording,scene_times,eye_times)
    rows=[eye_row(n,t) for n,t in enumerate(eye_times,1)]
    for row in rows:
        if 1.02<=row['timestamp_s']<1.6:row['status_2d']='low_confidence'
    eye,eyes=write_run(recording,rows);run=recording.parent/'run'
    model,calibration=example();model['output_scale']=[64,48];hull=support_hull(model,calibration)   # the scene of this recording
    mapped,counts=map_eye_samples(model,hull,eye,tmp_path/'gaze.csv')
    assert counts['mapped_in_support']>250 and counts['low_confidence']>60
    summary=p.gaze_video(recording,eye,eyes,scenes,mapped,model,tmp_path,video='gaze.mp4',context={'fit_points':4})
    states=summary['bubble_frames']
    assert summary['output_frames']==90 and summary['size_px']==[1280,844] and sum(states.values())==90
    # Visible while samples are valid and for a short hold, then gone until samples return.
    assert states['mapped_in_support']>60 and states['holding']>0 and states['hidden']>5
    frames=[image[:720] for image in read_video(tmp_path/'gaze.mp4')]
    assert len(frames)==90
    # The estimate sits at the scene centre (640,360): dark inside, bright rim 70 px to the right.
    assert frames[20][360,640].mean()<60 and frames[20][360,710].max()>200 and frames[80][360,640].mean()<60
    hidden=frames[44].astype(int)
    assert hidden.max()-hidden.min()<=4 and abs(hidden.mean()-90)<=6     # hidden: the scene is the untouched video
    # The same through the command line, run from an unrelated folder as the README shows it.
    folder=tmp_path/'mapping';folder.mkdir();mapping=folder/'mapping.json'
    mapping.write_text(json.dumps(model));(folder/'correspondences.json').write_text(json.dumps(calibration))
    done=subprocess.run([sys.executable,'-m','eyetrack.presentation','--recording',str(recording),'--eye-results',str(run),
                         '--mapping',str(mapping),'--output',str(tmp_path/'cli'),'--gaze-start','1.0','--gaze-end','2.0','--only','gaze'],
                        cwd=tempfile.gettempdir(),capture_output=True,text=True,encoding='utf8',errors='replace')
    assert done.returncode==0,done.stderr[-2000:]
    written=json.loads((tmp_path/'cli/presentation_summary.json').read_text(encoding='utf8'))
    inside=[s for s in scenes if 1001_000<=s.host_batch_us<=2001_000]          # one second of scene frames
    assert written['videos']==['gaze'] and written['gaze']['output_frames']==int((inside[-1].host_batch_us-inside[0].host_batch_us)/1e6*30)+1
    assert (tmp_path/'cli'/p.GAZE_VIDEO).exists() and (tmp_path/'cli/gaze_samples.csv').exists()
    # Rendering a subset into the same folder keeps the other video and its summary entry.
    done=subprocess.run([sys.executable,'-m','eyetrack.presentation','--recording',str(recording),'--eye-results',str(run),
                         '--mapping',str(mapping),'--output',str(tmp_path/'cli'),'--only','pupil'],
                        cwd=tempfile.gettempdir(),capture_output=True,text=True,encoding='utf8',errors='replace')
    assert done.returncode==0,done.stderr[-2000:]
    merged=json.loads((tmp_path/'cli/presentation_summary.json').read_text(encoding='utf8'))
    assert merged['videos']==['pupil','gaze'] and merged['gaze']['output_frames']==written['gaze']['output_frames'] and (tmp_path/'cli'/p.GAZE_VIDEO).exists()


def captions_on_the_whole_frame(image,texts):
    """Captions composited the way every frame went through Pillow at first: the whole frame at once."""
    from PIL import Image,ImageDraw
    from eyetrack import zh
    layer=Image.new('RGBA',(image.shape[1],image.shape[0]),(0,0,0,0))
    for text,xy,size,color,bold,anchor in texts:
        ImageDraw.Draw(layer).text((float(xy[0]),float(xy[1])),text,font=zh.font(size,bold),fill=tuple(int(c) for c in color[::-1])+(255,),anchor=anchor)
    base=Image.fromarray(cv2.cvtColor(np.ascontiguousarray(image),cv2.COLOR_BGR2RGB)).convert('RGBA')
    image[:]=cv2.cvtColor(np.asarray(Image.alpha_composite(base,layer).convert('RGB')),cv2.COLOR_RGB2BGR)


CAPTIONS=[[('二维瞳孔检测（2D）',(24,14),30,(235,235,235),True,'lt'),('状态：有效 ｜ 置信度 0.99 ｜ 瞳孔中心 (243, 101) px',(24,58),22,(60,230,80),False,'lt'),
           ('帧 1234 ｜ t=10.15 s',(24,680),20,(235,235,235),False,'lt')],
          # The model view: lines in the corners and along the bottom, two that overlap, one empty, one off the frame.
          [('三维眼模型预览',(18,28),16.5,(235,235,235),False,'ls'),('三维状态：有效',(18,504),11.5,(75,230,90),False,'ls'),('帧 12 ｜ t=0.10 s',(1262,504),11.5,(205,205,205),False,'rs'),
           ('XY 视图：+X 向右，+Y 向下',(482,78),10.5,(220,220,220),False,'ls'),('重叠',(300,20),30,(0,0,255),False,'lt'),('叠重',(330,24),30,(0,255,0),False,'lt'),
           ('',(5,5),12,(255,255,255),False,'lt'),('出画面',(-30,-12),24,(255,255,0),False,'lt')]]


@pytest.mark.parametrize('texts',CAPTIONS,ids=['pupil frame','model frame'])
def test_captions_leave_the_same_pixels_composited_box_by_box_or_all_at_once(texts):
    generator=np.random.default_rng(11)
    for shape in ((720,960,3),(270,480,3)):
        for _ in range(3):
            frame=generator.integers(0,256,shape,dtype=np.uint8);before=frame.copy();whole=frame.copy();boxed=frame.copy()
            captions_on_the_whole_frame(whole,texts)
            captions=Captions(boxed)
            for text,xy,size,color,bold,anchor in texts:captions.text(text,xy,size,color,bold,anchor)
            captions.close()
            assert np.array_equal(boxed,whole) and (whole!=before).any() and not captions._boxes and captions._layer is None


def bubble_on_the_whole_region(image,bubble,opacity):
    """draw_bubble's arithmetic as it was written first, composited over the whole region in RGB at once."""
    settings=p.BUBBLE;points=bubble.trail();cool,mist=p.AMBER
    xs=[q[0] for q,weight in points if weight>1e-3];ys=[q[1] for q,weight in points if weight>1e-3]
    if not xs:return
    pad=settings['radius']*2.4+settings['glow']*1.8;height,width=image.shape[:2]
    x0=max(0,int(min(xs)-pad));x1=min(width,int(max(xs)+pad)+1);y0=max(0,int(min(ys)-pad));y1=min(height,int(max(ys)+pad)+1)
    if x1<=x0 or y1<=y0:return
    glow=settings['glow']/28;t=bubble.clock
    columns=np.arange(x0,x1,dtype=np.float32)+.5;rows=np.arange(y0,y1,dtype=np.float32)+.5
    field=np.zeros((len(rows),len(columns)),np.float32)
    for n,(point,weight) in enumerate(points):
        if weight<=1e-3:continue
        radius=settings['radius']*.96*(1-.44*n/(p.MAX_POINTS-1))
        field+=weight*np.exp(-(rows-point[1])**2/(2*radius*radius))[:,None]*np.exp(-(columns-point[0])**2/(2*radius*radius))[None,:]
    theta=np.arctan2(rows[:,None]-points[0][0][1],columns[None,:]-points[0][0][0])
    organic=np.sin(3*theta+.72*t)*.55+np.sin(5*theta-.43*t)*.3+np.sin((columns[None,:]+rows[:,None])*.012+.31*t)*.15
    threshold=.6+organic*(settings['wobble']/100)*bubble.motion
    distance=np.abs(field-threshold)
    edge=np.exp(-(distance/.036)**2);near=np.exp(-distance/max(.055,glow*.012));far=np.exp(-distance/max(.1,glow*.026))
    inside=np.clip((field-(threshold-.2))/.22,0,1);inside=inside*inside*(3-2*inside)
    alpha=np.clip(edge*.96+near*.34+far*.09+inside*.48,0,.96)*opacity
    blend=np.clip(edge+near*.65,0,1)[...,None]
    colour=cool*(edge*1.25+near*.34)[...,None]+mist*(far*.1)[...,None]
    colour=p.INK*(1-blend)+colour*blend
    region=image[y0:y1,x0:x1].astype(np.float32)[...,::-1]/255
    image[y0:y1,x0:x1]=np.rint(np.clip((colour*alpha[...,None]+region*(1-alpha[...,None]))*255,0,255)).astype(np.uint8)[...,::-1]


def test_the_bubble_paints_the_same_pixels_as_when_the_whole_region_was_composited_at_once():
    # Bubbles at rest and in flight, with trails of every length, near and off the edges of the frame, with
    # other bubble settings than the usual ones.
    generator=np.random.default_rng(7);changed=0
    for n in range(40):
        frame=generator.integers(0,256,(844,1280,3),dtype=np.uint8)
        settings=dict(p.BUBBLE,radius=float(generator.uniform(40,110)),glow=float(generator.uniform(4,60)),wobble=float(generator.uniform(0,12)),trail_ms=float(generator.uniform(50,300)))
        bubble=p.GazeBubble(settings);bubble.start(generator.uniform(-100,1380,2));bubble.chase(generator.uniform(-100,1380,2))
        for _ in range(int(generator.integers(0,40))):bubble.advance(1/30)
        opacity=float(generator.uniform(.01,1));whole=frame.copy();channel=frame.copy()
        bubble_on_the_whole_region(whole,bubble,opacity);p.draw_bubble(channel,bubble,opacity)
        assert np.array_equal(channel,whole)
        changed+=int((whole!=frame).any())
    assert changed>25
    # A bubble that was copied keeps drawing the same while the original moves on.
    bubble=p.GazeBubble(p.BUBBLE);bubble.start((300.,200.));bubble.chase((900.,600.))
    for _ in range(12):bubble.advance(1/30)
    still=bubble.copy();first=np.full((844,1280,3),90,np.uint8);p.draw_bubble(first,bubble,1.)
    for _ in range(20):bubble.advance(1/30)
    second=np.full((844,1280,3),90,np.uint8);p.draw_bubble(second,still,1.)
    assert np.array_equal(first,second) and still.clock<bubble.clock


def recorded_gaze(tmp_path):
    """A small recording with a mapping and eye rows, as the gaze video test above needs them."""
    recording=tmp_path/'UVC-dual-test';recording.mkdir()
    scene_times=[1000+k*33333 for k in range(91)];eye_times=[1000+k*8130 for k in range(369)]
    eyes,scenes=write_recording(recording,scene_times,eye_times)
    rows=[eye_row(n,t) for n,t in enumerate(eye_times,1)]
    for row in rows:
        if 1.02<=row['timestamp_s']<1.6:row['status_2d']='low_confidence'
    eye,eyes=write_run(recording,rows)
    model,calibration=example();model['output_scale']=[64,48]
    return recording,eye,eyes,scenes,model,calibration


def test_gaze_video_is_the_same_whatever_how_many_processes_draw_the_frames(tmp_path):
    recording,eye,eyes,scenes,model,calibration=recorded_gaze(tmp_path)
    hull=support_hull(model,calibration);mapped,counts=map_eye_samples(model,hull,eye,tmp_path/'gaze.csv')
    made=[]
    for workers in (1,3):
        folder=tmp_path/f'g{workers}';folder.mkdir()
        made.append(p.gaze_video(recording,eye,eyes,scenes,mapped,model,folder,video='gaze.mp4',context={'fit_points':4},workers=workers))
        assert made[-1]['output_frames']==90
    assert made[0]==made[1] and made[0]['bubble_frames']['mapped_in_support']>60
    for name in ('gaze.mp4','preview_gaze_00s.jpg','preview_gaze_01s.jpg','preview_gaze_02s.jpg'):
        assert (tmp_path/'g1'/name).read_bytes()==(tmp_path/'g3'/name).read_bytes(),name


def test_the_three_videos_are_the_same_made_at_once_or_one_after_the_other(tmp_path,monkeypatch):
    recording,eye,eyes,scenes,model,calibration=recorded_gaze(tmp_path)
    folder=tmp_path/'mapping';folder.mkdir();mapping=folder/'mapping.json'
    mapping.write_text(json.dumps(model));(folder/'correspondences.json').write_text(json.dumps(calibration))
    lines=[]
    monkeypatch.setenv('EYETRACK_WORKERS','1')
    one=p.run(recording,tmp_path/'run',mapping,tmp_path/'one',progress=lambda video,done,total:lines.append(('one',video,done)))
    monkeypatch.setenv('EYETRACK_WORKERS','5')
    many=p.run(recording,tmp_path/'run',mapping,tmp_path/'many',progress=lambda video,done,total:lines.append(('many',video,done)))
    for name in (p.PUPIL_VIDEO,p.MODEL_VIDEO,p.GAZE_VIDEO,'gaze_samples.csv','presentation_summary.json'):
        assert (tmp_path/'one'/name).read_bytes()==(tmp_path/'many'/name).read_bytes(),name
    assert many==one and one['videos']==['pupil','model','gaze']
    together=[video for where,video,done in lines if where=='many'];apart=[video for where,video,done in lines if where=='one']
    assert set(together[:9])=={'pupil','model','gaze'} and len(together)==len(apart)==9
    # One after the other, every video reports all its lines before the next one starts.
    assert apart==sorted(apart,key=['pupil','model','gaze'].index)
    stills=sorted(path.name for path in (tmp_path/'one').glob('preview_*.jpg'))
    assert len(stills)==9
    for name in stills:assert (tmp_path/'one'/name).read_bytes()==(tmp_path/'many'/name).read_bytes(),name
