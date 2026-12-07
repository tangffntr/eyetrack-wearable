import bisect
import csv
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pytest

from eyetrack import apply_calibration,marker,marker_calibration
from eyetrack.apply_calibration import calibration_context
from eyetrack.cli import digest
from eyetrack.marker_calibration import MIN_HOLD_S,PROTOCOL,assign_phases,find_dwells,protocol_timing


def quad_for(centre,side):
    x,y=centre;h=side/2
    return np.array([[x-h,y-h],[x+h,y-h],[x+h,y+h],[x-h,y+h]],np.float32)


def test_marker_raster_decodes_and_centre_is_ink():
    raster,source=marker.marker_raster()
    assert marker.centre_module_is_ink()
    # Two white modules, one black border module, five code modules on each side.
    small=(raster[::60,::60]==0).astype(int)
    assert small.shape==(11,11) and small[:2].sum()==0 and small[2:9,2].sum()==7
    found=marker.detect_marker(raster,marker.make_detector())
    assert found['detected'] and found['center']==pytest.approx([(11*60-1)/2]*2,abs=.01)


def test_marker_is_found_rotated_tilted_and_blurred_with_subpixel_centre():
    detector=marker.make_detector();raster,source=marker.marker_raster(pixels_per_module=40)
    generator=np.random.default_rng(1);errors=[]
    for _ in range(12):
        background=generator.integers(60,200,(540,960,3),dtype=np.uint8)
        centre=(generator.uniform(200,760),generator.uniform(150,390));side=generator.uniform(60,170)
        angle=generator.uniform(0,360);tilt=generator.uniform(0,45)
        half=side/2;corners=np.array([[-half,-half,0],[half,-half,0],[half,half,0],[-half,half,0]])
        rotation,_=cv2.Rodrigues(np.radians(angle)*np.array([0.,0.,1.]));axis,_=cv2.Rodrigues(np.radians(tilt)*np.array([np.cos(.6),np.sin(.6),0.]))
        points=(rotation@axis@corners.T).T+np.array([0,0,900.])
        quad=(points[:,:2]/points[:,2:3]*900+np.asarray(centre)).astype(np.float32)
        image=cv2.GaussianBlur(marker.paste_marker(background,raster,source,quad),(0,0),1.0)
        ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,75])
        found=marker.detect_marker(cv2.imdecode(encoded,1),detector)
        assert found['detected']
        errors.append(np.linalg.norm(np.array(found['center'])-marker.quad_centre(quad)))
    assert max(errors)<1.5


def test_quad_centre_is_the_diagonal_intersection_not_the_mean():
    # A trapezoid: the projected centre of the square is not the mean of its corners.
    corners=[[0,0],[10,0],[12,4],[-2,4]]
    assert marker.quad_centre(corners)==pytest.approx([5,5/3])
    assert np.mean(corners,axis=0)==pytest.approx([5,2])


def test_marker_free_textured_frames_give_no_detection():
    generator=np.random.default_rng(2);detector=marker.make_detector()
    for _ in range(5):
        image=generator.integers(40,220,(540,960,3),dtype=np.uint8)
        cv2.putText(image,'FAN 36H11',[80,300],0,6,(255,255,255),12)
        cv2.rectangle(image,(600,100),(900,450),(230,230,230),-1);cv2.rectangle(image,(650,150),(850,400),(20,20,20),-1)
        assert not marker.detect_marker(image,detector)['detected']


def frame(t,x,y,side=80.,ratio=1.):
    return {'t':t,'time_s':t/1e6,'x':x,'y':y,'side':side,'ratio':ratio}


def test_dwells_need_a_still_marker_and_phases_need_a_real_absence():
    # 30 fps. A dwell only counts once the marker has been still for about 0.3 s.
    times=lambda start,count:[start+k*33333 for k in range(count)]
    hold=lambda start,position,count=46:[frame(t,*position) for t in times(start,count)]
    transit=lambda start,source,target:[frame(t,source[0]+(target[0]-source[0])*k/7.,source[1]+(target[1]-source[1])*k/7.) for k,t in enumerate(times(start,7),1)]
    a=(100,100);b=(280,100);c=(280,240);d=(400,200)
    pairs=sorted(hold(0,a)+transit(1533333,a,b)+hold(1766666,b)+hold(3433333,b,20)
                 # A moment without detections at the same position stays inside the dwell.
                 +transit(4100000,b,c)+hold(4333333,c)
                 # More than a second without the marker starts a new phase.
                 +hold(7900000,d),key=lambda p:p['t'])
    dwells=find_dwells(pairs)
    assert [d['frames'][0]['x'] for d in dwells]==[100,280,280,400]
    # Each dwell starts about 0.3 s after arrival, and ends no later than the first frame of
    # the next move (a slow first step may still count as still).
    holds=((0.,45*33333/1e6),(1766666/1e6,(3433333+19*33333)/1e6),(4333333/1e6,(4333333+45*33333)/1e6),(7.9,(7900000+45*33333)/1e6))
    for d,(first,last) in zip(dwells,holds):
        assert .2<=d['start_s']-first<=.3 and last-.001<=d['end_s']<=last+.04
    runs=assign_phases(dwells,pairs)
    assert len(runs)==2 and [d['phase'] for d in dwells]==[1,1,1,2]
    # Three missing frames inside a dwell neither split it nor start a phase.
    holed=[p for p in pairs if not .9<p['time_s']<1.0]
    assert len(find_dwells(holed))==4 and len(assign_phases(find_dwells(holed),holed))==2
    # Explicit break times override detection: 1.6 s and 4.3 s start phases 2 and 3.
    assign_phases(dwells,pairs,forced_breaks_s=(1.6,4.3))
    assert [d['phase'] for d in dwells]==[1,2,3,3]
    assert find_dwells([frame(t,100+t/2000,100) for t in times(0,90)])==[]   # never still for long
    # A hold of 0.6 s is below the shortest hold the pipeline accepts; 0.9 s is enough.
    assert find_dwells(hold(0,a,18))==[] and len(find_dwells(hold(0,a,27)))==1


def test_protocol_fits_the_time_budget_and_what_the_pipeline_can_use():
    timing=protocol_timing()
    assert timing=={'phase_1_s':14.,'phase_2_s':6.,'card_away_s':1.5,'before_task_s':23.} and timing['before_task_s']<=30
    # Each position is held well longer than the shortest usable hold, each pause without the
    # card is longer than a phase break, and a third of the fitted positions may be lost.
    assert PROTOCOL['hold_s']>=MIN_HOLD_S+.3 and PROTOCOL['card_away_s']>marker_calibration.BREAK_S
    assert PROTOCOL['fit_positions']>=9 and PROTOCOL['validation_positions']>=4


def pupil_at(a,b):
    return np.array([229.+52.*a,97.+20.*b])


def scene_of(pupil,width,height):
    """Pupil pixel to scene pixel. Exactly quadratic, so a correct fit can recover it."""
    a=(pupil[0]-229.)/52.;b=(pupil[1]-97.)/20.
    return (width*(.5-.8*a+.12*b+.06*a*b),height*(.5+.8*b-.1*a+.06*b*b))


IMAGE=(640,360)


def write_marker_recording(root,phases,size=IMAGE,hold_s=PROTOCOL['hold_s'],transit_s=PROTOCOL['move_s'],absent_s=PROTOCOL['card_away_s'],tail_s=0.,latency_s=.2):
    """Indexed MJPEG recording. ``phases`` hold pupil parameters (a, b); the marker visits the
    scene position that the true mapping assigns to each, with a little hand jitter, and the eye
    reaches it ``latency_s`` after the marker has stopped. The scene camera runs at 30 fps and
    the eye camera at the 123 fps of the real one. ``tail_s`` adds a closing task segment
    without the marker, looked at with the eye near centre."""
    width,height=size;scenes=[];eyes=[];generator=np.random.default_rng(3);t=1000;origin=t+33333;task_start=None
    raster,source=marker.marker_raster(pixels_per_module=12)
    background=cv2.GaussianBlur(generator.integers(70,170,(height,width,3),dtype=np.uint8),(0,0),3)
    visits=[(phase+1,np.array(scene_of(pupil_at(a,b),width,height)),pupil_at(a,b)) for phase,positions in enumerate(phases) for a,b in positions]
    for index,(phase,position,pupil) in enumerate(visits):
        if index and visits[index-1][0]!=phase:
            for _ in range(round(absent_s*30)):
                t+=33333;scenes.append((t,None,None))
        for _ in range(round(hold_s*30)):
            t+=33333;scenes.append((t,position+generator.uniform(-2.,2.,2),pupil))
        if index+1<len(visits) and visits[index+1][0]==phase:
            (nx,ny),next_pupil=visits[index+1][1:]
            for k in range(round(transit_s*30)):
                t+=33333
                scenes.append((t,position+((nx,ny)-position)*(k+1)/round(transit_s*30),pupil))
    if tail_s:
        # The card leaves once more before the task, as the instructions say.
        for _ in range(round(absent_s*30)):
            t+=33333;scenes.append((t,None,None))
        for _ in range(round(tail_s*30)):
            t+=33333;scenes.append((t,None,pupil_at(.05,.05)))
            task_start=(t-origin)/1e6 if task_start is None else task_start
    # Eye samples at 123 fps over the same span: the latest position the marker had stopped at
    # ``latency_s`` ago, with noise; a ninth of the rows are dropped.
    times=[s[0] for s in scenes];pupils=[s[2] for s in scenes]
    t=1000
    while t<=scenes[-1][0]:
        seen=pupils[bisect.bisect_right(times,t-latency_s*1e6)-1]
        valid=seen is not None and (t//8128)%9!=0
        eyes.append((t,None,(seen+generator.normal(0,.5,2)).tolist() if valid else None))
        t+=8128
    for name,frames in (('environment',scenes),('eye',eyes)):
        offset=0;rows=[]
        with (root/f'{name}.mjpeg').open('wb') as stream:
            for n,(stamp,position,pupil) in enumerate(frames,1):
                if name=='environment':
                    image=background.copy() if position is None else marker.paste_marker(background,raster,source,quad_for(position,70.))
                else:
                    image=np.full((240,320,3),90,np.uint8)
                    if pupil is not None:cv2.circle(image,tuple(np.round(pupil).astype(int)),22,(20,20,20),-1)
                ok,jpeg=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,85]);assert ok
                stream.write(jpeg.tobytes());rows.append([n,offset,len(jpeg),stamp,-1]);offset+=len(jpeg)
        with (root/f'{name}-frames.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['frame','offset_bytes','size_bytes','host_batch_us','camera_pts_ticks']);writer.writerows(rows)
    fields=['frame','host_batch_us','timestamp_s','status_2d','pupil_x_px','pupil_y_px','ellipse_axis0_px','ellipse_axis1_px','ellipse_angle_deg','error']
    run=root/'eye2d';run.mkdir(exist_ok=True)
    with (run/'samples.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for n,(stamp,_,pupil) in enumerate(eyes,1):
            writer.writerow({'frame':n,'host_batch_us':stamp,'timestamp_s':(stamp-1000)/1e6,'status_2d':'valid' if pupil else 'low_confidence',
                             'pupil_x_px':pupil[0] if pupil else '','pupil_y_px':pupil[1] if pupil else '','ellipse_axis0_px':40.,'ellipse_axis1_px':50.,'ellipse_angle_deg':0.,'error':''})
    (run/'metadata.json').write_text(json.dumps({'video_sha256':digest(root/'eye.mjpeg'),'index_sha256':digest(root/'eye-frames.csv')}))
    return run,task_start


def cli(module,*arguments):
    """Run one of the project's command lines from an unrelated folder, as the README shows it."""
    command=[sys.executable,'-m',module,*map(str,arguments)]
    done=subprocess.run(command,cwd=tempfile.gettempdir(),capture_output=True,text=True,encoding='utf8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf8'})
    assert done.returncode==0,done.stderr[-3000:]
    return done


@pytest.mark.parametrize('tempo',[(1.2,.4,1.5),(1.,.3,1.2)],ids=['as_printed','hurried'])
def test_end_to_end_recovers_the_mapping_from_the_30_second_protocol(tmp_path,tempo):
    # The sequence the card asks for: the centre and eight outer positions are fitted, in the
    # order printed on the card; the four inner ones are only used to check the result. The
    # second tempo is faster than printed everywhere, to show the pipeline still keeps every position.
    # The printed tempo goes through the command line, the hurried one through the functions.
    hold_s,move_s,away_s=tempo
    grid=[(0.,0.)]+[(-.4,-.4),(0.,-.4),(.4,-.4),(.4,0.),(.4,.4),(0.,.4),(-.4,.4),(-.4,0.)]
    inner=[(a,b) for b in (-.2,.2) for a in (-.2,.2)]
    recording=tmp_path/'UVC-dual-test';recording.mkdir()
    eye_run,task_start=write_marker_recording(recording,[grid,inner],hold_s=hold_s,transit_s=move_s,absent_s=away_s,tail_s=2.)
    root=tmp_path
    if tempo==(PROTOCOL['hold_s'],PROTOCOL['move_s'],PROTOCOL['card_away_s']):
        cli('eyetrack.marker_calibration','detect','--recording',recording,'--output',root/'detections')
        cli('eyetrack.marker_calibration','fit','--recording',recording,'--eye-results',eye_run,'--detections',root/'detections','--output',root/'mapped')
        report=json.loads((root/'mapped/report.json').read_text(encoding='utf8'))
    else:
        marker_calibration.detect(root,recording,root/'detections')
        report=marker_calibration.fit(root,recording,eye_run,root/'detections',root/'mapped')
    timing=protocol_timing()
    assert (report['dwells'],report['phases'],report['fit_points'])==(13,2,9)
    assert all(r['usable'] for r in report['dwell_table']) and report['excluded_unstable_fit_dwells']==[]
    # As printed, the whole calibration ends inside the time budget; the task then starts
    # after a pause without the card, so no calibration position leaks into the task segment.
    assert timing['before_task_s']<=30 and report['dwell_table'][-1]['end_s']<task_start-away_s
    if tempo==(PROTOCOL['hold_s'],PROTOCOL['move_s'],PROTOCOL['card_away_s']):assert task_start==pytest.approx(timing['before_task_s'],abs=.02)
    assert report['validation_dwells_far_from_fit_dwells']==4
    # What remains at the four unseen positions is the half-pixel noise added to each pupil sample.
    errors=report['validation_centre_errors_px']
    assert errors['median_px']<2.5 and errors['max_px']<5. and report['in_sample_centre_errors_px']['max_px']<2.5
    fitted=[scene_of(pupil_at(a,b),*IMAGE) for a,b in grid]
    for i,axis in enumerate('xy'):
        assert report['coverage']['scene_extent_fraction'][axis]==pytest.approx([min(p[i] for p in fitted)/IMAGE[i],max(p[i] for p in fitted)/IMAGE[i]],abs=.005)
    assert report['coverage']['scene_hull_area_fraction']>.4
    mapped=list(csv.DictReader((root/'mapped/gaze_samples.csv').open(newline='',encoding='utf8')))
    assert len(mapped)==len(list(csv.DictReader((eye_run/'samples.csv').open(newline=''))))
    cap=cv2.VideoCapture(str(root/'mapped/calibrated_scene_overlay.mp4'));frames=0
    while True:
        ok,image=cap.read()
        if not ok:break
        assert image.shape==(844,1280,3);frames+=1
    cap.release()
    assert frames==json.loads((root/'mapped/overlay_summary.json').read_text())['output_frames']>600
    # The saved mapping is then applied, unchanged, to the task that follows the calibration.
    context=calibration_context(root/'mapped/mapping.json',recording)
    assert context['same_recording_as_calibration'] and context['fit_points']==9
    apply_calibration.run(root,recording,eye_run,root/'mapped/mapping.json',root/'task',start_s=task_start,trail=3,video='task.mp4')
    task=json.loads((root/'task/summary.json').read_text())
    assert task['first_scene_frame']>report['dwell_table'][-1]['end_s']*30 and task['last_scene_frame']==report['scene_frames']
    assert set(task['preview_status_counts'])<={'mapped_in_support','low_confidence'} and task['preview_status_counts']['mapped_in_support']>20


def test_fit_refuses_few_or_moving_dwells(tmp_path):
    recording=tmp_path/'UVC-dual-test';recording.mkdir()
    # Six positions in one phase, each held only 0.5 s: below the shortest hold the pipeline accepts.
    eye_run,_=write_marker_recording(recording,[[(a,b) for b in (-.3,.3) for a in (-.3,0.,.3)]],hold_s=.5)
    marker_calibration.detect(tmp_path,recording,tmp_path/'detections')
    with pytest.raises(ValueError,match='No dwell'):
        marker_calibration.fit(tmp_path,recording,eye_run,tmp_path/'detections',tmp_path/'mapped')
    # Three well-held dwells are still too few to fit anything, but the dwells are written for inspection.
    eye_run,_=write_marker_recording(recording,[[(a,b) for a,b in ((-.3,-.3),(.3,-.3),(0.,.3))]])
    marker_calibration.detect(tmp_path,recording,tmp_path/'detections2')
    with pytest.raises(ValueError,match=r'Only 3 of the 3 dwells are stable'):
        marker_calibration.fit(tmp_path,recording,eye_run,tmp_path/'detections2',tmp_path/'mapped2')
    assert len(json.loads((tmp_path/'mapped2/dwells.json').read_text()))==3 and (tmp_path/'mapped2/dwell_overview.jpg').exists()


def test_fit_falls_back_to_one_phase_when_too_few_dwells_came_before_the_first_break(tmp_path):
    # The nine positions and four inner ones as on the card, but the card was taken away once more, after the
    # third position: three stretches of card presence, too few stable dwells in the first to fit, enough in
    # all. Without stated break times the stretches are not kept as phases: every dwell is fitted and the
    # refitted check stands in for the held-out one.
    grid=[(0.,0.)]+[(-.4,-.4),(0.,-.4),(.4,-.4),(.4,0.),(.4,.4),(0.,.4),(-.4,.4),(-.4,0.)]
    inner=[(a,b) for b in (-.2,.2) for a in (-.2,.2)]
    recording=tmp_path/'UVC-dual-test';recording.mkdir()
    eye_run,_=write_marker_recording(recording,[grid[:3],grid[3:],inner])
    marker_calibration.detect(tmp_path,recording,tmp_path/'detections')
    report=marker_calibration.fit(tmp_path,recording,eye_run,tmp_path/'detections',tmp_path/'one')
    assert report['phases']==1 and report['fit_points']==13 and report['phase_breaks']==marker_calibration.ONE_PHASE
    assert all(r['role']=='fit' for r in report['dwell_table']) and report['validation_dwells_far_from_fit_dwells']==0
    assert report['accuracy']['held_out']['dwells']==0 and report['accuracy']['recommended']['basis']=='cross_validated'
    assert report['accuracy']['phase_note']==marker_calibration.ONE_PHASE
    assert '卡片没有按阶段拿开' in (tmp_path/'one/准确度报告.md').read_text(encoding='utf8')
    # With the phases stated (the third stretch begins at 16.6 s), the same recording keeps them: the inner four are held-out positions.
    stated=marker_calibration.fit(tmp_path,recording,eye_run,tmp_path/'detections',tmp_path/'two',breaks_s=(16.5,))
    assert stated['phases']==2 and stated['fit_points']==9 and stated['validation_dwells_far_from_fit_dwells']==4 and stated['phase_breaks']=='explicit seconds'
    assert 'phase_note' not in stated['accuracy']
    # Stated where the first stretch ends, the first phase has too few: refused, with both counts said.
    with pytest.raises(ValueError,match=r'Only 3 stable fit dwells in the first phase.*13 of the 13 dwells are stable in any phase; breaks forced at 5.8 s'):
        marker_calibration.fit(tmp_path,recording,eye_run,tmp_path/'detections',tmp_path/'early',breaks_s=(5.8,))
    # A card that never leaves the picture is one phase to begin with: every dwell is fitted, nothing was merged.
    eye_run,_=write_marker_recording(recording,[grid,inner],absent_s=0.)
    marker_calibration.detect(tmp_path,recording,tmp_path/'detections4')
    whole=marker_calibration.fit(tmp_path,recording,eye_run,tmp_path/'detections4',tmp_path/'whole')
    assert whole['phases']==1 and whole['fit_points']==13 and whole['phase_breaks']=='marker out of view for at least 1.0s' and 'phase_note' not in whole['accuracy']
    # Too few stable dwells anywhere is still refused, and the message says how many were found at all.
    eye_run,_=write_marker_recording(recording,[[(a,b) for a,b in ((-.3,-.3),(.3,-.3),(-.3,.3),(.3,.3))]],absent_s=0.)
    marker_calibration.detect(tmp_path,recording,tmp_path/'detections3')
    with pytest.raises(ValueError,match=r'Only 4 of the 4 dwells are stable'):
        marker_calibration.fit(tmp_path,recording,eye_run,tmp_path/'detections3',tmp_path/'few')
    with pytest.raises(ValueError,match=r'Only 1 stable fit dwells in the first phase.*4 of the 4 dwells are stable in any phase; breaks forced at 1 s'):
        marker_calibration.fit(tmp_path,recording,eye_run,tmp_path/'detections3',tmp_path/'few-stated',breaks_s=(1.,))


def test_accuracy_report_scores_every_dwell_three_ways(tmp_path):
    # The marker centre is the point the wearer looked at, so each dwell of the calibration is a
    # scored target: fitted positions under the final model, the same positions refitted without
    # each of them, and the four positions never fitted.
    grid=[(0.,0.)]+[(-.4,-.4),(0.,-.4),(.4,-.4),(.4,0.),(.4,.4),(0.,.4),(-.4,.4),(-.4,0.)]
    inner=[(a,b) for b in (-.2,.2) for a in (-.2,.2)]
    recording=tmp_path/'UVC-dual-test';recording.mkdir()
    eye_run,_=write_marker_recording(recording,[grid,inner])
    marker_calibration.detect(tmp_path,recording,tmp_path/'detections')
    scored=marker_calibration.fit(tmp_path,recording,eye_run,tmp_path/'detections',tmp_path/'mapped',card_distance_cm=55)['accuracy']
    for name,count in (('in_sample',9),('cross_validated',9),('held_out',4)):
        assert scored[name]['dwells']==count and scored[name]['center_error_px']['samples']==count
        assert scored[name]['center_error_px']['max_px']<5. and scored[name]['sample_error_px']['samples']>count*20
    # Leaving a position out amplifies the pupil noise, more so at the corners of the grid.
    assert scored['in_sample']['center_error_px']['max_px']<2.5 and scored['cross_validated']['center_error_px']['max_px']<5
    assert scored['held_out']['far_from_fit_dwells']==4 and scored['excluded_fit_dwells']['ids']==[]
    assert scored['recommended']['basis']=='held_out' and scored['recommended']['center_error_px']==scored['held_out']['their_center_error_px']
    assert 0.<scored["precision"]["median_scatter_r90_px"]<25. and scored["precision"]["median_rms_s2s_px"]>0.
    # The printed 72 mm frame seen 70 px wide at 55 cm: a pinhole estimate, about 4.7 px per degree.
    per_deg=scored['angular']['px_per_deg']
    assert per_deg==pytest.approx(70*550/72*np.pi/180,rel=.03)
    assert scored['recommended']['center_error_deg']['median_deg']==pytest.approx(scored['recommended']['center_error_px']['median_px']/per_deg)
    with (tmp_path/'mapped/accuracy_dwells.csv').open(newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
    assert len(rows)==13 and [r['used_for_fit'] for r in rows]==['True']*9+['False']*4
    # Only fitted dwells can be scored by a model that leaves them out.
    assert all(r['loo_center_error_px'] for r in rows[:9]) and all(r['loo_center_error_px']=='' for r in rows[9:])
    for r in rows[:9]:assert float(r['center_error_deg'])==pytest.approx(float(r['center_error_px'])/per_deg)
    report=(tmp_path/'mapped/准确度报告.md').read_text(encoding='utf8')
    assert '推荐口径：独立检验点' in report and 'P1-02' in report and 'P2-04' in report and '--card-distance-cm 55' in report
    assert (tmp_path/'mapped/accuracy_plot.png').exists() and (tmp_path/'mapped/accuracy_summary.json').exists()
    # The same figures from the saved mapping alone, through the command line and at another stated distance.
    cli('eyetrack.marker_calibration','accuracy','--recording',recording,'--eye-results',eye_run,'--detections',tmp_path/'detections',
        '--mapping',tmp_path/'mapped/mapping.json','--output',tmp_path/'scored','--card-distance-cm','50')
    again=json.loads((tmp_path/'scored/accuracy_summary.json').read_text(encoding='utf8'))
    # The same pixels as when the mapping was fitted; only the degrees follow the stated distance.
    for name in ('in_sample','cross_validated','held_out','precision','recommended'):
        assert {k:v for k,v in again[name].items() if not k.endswith('_deg')}=={k:v for k,v in scored[name].items() if not k.endswith('_deg')}
    assert again['angular']['px_per_deg']==pytest.approx(per_deg*50/55) and again['fit_points']==9
    # Without a stated distance there are pixels only, and nothing is invented.
    marker_calibration.accuracy(tmp_path,recording,eye_run,tmp_path/'detections',tmp_path/'mapped/mapping.json',tmp_path/'pixels')
    plain=json.loads((tmp_path/'pixels/accuracy_summary.json').read_text(encoding='utf8'))
    assert plain['angular'] is None and 'center_error_deg' not in plain['in_sample'] and '没有做角度换算' in (tmp_path/'pixels/准确度报告.md').read_text(encoding='utf8')
    # A mapping is scored only against the very files it was fitted from.
    path=tmp_path/'mapped/report.json';recorded=json.loads(path.read_text(encoding='utf8'))
    recorded['sources']={k:'0'*64 if k.endswith('marker_samples.jsonl') else v for k,v in recorded['sources'].items()}
    path.write_text(json.dumps(recorded),encoding='utf8')
    with pytest.raises(ValueError,match='not the file the mapping'):
        marker_calibration.accuracy(tmp_path,recording,eye_run,tmp_path/'detections',tmp_path/'mapped/mapping.json',tmp_path/'refused')


def test_the_marker_records_are_the_same_whatever_number_of_processes_looked(tmp_path):
    recording=tmp_path/'UVC-dual-test';recording.mkdir()
    write_marker_recording(recording,[[(a,b) for a,b in ((-.3,-.3),(.3,-.3),(0.,.3))]])
    marker_calibration.detect(tmp_path,recording,tmp_path/'one',workers=1)
    marker_calibration.detect(tmp_path,recording,tmp_path/'many',workers=3)
    for name in ('marker_samples.jsonl','detection_summary.json','scene_index_audit.json','marker_contact.jpg'):
        assert (tmp_path/'one'/name).read_bytes()==(tmp_path/'many'/name).read_bytes(),name
