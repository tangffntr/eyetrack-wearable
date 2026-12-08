"""Eye-to-scene calibration from one moving ArUco marker; no screen or fixed target is needed.

``detect`` finds the marker in every scene frame. ``fit`` splits the recording into dwells
(periods where the marker is still and the wearer holds fixation), pairs each dwell with the
pupil positions seen by the eye camera, and fits the same kind of 2D mapping as the slide
calibration. The first phase of dwells is used for fitting, the second for validation, and
later phases are only re-checked. Phases are separated by removing the marker from view; when
that leaves too few dwells to fit, the card was evidently not taken away between phases and
every dwell is fitted.
``accuracy`` scores every dwell under a saved mapping: at the fitted positions, at positions
never fitted, and by refitting without each position in turn; the marker centre is taken as the
point the wearer looked at, so these are the accuracy figures of the calibration recording.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from .apply_calibration import load_eye_samples,map_eye_samples,render,support_hull
from .calibration import plot_evaluation,robust_keep,source_label,summarize_errors,with_output_frame
from .cli import digest,dump_json
from .mapping import RIDGE_CANDIDATES,fit_model,predict,select_model
from .marker import DEFAULT_MARKER_ID,DICTIONARY_NAME,detect_marker,make_detector
from .parallel import frames,pipelined,worker_count
from .recording import read_index,read_jpeg,audit_index,write_image
from .scene_demo import nearest_index

SETTLE_S=.3      # the marker must have been still this long before its frames count as a dwell
REFERENCE_WIDTH=1920.
# Pixel thresholds below are for a 1920-px-wide scene and scale with the image width.
STILL_PX=20.     # movement tolerated inside the settling window
MAX_MARKER_SPREAD_PX=60.   # more movement than this inside a dwell means it was not a hold
MIN_SIDE_PX=45.  # smaller markers make an imprecise fixation target
NEAR_FIT_PX=80.  # a validation dwell closer than this to a fitted one is a repeat, not unseen
DWELL_GAP_S=.2   # a longer hole in the detections ends a dwell
MIN_DWELL_S=.4   # dwells shorter than this are ignored
LEAD_S=.2        # analysis window starts this long after the dwell begins
TAIL_S=.1        # analysis window ends this long before the dwell ends
BREAK_S=1.       # marker out of view at least this long separates two phases
ONE_PHASE='one phase: too few stable dwells in the first stretch of card presence, so every dwell was fitted'
MAX_PAIR_US=20000
MIN_PAIRED=20    # pupil samples needed in a dwell window
MIN_SIDE_RATIO=.5
PHASE_ROLES=('fit','validation_unseen','recheck_not_fit')
THUMBNAIL=(480,270)
MIN_HOLD_S=.8*SETTLE_S+MIN_DWELL_S   # a position held shorter than this never becomes a dwell
MARKER_FRAME_MM=72.  # black frame of the printed code; same value as build_marker_card.py and the card manifest
MIN_FIT=6            # dwells a mapping needs at the least
ROLE_ZH={'fit':'拟合','validation_unseen':'独立检验','recheck_not_fit':'复测'}
ROLE_EN={'fit':'fitted','validation_unseen':'held-out','recheck_not_fit':'recheck'}   # plots use English: the default font has no CJK glyphs
ACCURACY_FILES={'table':'accuracy_dwells.csv','summary':'accuracy_summary.json','plot':'accuracy_plot.png','report':'准确度报告.md'}
# The sequence the printed instructions ask for; the whole calibration is to stay inside 30 s.
# The pipeline accepts any dwells that pass the thresholds above, these are what the card says to do.
PROTOCOL={'fit_positions':9,'validation_positions':4,'hold_s':1.2,'move_s':.4,'card_away_s':1.5,'distance_cm':(50,60)}


def protocol_timing(protocol=PROTOCOL):
    """Seconds the instructed sequence takes, from the first position to the start of the task."""
    phase_1=protocol['fit_positions']*protocol['hold_s']+(protocol['fit_positions']-1)*protocol['move_s']
    phase_2=protocol['validation_positions']*protocol['hold_s']+(protocol['validation_positions']-1)*protocol['move_s']
    return {'phase_1_s':phase_1,'phase_2_s':phase_2,'card_away_s':protocol['card_away_s'],'before_task_s':phase_1+phase_2+2*protocol['card_away_s']}


def thumbnail(image,text,color=(0,255,255)):
    thumb=cv2.resize(image,THUMBNAIL)
    cv2.rectangle(thumb,(0,0),(THUMBNAIL[0],24),(0,0,0),-1)
    cv2.putText(thumb,text,(6,17),0,.5,color,1)
    return thumb


def sheet(panels):
    while len(panels)%4:panels.append(np.zeros((*THUMBNAIL[::-1],3),np.uint8))
    return np.vstack([np.hstack(panels[i:i+4]) for i in range(0,len(panels),4)])


_MARKER=None


def marker_look(dictionary_name,marker_id,frame):
    """One scene frame, as its JPEG bytes, on one process of the pool: its marker record and the image size.
    Written to be a module-level function so that it can be sent to the pool."""
    global _MARKER
    if _MARKER is None:_MARKER=make_detector(dictionary_name)
    rec,data=frame
    image=cv2.imdecode(np.frombuffer(data,np.uint8),1)
    if image is None:raise ValueError(f'Cannot decode scene {rec.frame}')
    return detect_marker(image,_MARKER,marker_id),[image.shape[1],image.shape[0]]


def detect(root,recording,output,dictionary_name=DICTIONARY_NAME,marker_id=DEFAULT_MARKER_ID,workers=None):
    """Write one marker record per scene frame and a contact sheet of detected markers.

    Every scene frame is looked at on its own, so the frames are shared out among ``workers``
    processes (:func:`eyetrack.parallel.worker_count` by default); the records come out in frame order."""
    output.mkdir(parents=True,exist_ok=False)
    scenes=read_index(recording/'environment-frames.csv');video=recording/'environment.mjpeg';origin=scenes[0].host_batch_us
    size=None;stretches=[];panels=[];detected=0
    look=partial(marker_look,dictionary_name,marker_id)
    with video.open('rb') as stream,(output/'marker_samples.jsonl').open('w',encoding='utf8') as f:
        for n,(rec,(result,shape)) in enumerate(zip(scenes,pipelined(frames(video,scenes),look,workers or worker_count())),1):
            if n%100==1:print(f'Processed {n}/{len(scenes)} frames',flush=True)
            if size is None:size=shape
            elif shape!=size:raise ValueError('Scene resolution changes within the recording')
            result.update(frame=rec.frame,host_batch_us=rec.host_batch_us,time_s=(rec.host_batch_us-origin)/1e6)
            f.write(json.dumps(result)+'\n')
            if result['detected']:
                detected+=1
                if not stretches or result['time_s']-stretches[-1]['end_s']>BREAK_S:stretches.append({'start_s':result['time_s'],'end_s':result['time_s'],'frames':0})
                stretches[-1]['end_s']=result['time_s'];stretches[-1]['frames']+=1
                # First frame of every stretch, then every fifth second of detections.
                if stretches[-1]['frames']==1 or detected%150==0:
                    if len(panels)<48:
                        image=cv2.imdecode(np.frombuffer(read_jpeg(stream,rec),np.uint8),1)
                        thumb=thumbnail(image,f"t={result['time_s']:.2f}s side={result['side_px']:.0f}px ratio={result['side_ratio']:.2f}")
                        k=THUMBNAIL[0]/size[0]
                        cv2.polylines(thumb,[np.round(np.array(result['corners'])*k).astype(np.int32)],True,(0,255,0),2)
                        cv2.circle(thumb,tuple(np.round(np.array(result['center'])*k).astype(int)),4,(0,230,255),-1)
                        panels.append(thumb)
    if panels:write_image(output/'marker_contact.jpg',sheet(panels))
    summary={'scene_frames':len(scenes),'detected_frames':detected,'image_size_px':size,'dictionary':dictionary_name,'marker_id':marker_id,
             'presence_stretches':stretches,'timing':'host reception time relative to the first scene frame; not exposure time'}
    dump_json(output/'detection_summary.json',summary);dump_json(output/'scene_index_audit.json',audit_index(scenes,recording/'environment.mjpeg'))
    print(json.dumps(summary,indent=2)[:6000]);print(output)


def load_markers(detections,scenes):
    summary=json.loads((detections/'detection_summary.json').read_text(encoding='utf8'))
    with (detections/'marker_samples.jsonl').open(encoding='utf8') as stream:markers=[json.loads(line) for line in stream]
    if summary['scene_frames']!=len(scenes) or [(m['frame'],m['host_batch_us']) for m in markers]!=[(r.frame,r.host_batch_us) for r in scenes]:
        raise ValueError('Marker detection was run on a different scene index')
    return markers,summary


def overlay_targets(markers,correspondence):
    targets=[{'target_valid':m['detected'],'target_scene':m['center'] if m['detected'] else None,'in_view':m['detected']} for m in markers]
    segments=[{'start_host_us':r['start'],'end_host_us':r['end'],'role':r['role'],'target_id':r['target_id']} for r in correspondence]
    return targets,segments


def pair_frames(scenes,markers):
    """Detected scene frames in time order, with the marker centre in native pixels."""
    return [{'scene_frame':rec.frame,'t':rec.host_batch_us,'time_s':m['time_s'],'x':m['center'][0],'y':m['center'][1],
             'side':m['side_px'],'ratio':m['side_ratio']}
            for rec,m in zip(scenes,markers) if m['detected']]


def find_dwells(pairs,settle_s=SETTLE_S,still_px=STILL_PX,gap_s=DWELL_GAP_S,min_dwell_s=MIN_DWELL_S):
    """Contiguous frames where the marker has been still for ``settle_s``; short ones are dropped.

    Stillness is judged over the last ``settle_s`` of detections. Once established it carries
    across a hole in the detections of up to ``gap_s``, so a few unreadable frames do not cut a
    short hold in two.
    """
    settled=[];window=[]
    for p in pairs:
        window=[q for q in window if p['t']-q['t']<=settle_s*1e6]+[p]
        xs=[q['x'] for q in window];ys=[q['y'] for q in window]
        if max(xs)-min(xs)>still_px or max(ys)-min(ys)>still_px:continue
        if window[-1]['t']-window[0]['t']>=settle_s*.8e6 or (settled and p['t']-settled[-1]['t']<=gap_s*1e6):settled.append(p)
    groups=[];current=[]
    for p in settled:
        if current and p['t']-current[-1]['t']>gap_s*1e6:groups.append(current);current=[]
        current.append(p)
    if current:groups.append(current)
    dwells=[]
    for n,frames in enumerate(groups):
        if (frames[-1]['t']-frames[0]['t'])<min_dwell_s*1e6:continue
        dwells.append({'dwell':len(dwells),'frames':frames,'start':frames[0]['t'],'end':frames[-1]['t'],
                       'start_s':frames[0]['time_s'],'end_s':frames[-1]['time_s'],'duration_s':(frames[-1]['t']-frames[0]['t'])/1e6})
    return dwells


def assign_phases(dwells,pairs,break_s=BREAK_S,forced_breaks_s=()):
    """Number the phases: by stretches of marker presence, or by explicit break times."""
    if forced_breaks_s:
        for d in dwells:d['phase']=1+sum(d['start_s']>=b for b in forced_breaks_s)
        return [[None,None] for _ in range(1+len(forced_breaks_s))]
    runs=[]
    for p in pairs:
        if runs and p['t']-runs[-1][1]<=break_s*1e6:runs[-1][1]=p['t']
        else:runs.append([p['t'],p['t']])
    for d in dwells:d['phase']=1+next(i for i,run in enumerate(runs) if run[0]<=d['start']<=run[1])
    return runs


def steady(rows,role=None):
    """Dwells that can be fitted with: the marker was usable in them and the eye did not wander."""
    return [r for r in rows if r['usable'] and not r['stability_warning'] and (role is None or r['role']==role)]


def name_phases(dwells,rows):
    """Role and ID of every dwell, from the phase it was given."""
    for d,r in zip(dwells,rows):
        r['role']=PHASE_ROLES[min(d['phase'],len(PHASE_ROLES))-1]
        r['target_id']=f"P{d['phase']}-{1+sum(x['phase']==d['phase'] for x in dwells[:d['dwell']+1]):02d}"


def window_samples(dwell,valid_eye,pairs,with_time=False):
    """Analysis window of a dwell and its samples: (pupil x, y, marker x, y) per original eye sample.

    Each eye sample is paired with the detected marker frame nearest in host time, so a slow
    drift of the marker inside the dwell does not become an error. ``with_time`` puts the host
    time of the eye sample in front of each row.
    """
    lo=dwell['start']+LEAD_S*1e6;hi=dwell['end']-TAIL_S*1e6
    inside=[p for p in pairs if lo<=p['t']<=hi];times=[p['t'] for p in inside]
    samples=[]
    for r in valid_eye:
        t=int(r['host_batch_us'])
        if inside and lo<=t<=hi:
            p=inside[nearest_index(times,t)]
            if abs(p['t']-t)<=MAX_PAIR_US:samples.append(([t] if with_time else [])+[float(r['pupil_x_px']),float(r['pupil_y_px']),p['x'],p['y']])
    return lo,hi,inside,np.asarray(samples,float).reshape(-1,5 if with_time else 4)


def analyse_dwell(dwell,valid_eye,pairs,pixel_scale=1.):
    """Representative pupil and marker position of one dwell, from the original samples only."""
    lo,hi,inside,samples=window_samples(dwell,valid_eye,pairs)
    centres=np.array([[p['x'],p['y']] for p in inside]).reshape(-1,2)
    row={'window_start_us':int(lo),'window_end_us':int(hi),'window_frames':len(inside),'paired_eye_samples':len(samples),
         'marker_median':np.median(centres,axis=0).tolist() if len(centres) else None,
         'marker_spread_p05_p95_px':float(np.linalg.norm(np.percentile(centres,95,axis=0)-np.percentile(centres,5,axis=0))) if len(centres) else None,
         'marker_side_px':float(np.median([p['side'] for p in inside])) if inside else None,
         'marker_side_ratio':float(np.median([p['ratio'] for p in inside])) if inside else None,
         'kept_eye_samples':0,'eye_spread_p05_p95_px':None,'usable':False,'unusable_reason':'','stability_warning':False}
    if len(samples)<MIN_PAIRED:
        row['unusable_reason']=f'fewer than {MIN_PAIRED} pupil samples paired with the marker';return row
    keep=robust_keep(samples[:,:2]);kept=samples[keep]
    spread=float(np.linalg.norm(np.percentile(kept[:,:2],95,axis=0)-np.percentile(kept[:,:2],5,axis=0)))
    row.update(eye_median=np.median(kept[:,:2],axis=0).tolist(),target_median=np.median(kept[:,2:],axis=0).tolist(),
               eye_p05=np.percentile(kept[:,:2],5,axis=0).tolist(),eye_p95=np.percentile(kept[:,:2],95,axis=0).tolist(),
               eye_spread_p05_p95_px=spread,kept_eye_samples=int(keep.sum()),stability_warning=spread>5.)
    reasons=[]
    if row['marker_spread_p05_p95_px']>MAX_MARKER_SPREAD_PX*pixel_scale:reasons.append(f'marker moved more than {MAX_MARKER_SPREAD_PX*pixel_scale:.0f} px inside the dwell')
    if row['marker_side_ratio']<MIN_SIDE_RATIO:reasons.append(f'card held very obliquely (side ratio below {MIN_SIDE_RATIO})')
    if row['marker_side_px']<MIN_SIDE_PX*pixel_scale:reasons.append(f'marker smaller than {MIN_SIDE_PX*pixel_scale:.0f} px')
    row['unusable_reason']='; '.join(reasons);row['usable']=not reasons
    return row


def coverage_of(fit_rows,width,height):
    """How much of the scene image the fitted dwell positions cover."""
    hull=cv2.convexHull(np.array([r['target_median'] for r in fit_rows],np.float32)).reshape(-1,2)
    low,high=hull.min(axis=0),hull.max(axis=0)
    return {'scene_hull_area_fraction':float(cv2.contourArea(hull)/(width*height)),
            'scene_extent_fraction':{'x':[float(low[0]/width),float(high[0]/width)],'y':[float(low[1]/height),float(high[1]/height)]},
            'note':'share of the scene image covered by the fitted dwell positions; gaze beyond it is extrapolation'}


def evaluate(model,correspondence,valid_eye,pairs,scale,fit_ids,near_px=NEAR_FIT_PX):
    """Error of every detector-valid sample in each dwell; no outlier removal."""
    out=[]
    for r in correspondence:
        if not r['usable'] and 'eye_median' not in r:continue
        _,_,_,samples=window_samples(r,valid_eye,pairs)
        predicted=predict(model,samples[:,:2])*scale if len(samples) else np.zeros((0,2))
        centre=predict(model,[r['eye_median']])[0]*scale
        others=[f for f in correspondence if f['target_id'] in fit_ids and f is not r]
        nearest=min(((float(np.linalg.norm(np.array(f['target_median'])-np.array(r['target_median']))),f['target_id']) for f in others),default=(0.,r['target_id']))
        out.append({'target_id':r['target_id'],'role':r['role'],'phase':r['phase'],'segment':r['dwell'],'used_for_fit':r['target_id'] in fit_ids,
                    'target_center':r['target_median'],'predicted_center':centre.tolist(),
                    'center_error_px':float(np.linalg.norm(centre-np.array(r['target_median']))),
                    **summarize_errors(np.linalg.norm(predicted-samples[:,2:],axis=1)),
                    'nearest_fit_dwell':{'target_id':nearest[1],'distance_px':nearest[0]},
                    'eye_spread_p05_p95_px':r['eye_spread_p05_p95_px'],'usable':r['usable'],'unusable_reason':r['unusable_reason']})
    return out


def angular_scale(correspondence,card_distance_cm,marker_mm=MARKER_FRAME_MM):
    """Native scene pixels per degree, estimated from the printed marker held at ``card_distance_cm``.

    A pinhole estimate from the image size of the marker. The true distance and the lens
    distortion are not measured, so it converts pixels to approximate degrees; it is not a
    calibration of the scene camera.
    """
    sides=[r['marker_side_px'] for r in correspondence if r.get('marker_side_px')]
    if not sides:raise ValueError('No dwell with a detected marker size; pixels cannot be converted to degrees')
    side=float(np.median(sides));focal=side*card_distance_cm*10/marker_mm
    return {'px_per_deg':focal*np.pi/180,'focal_px':focal,'marker_side_px_median':side,'marker_frame_mm':marker_mm,'card_distance_cm':float(card_distance_cm),
            'assumption':f'pinhole scene camera; the printed {marker_mm:g} mm marker frame held {card_distance_cm:g} cm away',
            'note':'estimated from the stated card distance, not measured; the true distance and the lens distortion are unknown'}


def leave_one_out(model,fitted,scale):
    """Each fitted dwell predicted by the same kind of model refitted on the other fitted dwells."""
    from .mapping import leave_one_out as refit_without_each
    x=np.array([r['eye_median'] for r in fitted]);target=np.array([r['target_median'] for r in fitted])/scale;out={}
    for i,(r,refit) in enumerate(zip(fitted,refit_without_each(model,x,target))):
        out[r['target_id']]={'model':refit['model'],'center_error_px':float(np.linalg.norm(predict(refit['model'],[x[i]])[0]*scale-np.array(r['target_median'])))} if 'model' in refit else {'error':refit['error']}
    return out


def accuracy_rows(model,correspondence,valid_eye,pairs,scale,angular=None):
    """Accuracy and precision of every dwell, the marker centre being where the wearer looked.

    ``center_error_px`` is the distance from the marker centre to the median mapped pupil of the
    dwell under the final model; for fitted dwells that is an in-sample figure. ``loo_*`` scores a
    fitted dwell under a model refitted without it. ``sample_*`` scores every detector-valid
    sample in the window with no outlier removal. ``sd_x_px``, ``sd_y_px`` and ``rms_s2s_px`` are
    the scatter of the mapped samples around their own position: precision, not accuracy. The
    scatter is given as the radius holding 50% and 90% of the samples, which a few samples mapped
    far away do not inflate, unlike a standard deviation.
    Keys starting with an underscore hold the sample arrays for plotting and are not written out.
    """
    per_deg=(angular or {}).get('px_per_deg');fitted=[r for r in correspondence if r['target_id'] in model['fit_target_ids']]
    loo=leave_one_out(model,fitted,scale);rows=[]
    for r in correspondence:
        if 'eye_median' not in r:continue
        _,_,_,s=window_samples(r,valid_eye,pairs,with_time=True)
        mapped=predict(model,s[:,1:3])*scale if len(s) else np.zeros((0,2));errors=np.linalg.norm(mapped-s[:,3:5],axis=1)
        centre=predict(model,[r['eye_median']])[0]*scale;target=np.array(r['target_median']);offset=centre-target
        steps=np.linalg.norm(np.diff(mapped,axis=0),axis=1)[np.diff(s[:,0])<=MAX_PAIR_US] if len(s)>1 else np.zeros(0)
        spread=np.linalg.norm(mapped-np.median(mapped,axis=0),axis=1)
        others=[f for f in fitted if f is not r]
        nearest=min(((float(np.linalg.norm(np.array(f['target_median'])-target)),f['target_id']) for f in others),default=(0.,r['target_id']))
        row={'target_id':r['target_id'],'phase':r['phase'],'role':r['role'],'start_s':r['start_s'],'end_s':r['end_s'],
             'used_for_fit':r['target_id'] in model['fit_target_ids'],'usable':r['usable'],'unusable_reason':r['unusable_reason'],
             'target_x_px':float(target[0]),'target_y_px':float(target[1]),'predicted_x_px':float(centre[0]),'predicted_y_px':float(centre[1]),
             'center_error_px':float(np.linalg.norm(offset)),'offset_dx_px':float(offset[0]),'offset_dy_px':float(offset[1]),
             **{f'sample_{k}':v for k,v in summarize_errors(errors).items() if k!='samples'},'samples':int(len(errors)),
             'scatter_r50_px':float(np.percentile(spread,50)) if len(spread) else None,'scatter_r90_px':float(np.percentile(spread,90)) if len(spread) else None,
             'rms_s2s_px':float(np.sqrt(np.mean(steps*steps))) if len(steps) else None,
             'eye_spread_p05_p95_px':r['eye_spread_p05_p95_px'],'marker_side_px':r['marker_side_px'],'stability_warning':r['stability_warning'],
             'nearest_fit_dwell':nearest[1],'nearest_fit_dwell_distance_px':nearest[0]}
        refit=loo.get(r['target_id'])
        if refit and 'model' in refit:
            points=predict(refit['model'],s[:,1:3])*scale;loo_errors=np.linalg.norm(points-s[:,3:5],axis=1)
            row.update(loo_center_error_px=refit['center_error_px'],**{f'loo_sample_{k}':v for k,v in summarize_errors(loo_errors).items() if k!='samples'},
                       _loo_mapped=points.tolist(),_loo_sample_errors=loo_errors.tolist())
        elif refit:row['loo_unavailable']=refit['error']
        if per_deg:
            for key in ('center_error_px','sample_median_px','sample_p95_px','sample_rms_px','scatter_r50_px','scatter_r90_px','rms_s2s_px','loo_center_error_px','loo_sample_rms_px'):
                if row.get(key) is not None:row[key[:-3]+'_deg']=row[key]/per_deg
        row.update(_mapped=mapped.tolist(),_sample_errors=errors.tolist());rows.append(row)
    return rows


def dwell_picture(recording,scenes,rows,output):
    """One scene frame from the middle of every dwell, with its marker position and role."""
    times=[s.host_batch_us for s in scenes];panels=[]
    with (recording/'environment.mjpeg').open('rb') as stream:
        for r in rows:
            if not r['marker_median']:continue
            rec=scenes[nearest_index(times,(r['start']+r['end'])//2)]
            image=cv2.imdecode(np.frombuffer(read_jpeg(stream,rec),np.uint8),1)
            if image is None:raise ValueError(f'Cannot decode scene {rec.frame}')
            thumb=thumbnail(image,f"{r['target_id']} {r['role']} {r['start_s']:.1f}s"+('' if r['usable'] else '  UNUSABLE'),(0,255,255) if r['usable'] else (0,140,255))
            cv2.circle(thumb,tuple(np.round(np.array(r['marker_median'])*(THUMBNAIL[0]/image.shape[1])).astype(int)),12,(0,0,255),2)
            panels.append(thumb)
    if panels:write_image(output/'dwell_overview.jpg',sheet(panels))


def in_deg(stats,per_deg):
    """A ``summarize_errors`` block converted from pixels to degrees."""
    return {k[:-3]+'_deg':v/per_deg for k,v in stats.items() if k.endswith('_px')} if per_deg and stats.get('samples') else {}


def accuracy_summary(rows,near_px=NEAR_FIT_PX,angular=None):
    """Aggregate the dwell rows: in-sample, cross-validated and held-out accuracy, and precision."""
    def centre(group,key='center_error_px'):return summarize_errors([r[key] for r in group if r.get(key) is not None])
    def pooled(group,key):return summarize_errors([e for r in group for e in r.get(key,())])
    fit=[r for r in rows if r['used_for_fit']];held=[r for r in rows if r['role']=='validation_unseen']
    far=[r for r in held if r['nearest_fit_dwell_distance_px']>=near_px];cross=[r for r in fit if 'loo_center_error_px' in r]
    dropped=[r for r in rows if r['role']=='fit' and not r['used_for_fit']];stable=[r for r in rows if r['usable'] and not r.get('stability_warning')]
    per_deg=(angular or {}).get('px_per_deg')
    out={'in_sample':{'dwells':len(fit),'center_error_px':centre(fit),'sample_error_px':pooled(fit,'_sample_errors')},
         'cross_validated':{'dwells':len(cross),'center_error_px':centre(cross,'loo_center_error_px'),'sample_error_px':pooled(cross,'_loo_sample_errors'),
                            'unavailable':{r['target_id']:r['loo_unavailable'] for r in fit if 'loo_unavailable' in r},
                            'method':'each fitted dwell predicted by the same kind of model refitted on the other fitted dwells; the model kind itself was chosen with all of them'},
         'held_out':{'dwells':len(held),'center_error_px':centre(held),'sample_error_px':pooled(held,'_sample_errors'),
                     'near_px':near_px,'far_from_fit_dwells':len(far),'their_center_error_px':centre(far),'their_sample_error_px':pooled(far,'_sample_errors')},
         'excluded_fit_dwells':{'ids':[r['target_id'] for r in dropped],'center_error_px':centre(dropped)},
         'precision':{'dwells':len(stable),'method':'distance of the mapped samples of each stable dwell from their own median: the radius holding 50% and 90% of them, then the median over dwells; rms_s2s is the root-mean-square step between samples at most 20 ms apart',
                      **{name:float(np.median([r[key] for r in stable if r.get(key) is not None])) if any(r.get(key) is not None for r in stable) else None
                         for name,key in (('median_scatter_r50_px','scatter_r50_px'),('median_scatter_r90_px','scatter_r90_px'),('median_rms_s2s_px','rms_s2s_px'))}},
         # A dwell whose samples are mostly tight but some far off: the per-sample P95 does not describe it.
         'dwells_with_far_samples':[{'target_id':r['target_id'],'sample_median_px':r['sample_median_px'],'sample_p95_px':r['sample_p95_px'],'farther_than_px':3*r['sample_median_px']}
                                    for r in stable if r['sample_p95_px']>max(3*r['sample_median_px'],r['sample_median_px']+60)],
         'angular':angular}
    # Held-out positions that are not repeats are the fairest; without them, each fitted position
    # scored by the others; the fitted positions under the final model only when there is nothing else.
    for block in ('held_out','cross_validated','in_sample'):
        key='their_center_error_px' if block=='held_out' else 'center_error_px';count='far_from_fit_dwells' if block=='held_out' else 'dwells'
        if out[block][key]['samples']:
            out['recommended']={'basis':block,'center_error_px':out[block][key],'center_error_deg':in_deg(out[block][key],per_deg),
                                'sample_error_px':out[block]['their_sample_error_px' if block=='held_out' else 'sample_error_px'],'dwells':out[block][count]};break
    for block in [b for b in (*out.values(),out.get('recommended',{})) if isinstance(b,dict)]:
        for key in [k for k in block if k.endswith('_px') and isinstance(block[k],dict)]:
            degrees=in_deg(block[key],per_deg)
            if degrees:block[key.replace('_px','_deg')]=degrees
    if per_deg:out['precision'].update({name.replace('_px','_deg'):value/per_deg for name,value in out['precision'].items() if name.startswith('median_') and value is not None})
    return out


def plot_accuracy(rows,summary,path,scene_size):
    """Left: marker centre, mapped samples and error of every dwell in the scene image. Right: the errors per dwell."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    width,height=scene_size
    fig,(map_ax,bar_ax)=plt.subplots(1,2,figsize=(16,6.5),gridspec_kw={'width_ratios':[16,10]})
    colours=[]
    for r in rows:
        colour='tab:orange' if r['used_for_fit'] else ('tab:blue' if r['role']=='validation_unseen' else 'tab:gray');colours.append(colour)
        mapped=np.array(r['_mapped']).reshape(-1,2)
        if len(mapped):map_ax.scatter(mapped[:,0],mapped[:,1],s=3,color=colour,alpha=.15,lw=0)
        t=(r['target_x_px'],r['target_y_px']);p=(r['predicted_x_px'],r['predicted_y_px'])
        map_ax.plot([t[0],p[0]],[t[1],p[1]],color=colour,lw=1.3,zorder=3)
        map_ax.scatter(*t,marker='+',s=120,color='black',lw=1.5,zorder=4);map_ax.scatter(*p,marker='o',s=30,color=colour,edgecolor='black',lw=.5,zorder=4)
        map_ax.annotate(f"{r['target_id']} {r['center_error_px']:.0f}px",(p[0],p[1]),xytext=(5,-11),textcoords='offset points',fontsize=7)
    map_ax.set_xlim(0,width);map_ax.set_ylim(height,0);map_ax.set_aspect('equal')
    map_ax.set(title='Calibration dwells: marker centre (+), mapped samples, median estimate (o)',xlabel='Scene x (native px)',ylabel='Scene y (native px)')
    y=np.arange(len(rows));final=[r['center_error_px'] for r in rows];cross=[r.get('loo_center_error_px') for r in rows]
    bar_ax.barh(y,final,color=colours,alpha=.45,label='centre error, final model')
    if any(c is not None for c in cross):bar_ax.barh(y,[c if c is not None else 0. for c in cross],color=colours,hatch='///',edgecolor='white',lw=.6,label='centre error, model refitted without this dwell')
    bar_ax.scatter([r['sample_p95_px'] for r in rows],y,marker='|',s=220,color='black',lw=1.4,label='per-sample P95, final model',zorder=5)
    kept=[v for v,r in zip(final,rows) if r['used_for_fit'] or r['role']=='validation_unseen']+[v for v in cross if v is not None]
    limit=1.4*max(kept or final);bar_ax.set_xlim(0,limit)
    for i,r in enumerate(rows):
        reach=max(r['center_error_px'],r['sample_p95_px'],r.get('loo_center_error_px') or 0.)
        bar_ax.text(min(reach,limit*.99)+limit*.01,i,f"{r['center_error_px']:.1f}",va='center',fontsize=7)
    best=summary['recommended']['center_error_px']
    bar_ax.axvline(best['median_px'],color='tab:red',ls='--',lw=1,label=f"recommended median {best['median_px']:.1f} px ({summary['recommended']['basis']})")
    bar_ax.set_yticks(y,[f"{r['target_id']} ({ROLE_EN[r['role']]})"+(', excluded' if r['role']=='fit' and not r['used_for_fit'] else '') for r in rows],fontsize=8)
    bar_ax.invert_yaxis();bar_ax.set(title='Error per dwell (native px; the axis is cut for outliers)',xlabel='pixels')
    bar_ax.legend(handles=[Patch(color='tab:orange',label='fitted position'),Patch(color='tab:blue',label='held-out position'),
                           Patch(color='tab:gray',label='fitted but excluded, or recheck')]+bar_ax.get_legend_handles_labels()[0],fontsize=7,loc='lower right')
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def accuracy_markdown(rows,summary,title,scene_size,command=''):
    """The accuracy figures in Chinese, with what each of them is based on."""
    width,height=scene_size;angular=summary.get('angular');per_deg=(angular or {}).get('px_per_deg');side=(angular or {}).get('marker_side_px_median')
    def px(value):return '—' if value is None else f'{value:.1f} 像素'+(f'（约 {value/per_deg:.2f}°）' if per_deg else '')
    def line(block,count=True):
        c=block.get('center_error_px') or {};s=block.get('sample_error_px') or {}
        if not c.get('samples'):return '没有可用的停留段。'
        return (f"{c['samples']} 处：" if count else '')+f"中心偏差中位 {px(c['median_px'])}，P95 {px(c['p95_px'])}，最大 {px(c['max_px'])}。"+(
            f"逐样本误差（停留期间每个眼样本各自到码中心的距离）中位 {px(s['median_px'])}，P95 {px(s['p95_px'])}。" if s.get('samples') else '')
    where={'held_out':'独立检验点','cross_validated':'留一交叉验证','in_sample':'拟合点'}
    best=summary['recommended'];held=summary['held_out'];p=summary['precision']
    low,high=PROTOCOL['distance_cm']
    lines=[f'# 标定段准确度报告：{title}','',
           f'依据是标定阶段看着码的那段录像：卡片每停稳一次算一个停留段，码在画面里的中心当作注视真值，映射估计点到它的距离记为误差。'
           f'单位是场景相机原生像素（{width}×{height}）'
           +(f'；括号里的角度是估算值：把场景相机当作针孔相机、印刷的 {angular["marker_frame_mm"]:g} 毫米黑框举在 {angular["card_distance_cm"]:g} 厘米处，'
             f'折合每度 {per_deg:.1f} 像素。实际举在 {low:g} 厘米时角度约大 {100*(angular["card_distance_cm"]/low-1):.0f}%，{high:g} 厘米时约小 {100*(1-angular["card_distance_cm"]/high):.0f}%；镜头畸变没有测量。' if per_deg else
             '；没有做角度换算（加 `--card-distance-cm` 并填举卡距离可以得到估算值）。'),'',
           '## 结论','',
           f"- **推荐口径：{where[best['basis']]}。** {line(best)}",
           f"- **拟合点（参与拟合的位置，模型见过这些数据，偏乐观）。** {line(summary['in_sample'])}",
           f"- **留一交叉验证（每个拟合点轮流拿出来，用其余点重新拟合后预测它）。** {line(summary['cross_validated'])}",
           f"- **独立检验点（录制时走了第二阶段、从未参与拟合的位置）。** {line(held)}"
           +(f" 其中离任何拟合点 {held['near_px']:.0f} 像素以外、不是重复测量的有 {held['far_from_fit_dwells']} 处，"
             f"中心偏差中位 {px(held['their_center_error_px']['median_px'])}，最大 {px(held['their_center_error_px']['max_px'])}。" if held['far_from_fit_dwells']<held['dwells'] else ''),
           f"- **精密度（停留期间估计点自身的散布，越小越稳）。** {p['dwells']} 个进入拟合或检验的稳定停留段：一半估计点落在其中位位置半径 {px(p['median_scatter_r50_px'])}以内，90% 在 {px(p['median_scatter_r90_px'])}以内（各停留段的中位水平）；"
           f"相邻眼样本间的均方根位移 {px(p['median_rms_s2s_px'])}。",'',
           '推荐口径的选择：有独立检验点时用它，它最接近真实任务里的表现；没有时用留一交叉验证；两者都没有才用拟合点。','',
           '## 每个停留段','',
           '| 停留段 | 用途 | 时间（秒） | 码中心（像素） | 偏差 dx、dy | 中心偏差 | 逐样本中位 / P95 | 留一后的中心偏差 | 停留内散布半径（50%、90% 的样本） |',
           '|---|---|---|---:|---:|---:|---|---:|---|']
    for r in rows:
        dropped=r['role']=='fit' and not r['used_for_fit']
        why=r['unusable_reason'] or '停留期间眼位散布过大'
        use=ROLE_ZH[r['role']]+(f"（{why}，未参与拟合）" if dropped else '')
        lines.append(f"| {r['target_id']} | {use} | {r['start_s']:.2f}–{r['end_s']:.2f} | ({r['target_x_px']:.0f}, {r['target_y_px']:.0f}) | "
                     f"{r['offset_dx_px']:+.1f}、{r['offset_dy_px']:+.1f} | {r['center_error_px']:.1f}"+(f"（{r['center_error_deg']:.2f}°）" if per_deg else '')+
                     f" | {r['sample_median_px']:.1f} / {r['sample_p95_px']:.1f} | "+(f"{r['loo_center_error_px']:.1f}" if 'loo_center_error_px' in r else '—')+
                     f" | {r['scatter_r50_px']:.1f} / {r['scatter_r90_px']:.1f} |")
    far=summary['dwells_with_far_samples']
    if far:lines+=['','停留期间有少量样本落在远处的停留段（多数样本集中，逐样本误差的 P95 被它们拉大）：'+'；'.join(f"{d['target_id']} 中位 {d['sample_median_px']:.1f} 像素、P95 {d['sample_p95_px']:.1f} 像素" for d in far)
                 +'。可能是瞳孔检测通过了筛选但位置不对，或眼睛短暂离开，没有逐帧核对。']
    lines+=['','## 这些数字的含义和限制','',
            '- 真值是“佩戴者盯着码正中央黑色小方块的中心”。'+(f'黑框在画面里约 {side:.0f} 像素宽时，这个方块约 {side/7:.0f} 像素宽，眼睛落在方块内任何一处都算盯着中心，所以偏差里包含注视目标本身的大小。' if side else ''),
            '- 拟合点上的偏差偏乐观；留一交叉验证和独立检验点更接近“标定过的范围内、没直接用过的位置”的表现。被排除出拟合的停留段（'+('、'.join(summary['excluded_fit_dwells']['ids']) or '无')+'）偏差只作参考，不计入上面的口径。',
            '- 这些数字只对标定时卡片的距离有效。看更近或更远的物体会有额外偏差，大小取决于两路相机在眼镜上的安装位置，目前没有测量；超出标定覆盖范围的画面区域属于外推。',
            '- 这是二维映射在画面上的误差，不是三维视线方向的误差。换一次佩戴或眼镜移位后需要重新标定。']
    if summary['cross_validated']['unavailable']:lines.append(f"- 留一交叉验证在这些停留段上做不了：{summary['cross_validated']['unavailable']}。")
    if summary.get('phase_note'):
        lines.append('- 这次录像里卡片没有按阶段拿开：按“卡片离开画面”自动划分后，第一阶段可用的停留段不足，所以全部停留段都用于了拟合，'
                     '“独立检验点”一项为空，准确度请看留一交叉验证。录制时在两个阶段之间把卡片拿开 1.5 秒以上，就能得到独立检验点。')
    if command:lines+=['','## 重新生成','','```powershell',command,'```']
    return '\n'.join(lines)+'\n'


def write_accuracy(output,rows,summary,title,scene_size,command=''):
    """The accuracy table as CSV, JSON, a plot and a short Chinese report."""
    columns=[]
    for r in rows:columns+=[k for k in r if not k.startswith('_') and k not in columns]
    with (output/ACCURACY_FILES['table']).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    dump_json(output/ACCURACY_FILES['summary'],summary);plot_accuracy(rows,summary,output/ACCURACY_FILES['plot'],scene_size)
    (output/ACCURACY_FILES['report']).write_text(accuracy_markdown(rows,summary,title,scene_size,command),encoding='utf8')


def interpreter(root):
    """The interpreter running this, as it is named on a command line typed in the project folder: relative when it
    belongs to the folder (the environment of the source folder, the runtime of the distribution), else in full."""
    try:relative=os.path.relpath(sys.executable,root)
    except ValueError:relative='..'                                 # on another drive: there is no relative path
    return sys.executable if relative.startswith('..') else '.\\'+relative


def fit(root,recording,eye_run,detections,output,breaks_s=(),card_distance_cm=None,overlay=True):
    output.mkdir(parents=True,exist_ok=False)
    eye,eyes=load_eye_samples(recording,eye_run)
    scenes=read_index(recording/'environment-frames.csv')
    markers,summary=load_markers(detections,scenes)
    width,height=summary['image_size_px'];scale=np.array([float(width),float(height)]);k=width/REFERENCE_WIDTH
    pairs=pair_frames(scenes,markers)
    if len(pairs)<30:raise ValueError('Marker detected in too few scene frames; see marker_contact.jpg and check the card')
    dwells=find_dwells(pairs,still_px=STILL_PX*k)
    if not dwells:
        raise ValueError(f'No dwell where the marker was still long enough (about {MIN_HOLD_S:.1f} s in total); '
                         f'hold each position for about {PROTOCOL["hold_s"]:g} s. See {detections/"marker_contact.jpg"}')
    runs=assign_phases(dwells,pairs,forced_breaks_s=breaks_s)
    valid_eye=[r for r in eye if r['status_2d']=='valid' and r['pupil_x_px'] not in ('',None)]
    correspondence=[dict(d,**analyse_dwell(d,valid_eye,pairs,k)) for d in dwells]
    name_phases(dwells,correspondence)
    # Without stated break times the phases come from the card leaving the picture. Too few stable dwells in
    # the first phase while there are enough in all: the card was not taken away between phases, or the first
    # phase was cut in two. Then every dwell is fitted, as if one phase had been stated, and the refitted
    # check stands in for the held-out one.
    merged=False
    if not breaks_s and len(steady(correspondence,'fit'))<MIN_FIT and len(steady(correspondence))>=MIN_FIT:
        for d in dwells:d['phase']=1
        name_phases(dwells,correspondence);merged=True
    # Dwell diagnostics are written before fitting, so a refused fit can still be inspected.
    keys=('target_id','phase','role','start_s','end_s','duration_s','paired_eye_samples','kept_eye_samples','eye_spread_p05_p95_px','marker_side_px','marker_side_ratio','usable','unusable_reason')
    dwell_table=[{k:r[k] for k in keys} for r in correspondence]
    dump_json(output/'correspondences.json',correspondence);dump_json(output/'dwells.json',dwell_table)
    dwell_picture(recording,scenes,correspondence,output)
    stable=steady(correspondence,'fit')
    if len(stable)<MIN_FIT:
        found=len(correspondence);held=len(steady(correspondence));stated=', '.join(f'{b:g}' for b in breaks_s)
        if breaks_s:text=f'Only {len(stable)} stable fit dwells in the first phase; at least {MIN_FIT} are needed ({held} of the {found} dwells are stable in any phase; breaks forced at {stated} s). '
        else:text=f'Only {held} of the {found} dwells are stable; at least {MIN_FIT} are needed. '
        raise ValueError(text+f'See dwell_overview.jpg and dwells.json in {output}')
    x=np.array([r['eye_median'] for r in stable]);target=np.array([r['target_median'] for r in stable])/scale
    model,selection=select_model(x,target);model=with_output_frame(model,scale)
    model['fit_target_ids']=[r['target_id'] for r in stable]
    model['excluded_fit_target_ids']=[r['target_id'] for r in correspondence if r['role']=='fit' and r['usable'] and r['stability_warning']]
    model['scope']='this wearer, this wearing session, approximate distance of the marker; not physical 3D gaze'
    model['calibration_method']='single moving ArUco marker; dwells paired by host reception time'
    dump_json(output/'mapping.json',model);dump_json(output/'model_selection.json',selection)
    candidates={'affine':fit_model(x,target,'affine',0.0)}
    candidates.update({f'quadratic_r{ridge}':fit_model(x,target,'quadratic',ridge) for ridge in RIDGE_CANDIDATES})
    candidates={name:with_output_frame(candidate,scale) for name,candidate in candidates.items()}
    dump_json(output/'candidate_models.json',candidates)
    hull=support_hull(model,correspondence)
    evaluations=evaluate(model,correspondence,valid_eye,pairs,scale,model['fit_target_ids'],NEAR_FIT_PX*k)
    dump_json(output/'target_evaluation.json',evaluations)
    unseen=[e['center_error_px'] for e in evaluations if e['role']=='validation_unseen']
    unseen_far=[e['center_error_px'] for e in evaluations if e['role']=='validation_unseen' and e['nearest_fit_dwell']['distance_px']>=NEAR_FIT_PX*k]
    angular=angular_scale(correspondence,card_distance_cm) if card_distance_cm else None
    units=f'native {width}x{height} scene pixels'+(f'; degrees estimated from a card distance of {card_distance_cm:g} cm' if angular else '; no degree conversion')
    sources={source_label(p,root):digest(p) for p in [recording/'eye.mjpeg',recording/'environment.mjpeg',eye_run/'samples.csv',detections/'marker_samples.jsonl']}
    pipeline={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('marker.py'),Path(__file__).with_name('apply_calibration.py'))}
    scored_rows=accuracy_rows(model,correspondence,valid_eye,pairs,scale,angular)
    scored=accuracy_summary(scored_rows,NEAR_FIT_PX*k,angular)
    if merged:scored['phase_note']=ONE_PHASE
    scored.update(recording=recording.name,mapping=source_label(output/"mapping.json",root),model_kind=model['kind'],fit_points=len(model['fit_target_ids']),
                  units=units,sources=sources,pipeline_source_sha256=pipeline)
    write_accuracy(output,scored_rows,scored,recording.name,(width,height),f'{interpreter(root)} -m eyetrack.marker_calibration accuracy --recording {recording.name} '
                   f'--eye-results {source_label(eye_run,root)} --detections {source_label(detections,root)} --mapping {source_label(output/"mapping.json",root)} '
                   f'--output outputs\\新的准确度目录'+(f' --card-distance-cm {card_distance_cm:g}' if card_distance_cm else ''))
    report={'recording':recording.name,'method':model['calibration_method'],'dictionary':summary['dictionary'],'marker_id':summary['marker_id'],
            'eye_frames':len(eye),'scene_frames':len(scenes),'marker_frames':len(pairs),'dwells':len(dwells),
            'phases':1 if merged else 1+len(breaks_s) if breaks_s else len(runs),
            'phase_breaks':'explicit seconds' if breaks_s else ONE_PHASE if merged else f'marker out of view for at least {BREAK_S}s',
            'dwell_table':dwell_table,
            'fit_points':len(stable),'excluded_unstable_fit_dwells':model['excluded_fit_target_ids'],
            'model_kind':model['kind'],'model_rationale':selection['rationale'],
            'in_sample_centre_errors_px':summarize_errors([e['center_error_px'] for e in evaluations if e['used_for_fit']]),
            'validation_centre_errors_px':summarize_errors(unseen),'validation_not_used_for_fitting_or_model_choice':True,
            'near_fit_dwell_px':NEAR_FIT_PX*k,'validation_dwells_far_from_fit_dwells':len(unseen_far),'their_centre_errors_px':summarize_errors(unseen_far),
            'accuracy':scored,
            'coverage':coverage_of(stable,width,height),'support_hull_eye_px':hull.tolist(),
            'units':units,'sources':sources,'pipeline_source_sha256':pipeline}
    dump_json(output/'report.json',report)
    dump_json(output/'settings.json',{'dwell_parameters':{'settle_s':SETTLE_S,'still_px':STILL_PX*k,'max_marker_spread_px':MAX_MARKER_SPREAD_PX*k,'dwell_gap_s':DWELL_GAP_S,
                                                         'min_dwell_s':MIN_DWELL_S,'lead_s':LEAD_S,'tail_s':TAIL_S,'phase_break_s':BREAK_S,'max_pair_us':MAX_PAIR_US,
                                                         'min_paired_samples':MIN_PAIRED,'min_marker_side_px':MIN_SIDE_PX*k,'min_marker_side_ratio':MIN_SIDE_RATIO,
                                                         'near_fit_dwell_px':NEAR_FIT_PX*k,'forced_breaks_s':list(breaks_s)},
                                      'roles':dict(enumerate(PHASE_ROLES,1)),'image_size_px':summary['image_size_px']})
    plot_evaluation(evaluations,output)
    if not overlay:return report
    mapped,eye_counts=map_eye_samples(model,hull,eye,output/'gaze_samples.csv',list(candidates.values()))
    targets,segments=overlay_targets(markers,correspondence)
    overlay=render(recording,eye,eyes,scenes,mapped,model,output,video='calibrated_scene_overlay.mp4',targets=targets,segments=segments,
                   title='MARKER CALIBRATION DEMO (PROVISIONAL) | YELLOW: estimate | CYAN: marker centre',
                   legend='Orange dashed: outside the support of the fitted points',
                   footer=f"{len(stable)}-point {model['kind']} fit from marker dwells. Depth changes may reduce accuracy.")
    dump_json(output/'overlay_summary.json',overlay);dump_json(output/'eye_mapping_status.json',dict(eye_counts))
    print(json.dumps({k:v for k,v in report.items() if k not in ('dwell_table','support_hull_eye_px')},indent=2))
    print(json.dumps(report['dwell_table'],indent=1)[:6000]);print(output)
    return report


def accuracy(root,recording,eye_run,detections,mapping_path,output,card_distance_cm=None):
    """Score the calibration dwells under a saved marker mapping, without fitting again."""
    output.mkdir(parents=True,exist_ok=False)
    eye,_=load_eye_samples(recording,eye_run)
    scenes=read_index(recording/'environment-frames.csv');markers,summary=load_markers(detections,scenes)
    model=json.loads(mapping_path.read_text(encoding='utf8'));folder=mapping_path.parent
    correspondence=json.loads((folder/'correspondences.json').read_text(encoding='utf8'))
    recorded=json.loads((folder/'report.json').read_text(encoding='utf8'))['sources']
    for path in (eye_run/'samples.csv',detections/'marker_samples.jsonl'):
        known=[v for k,v in recorded.items() if k.replace('\\','/').endswith('/'+path.name)]
        if known!=[digest(path)]:raise ValueError(f'{path} is not the file the mapping in {folder} was fitted from')
    known={r['target_id'] for r in correspondence}
    if [t for t in model['fit_target_ids'] if t not in known]:raise ValueError(f'correspondences.json in {folder} does not hold the fitted dwells of the mapping')
    scale=np.array(model['output_scale'],float)
    if scale.tolist()!=list(map(float,summary['image_size_px'])):raise ValueError('The scene image size differs from the one the mapping was fitted for')
    pairs=pair_frames(scenes,markers)
    valid_eye=[r for r in eye if r['status_2d']=='valid' and r['pupil_x_px'] not in ('',None)]
    angular=angular_scale(correspondence,card_distance_cm) if card_distance_cm else None
    rows=accuracy_rows(model,correspondence,valid_eye,pairs,scale,angular)
    result=accuracy_summary(rows,NEAR_FIT_PX*(scale[0]/REFERENCE_WIDTH),angular)
    result.update(recording=recording.name,mapping=source_label(mapping_path,root),model_kind=model['kind'],fit_points=len(model['fit_target_ids']),
                  units=f'native {int(scale[0])}x{int(scale[1])} scene pixels'+(f'; degrees estimated from a card distance of {card_distance_cm:g} cm' if angular else '; no degree conversion'),
                  sources={source_label(p,root):digest(p) for p in (recording/'eye.mjpeg',recording/'environment.mjpeg',eye_run/'samples.csv',detections/'marker_samples.jsonl',mapping_path)},
                  pipeline_source_sha256={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('mapping.py'))})
    write_accuracy(output,rows,result,recording.name,(int(scale[0]),int(scale[1])),
                   f'{interpreter(root)} -m eyetrack.marker_calibration accuracy --recording {recording.name} --eye-results {source_label(eye_run,root)} '
                   f'--detections {source_label(detections,root)} --mapping {source_label(mapping_path,root)} --output outputs\\新的准确度目录'
                   +(f' --card-distance-cm {card_distance_cm:g}' if card_distance_cm else ''))
    print(json.dumps({k:v for k,v in result.items() if k!='sources'},indent=2)[:6000]);print(output)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    d=sub.add_parser('detect',help='find the marker in every scene frame')
    d.add_argument('--recording',required=True);d.add_argument('--output',required=True)
    d.add_argument('--dictionary',default=DICTIONARY_NAME);d.add_argument('--marker-id',type=int,default=DEFAULT_MARKER_ID)
    f=sub.add_parser('fit',help='pair marker dwells with pupil positions and fit the mapping')
    f.add_argument('--recording',required=True);f.add_argument('--eye-results',required=True)
    f.add_argument('--detections',required=True);f.add_argument('--output',required=True)
    f.add_argument('--breaks',default='',help='comma-separated seconds, from the first scene frame, that force phase boundaries')
    f.add_argument('--card-distance-cm',type=float,default=None,help='distance the card was held at; adds an approximate pixel-to-degree conversion')
    f.add_argument('--no-overlay',action='store_true',help='skip the English diagnostic overlay video')
    a=sub.add_parser('accuracy',help='score the calibration dwells under a saved mapping, without fitting again')
    a.add_argument('--recording',required=True);a.add_argument('--eye-results',required=True);a.add_argument('--detections',required=True)
    a.add_argument('--mapping',required=True,help='mapping.json written by fit');a.add_argument('--output',required=True)
    a.add_argument('--card-distance-cm',type=float,default=None,help='distance the card was held at; adds an approximate pixel-to-degree conversion')
    args=parser.parse_args();root=Path(__file__).resolve().parents[2]   # paths on the command line are relative to the project root
    if args.command=='detect':detect(root,root/args.recording,root/args.output,args.dictionary,args.marker_id)
    elif args.command=='fit':fit(root,root/args.recording,root/args.eye_results,root/args.detections,root/args.output,tuple(float(v) for v in args.breaks.split(',') if v.strip()),args.card_distance_cm,overlay=not args.no_overlay)
    else:accuracy(root,root/args.recording,root/args.eye_results,root/args.detections,root/args.mapping,root/args.output,args.card_distance_cm)


if __name__=='__main__':main()
