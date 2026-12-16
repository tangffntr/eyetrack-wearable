"""Apply a saved calibration to a recording, or to one time range of it, without refitting it."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .cli import digest,dump_json
from .mapping import predict
from .recording import read_index,read_jpeg,audit_index,write_image
from .scene_demo import nearest_index
from .zh import Captions,KIND_ZH,mapping_status_zh

WIDTH,SCENE_HEIGHT,FPS=1280,720,30.
# The scene fills the frame; text and the eye inset sit in a band below it, so no estimate is hidden.
INSET=(160,120);TEXT_X=176;HEIGHT=SCENE_HEIGHT+INSET[1]+4
GAZE_FIELDS=['eye_frame','host_batch_us','timestamp_s','status_2d','mapping_status','x_scene_px','y_scene_px','support_signed_distance_eye_px','model_spread_px']
ASSOCIATION_FIELDS=['output_frame','output_time_s','scene_frame','scene_host_batch_us','scene_relative_s','eye_frame','eye_host_batch_us',
                   'host_delta_us','status','x_scene_px','y_scene_px','support_signed_distance_eye_px',
                   'role','target_id','target_x_native_px','target_y_native_px','repeated_scene_frame']
DRAWN=('mapped_in_support','extrapolated')
# What a calibration segment was for, as the Chinese captions of the console's 标定验证叠加视频 name it;
# a role that is not listed is shown as its code.
ROLE_ZH={'fit':'拟合点','validation_unseen':'独立检验点','validation_repeated_center':'检验点（重看中心）','postcheck_repeated_center':'复检（重看中心）',
         'demo_not_fit':'示范点（不参与拟合）','instruction_or_transition':'讲解或过渡'}


def status_line(i,status,delta,role='',target_id=''):
    """The line under the legend of the English diagnostic overlays: the segment being looked at, the time,
    where the estimate lies, and how far the eye sample is from the scene frame."""
    return f"{(role+' '+target_id).strip()+' | ' if role else ''}t={i/FPS:.2f}s | {status} | host delta {delta/1000:+.2f}ms"


def status_line_zh(i,status,delta,role='',target_id=''):
    """The same line in Chinese. The target's code stays as it is, like the names on the object boxes."""
    name=f"{ROLE_ZH.get(role,role)} {target_id}".strip()
    return (f'{name} ｜ ' if name else '')+f't={i / FPS:.2f} 秒 ｜ {mapping_status_zh(status)} ｜ 眼帧时间差 {delta / 1000:+.2f} 毫秒'


def support_hull(model,correspondences):
    points=[r['eye_median'] for r in correspondences if r['role']=='fit' and r['target_id'] in model['fit_target_ids']]
    if len(points)<3:raise ValueError('Insufficient calibration support points')
    hull=cv2.convexHull(np.asarray(points,np.float32)).reshape(-1,2)
    if cv2.contourArea(hull)<1e-6:raise ValueError('Degenerate calibration support')
    return hull


def map_sample(model,row,hull):
    if row['status_2d']!='valid':return None,row['status_2d'],None
    point=np.asarray([float(row['pupil_x_px']),float(row['pupil_y_px'])])
    if not np.isfinite(point).all():return None,'nonfinite_input',None
    signed=float(cv2.pointPolygonTest(hull.astype(np.float32),tuple(map(float,point)),True))
    mapped=predict(model,[point])[0]*np.asarray(model['output_scale'])
    if not np.isfinite(mapped).all():return None,'nonfinite_mapping',signed
    w,h=model['output_scale']
    if not (0<=mapped[0]<w and 0<=mapped[1]<h):return mapped,'out_of_scene',signed
    # No padding silently enlarges the previously observed domain.
    return mapped,'mapped_in_support' if signed>=0 else 'extrapolated',signed


def load_eye_samples(recording,eye_run):
    """Return 2D rows with the eye index, after checking they describe this recording."""
    with (eye_run/'samples.csv').open(newline='') as f:eye=list(csv.DictReader(f))
    eyes=read_index(recording/'eye-frames.csv')
    if len(eye)!=len(eyes) or [int(r['frame']) for r in eye]!=[r.frame for r in eyes]:
        raise ValueError('Eye sample IDs do not match recording')
    metadata=json.loads((eye_run/'metadata.json').read_text(encoding='utf8'))
    if digest(recording/'eye.mjpeg')!=metadata['video_sha256'] or digest(recording/'eye-frames.csv')!=metadata['index_sha256']:
        raise ValueError('Eye detection was computed for another recording')
    return eye,eyes


def map_eye_samples(model,hull,eye,path,candidates=()):
    """Write the mapping status of every original eye sample; nothing is interpolated.

    ``candidates`` are the other models considered when the mapping was chosen. Their largest
    pairwise disagreement, ``model_spread_px``, flags samples whose position depends on the model
    choice; it is a sensitivity indicator, not an accuracy estimate.
    """
    mapped=[];counts=Counter()
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=GAZE_FIELDS);writer.writeheader()
        for row in eye:
            point,status,distance=map_sample(model,row,hull);spread=''
            if candidates and row['status_2d']=='valid':
                pupil=np.asarray([float(row['pupil_x_px']),float(row['pupil_y_px'])])
                if np.isfinite(pupil).all():
                    estimates=[predict(m,[pupil])[0]*np.asarray(m['output_scale']) for m in (model,*candidates)]
                    spread=float(max(np.linalg.norm(a-b) for a in estimates for b in estimates))
            value={'eye_frame':int(row['frame']),'host_batch_us':int(row['host_batch_us']),'timestamp_s':float(row['timestamp_s']),
                   'status_2d':row['status_2d'],'mapping_status':status,'x_scene_px':point[0] if point is not None else '',
                   'y_scene_px':point[1] if point is not None else '', 'support_signed_distance_eye_px':distance if distance is not None else '',
                   'model_spread_px':spread}
            writer.writerow(value);mapped.append(value);counts[status]+=1
    return mapped,counts


def candidate_models(mapping_path):
    """Models fitted on the same calibration points as ``mapping_path``; empty when none were saved."""
    path=mapping_path.parent/'candidate_models.json'
    return list(json.loads(path.read_text(encoding='utf8')).values()) if path.exists() else []


def calibration_context(mapping_path,recording):
    """Describe where a mapping came from using only the report saved beside it."""
    report_path=mapping_path.parent/'report.json'
    report=json.loads(report_path.read_text(encoding='utf8')) if report_path.exists() else {}
    unseen=report.get('independent_unseen_target_center_errors') or {}
    return {'report_found':bool(report),
            'same_recording_as_calibration':any(Path(p).parent.name==recording.name for p in report.get('sources',{})),
            'fit_points':report.get('fit_points'),'excluded_unstable_fit_targets':report.get('excluded_unstable_fit_targets'),
            'unseen_target_center_error_px':{k:unseen.get(k) for k in ('samples','median_px','max_px')} if unseen else None,
            'accuracy_on_applied_frames':'unknown; these frames are not measured against any target'}


def render(recording,eye,eyes,scenes,mapped,model,output,*,video,title,legend,footer,targets=None,segments=None,start_s=None,end_s=None,trail=0,progress=None,chinese=False):
    """Encode a constant-frame-rate preview; each output frame names the nearest original samples.

    ``targets`` (one row per scene frame) and ``segments`` only add the detected target cross
    and the calibration role label. ``trail`` draws earlier estimates as a fading line; it is a
    display of past samples, never a smoothed or predicted position. The scene fills the top of
    each output frame unobstructed; the eye inset and captions occupy a band below it.
    ``title``, ``legend`` and ``footer`` are the caller's, in its language; ``chinese`` draws them
    with the caption font of the other videos and names the segment and the status in Chinese,
    the way the console's 标定验证叠加视频 does. Without it the English diagnostic overlays come
    out as they always did.
    """
    origin=scenes[0].host_batch_us
    selected=[s for s in scenes if (start_s is None or s.host_batch_us>=origin+start_s*1e6) and (end_s is None or s.host_batch_us<=origin+end_s*1e6)]
    if len(selected)<2:raise ValueError('Time range selects fewer than two scene frames')
    scene_times=[s.host_batch_us for s in scenes];eye_times=[int(r['host_batch_us']) for r in eye]
    eye_lookup={r.frame:r for r in eyes}
    preview_scale=np.array([WIDTH,SCENE_HEIGHT])/np.asarray(model['output_scale'])
    count=int((selected[-1].host_batch_us-selected[0].host_batch_us)/1e6*FPS)+1
    previews=sorted({min(count-1,int(count*fraction)) for fraction in (.2,.5,.7,.9)})
    writer=cv2.VideoWriter(str(output/video),cv2.VideoWriter_fourcc(*'mp4v'),FPS,(WIDTH,HEIGHT))
    if not writer.isOpened():raise RuntimeError('Cannot encode overlay')
    counts=Counter();previous=None;last=None;cached=None;decoded=set();history=[]
    try:
        with (recording/'environment.mjpeg').open('rb') as sf,(recording/'eye.mjpeg').open('rb') as ef,(output/'scene_associations.csv').open('w',newline='',encoding='utf8') as f:
            table=csv.DictWriter(f,fieldnames=ASSOCIATION_FIELDS);table.writeheader()
            for i in range(count):
                time=selected[0].host_batch_us+int(i/FPS*1e6);scene=scenes[nearest_index(scene_times,time)]
                j=nearest_index(eye_times,scene.host_batch_us);row=eye[j];value=mapped[j]
                delta=scene.host_batch_us-eye_times[j];status=value['mapping_status']
                if abs(delta)>20000:status='time_uncertain'
                if last!=scene.frame:
                    image=cv2.imdecode(np.frombuffer(read_jpeg(sf,scene),np.uint8),1)
                    if image is None:raise ValueError(f'Cannot decode scene {scene.frame}')
                    if (image.shape[1],image.shape[0])!=tuple(model['output_scale']):raise ValueError('Scene resolution differs from calibration')
                    cached=cv2.resize(image,(WIDTH,SCENE_HEIGHT));last=scene.frame;decoded.add(scene.frame)
                # The scene is shown unobstructed; every marker is drawn before the text band exists.
                image=cached.copy()
                segment=next((s for s in segments or [] if s['start_host_us']<=scene.host_batch_us<=s['end_host_us']),None)
                t=targets[scene.frame-1] if targets is not None else None
                # Roles describe calibration phases; frames with nothing to calibrate against in
                # view (no screen, no marker) get no label.
                in_view=t is None or bool(t.get('in_view',t.get('screen_found',True)))
                role=(segment['role'] if segment else 'instruction_or_transition') if segments is not None and in_view else ''
                target_id=segment['target_id'] if segment else ''
                color=(0,230,255) if status=='mapped_in_support' else (0,140,255)
                if status in DRAWN:
                    xy=tuple(np.round(np.array([value['x_scene_px'],value['y_scene_px']])*preview_scale).astype(int))
                    for k in range(1,len(history)):
                        fade=(k+1)/len(history);cv2.line(image,history[k-1],history[k],tuple(int(c*fade) for c in color),1,cv2.LINE_AA)
                    if status=='extrapolated':
                        for start in range(0,360,60):cv2.ellipse(image,xy,(17,17),0,start,start+35,(0,0,0),5,cv2.LINE_AA);cv2.ellipse(image,xy,(17,17),0,start,start+35,color,2,cv2.LINE_AA)
                    else:
                        cv2.circle(image,xy,17,(0,0,0),5,cv2.LINE_AA);cv2.circle(image,xy,17,color,2,cv2.LINE_AA)
                    cv2.circle(image,xy,3,color,-1,cv2.LINE_AA)
                history=(history+[xy])[-trail:] if trail and status in DRAWN else []
                if t is not None and t.get('target_valid'):
                    xy=tuple(np.round(np.array(t['target_scene'])*preview_scale).astype(int));cv2.drawMarker(image,xy,(255,255,0),cv2.MARKER_CROSS,25,2,cv2.LINE_AA)
                frame=np.full((HEIGHT,WIDTH,3),(18,18,18),np.uint8);frame[:SCENE_HEIGHT]=image
                rec=eye_lookup[int(row['frame'])];gray=cv2.imdecode(np.frombuffer(read_jpeg(ef,rec),np.uint8),0)
                if gray is None:raise ValueError(f'Cannot decode eye {rec.frame}')
                inset=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
                if row['status_2d']=='valid':cv2.ellipse(inset,tuple(round(float(row[k])) for k in ('pupil_x_px','pupil_y_px')),tuple(round(float(row[k])/2) for k in ('ellipse_axis0_px','ellipse_axis1_px')),float(row['ellipse_angle_deg']),0,360,(0,255,80),1,cv2.LINE_AA)
                frame[SCENE_HEIGHT+2:SCENE_HEIGHT+2+INSET[1],0:INSET[0]]=cv2.resize(inset,INSET)
                if chinese:
                    c=Captions(frame)
                    c.text(title,(TEXT_X,SCENE_HEIGHT+8),19,bold=True)
                    c.text(legend,(TEXT_X,SCENE_HEIGHT+34),17,(0,230,255))
                    c.text(status_line_zh(i,status,delta,role,target_id),(TEXT_X,SCENE_HEIGHT+60),17,color)
                    if footer:c.text(footer,(TEXT_X,SCENE_HEIGHT+88),15,(220,220,220))
                    c.close()
                else:
                    cv2.putText(frame,title,(TEXT_X,SCENE_HEIGHT+26),0,.65,(240,240,240),1,cv2.LINE_AA)
                    cv2.putText(frame,legend,(TEXT_X,SCENE_HEIGHT+50),0,.62,(0,230,255),1,cv2.LINE_AA)
                    cv2.putText(frame,status_line(i,status,delta,role,target_id),(TEXT_X,SCENE_HEIGHT+76),0,.6,color,1,cv2.LINE_AA)
                    cv2.putText(frame,footer,(TEXT_X,SCENE_HEIGHT+102),0,.55,(220,220,220),1,cv2.LINE_AA)
                writer.write(frame);counts[status]+=1
                if progress and (i % 30 == 0 or i+1 == count):progress(i+1,count)
                table.writerow(dict(zip(ASSOCIATION_FIELDS,[i+1,i/FPS,scene.frame,scene.host_batch_us,(scene.host_batch_us-origin)/1e6,row['frame'],row['host_batch_us'],delta,status,
                                         value['x_scene_px'],value['y_scene_px'],value['support_signed_distance_eye_px'],role,target_id,
                                         t['target_scene'][0] if t is not None and t.get('target_valid') else '',t['target_scene'][1] if t is not None and t.get('target_valid') else '',scene.frame==previous])))
                if i in previews:write_image(output/f'preview_{i//int(FPS):02d}s.jpg',frame)
                previous=scene.frame
            # Selected scene inputs are all decoded once, even those the fixed rate skipped.
            for scene in selected:
                if scene.frame not in decoded:
                    image=cv2.imdecode(np.frombuffer(read_jpeg(sf,scene),np.uint8),1)
                    if image is None:raise ValueError(f'Cannot decode omitted scene {scene.frame}')
                    decoded.add(scene.frame)
    finally:writer.release()
    return {'input_scene_frames':len(scenes),'range_seconds':[start_s,end_s],'decoded_scene_inputs':len(decoded),
            'output_frames':count,'duration_seconds':count/FPS,'preview_status_counts':dict(counts),
            'first_scene_frame':selected[0].frame,'last_scene_frame':selected[-1].frame}


def run(root,recording,eye_run,mapping_path,output,*,start_s=None,end_s=None,targets_path=None,video='transferred_calibration_overlay.mp4',trail=0):
    output.mkdir(parents=True,exist_ok=False)
    model=json.loads(mapping_path.read_text(encoding='utf8'))
    correspondences=json.loads((mapping_path.parent/'correspondences.json').read_text(encoding='utf8'))
    hull=support_hull(model,correspondences)
    eye,eyes=load_eye_samples(recording,eye_run)
    scenes=read_index(recording/'environment-frames.csv')
    candidates=candidate_models(mapping_path)
    mapped,eye_counts=map_eye_samples(model,hull,eye,output/'gaze_samples.csv',candidates)
    context=calibration_context(mapping_path,recording)
    targets=None
    if targets_path:
        targets=[json.loads(line) for line in targets_path.open(encoding='utf8')]
        if len(targets)!=len(scenes):raise ValueError('Target recovery does not match the scene index')
    audit={'eye':audit_index(eyes,recording/'eye.mjpeg'),'scene':audit_index(scenes,recording/'environment.mjpeg')}
    dump_json(output/'input_audit.json',audit)
    settings={'recording':str(recording),'eye_detection_run':str(eye_run),'mapping_source':str(mapping_path),
              'mapping_sha256':digest(mapping_path),'mapping_kind':model['kind'],'fit_target_ids':model['fit_target_ids'],
              'calibration_context':context,
              'geometry_limit':'2D mapping at approximate calibration distance; different scene depths may introduce parallax',
              'support_hull_eye_pixels':hull.tolist(),'support_note':'convex hull of actual used calibration pupil medians; in-support is not proof of accuracy',
              'output_scale_native_px':model['output_scale'],'output_preview_px':[WIDTH,HEIGHT],'fps':FPS,
              'time_range_seconds':[start_s,end_s],'time_range_note':'relative to the first scene frame; None means the recording start or end',
              'time_basis':'nearest original eye sample by shared host receipt time; max 20ms; not exposure sync',
              'smoothing':'none','trail_frames':trail,'trail_note':'past estimates drawn as a line; display only' if trail else None,
              'extrapolated_display':'orange dashed ring, explicit extrapolated label',
              'model_spread_note':'largest pairwise distance between the selected model and the other candidates fitted on the same points; sensitivity only, not accuracy' if candidates else None,
              'source_hashes':{str(p):digest(p) for p in [recording/'eye.mjpeg',recording/'eye-frames.csv',recording/'environment.mjpeg',recording/'environment-frames.csv',eye_run/'samples.csv',mapping_path]},
              'source_code_sha256':digest(Path(__file__))}
    dump_json(output/'settings.json',settings)
    title=('CALIBRATION FROM THIS RECORDING | APPLIED SEGMENT NOT INDEPENDENTLY VALIDATED' if context['same_recording_as_calibration']
           else 'TRANSFERRED CALIBRATION | NEW VIDEO NOT INDEPENDENTLY VALIDATED')
    legend='Yellow: within calibration support | Orange dashed: extrapolation'+(' | Thin line: recent estimates' if trail else '')
    footer=(f"{context['fit_points']}-point {model['kind']} fit. " if context['fit_points'] else '')+'Depth/head changes may cause bias.'
    summary=render(recording,eye,eyes,scenes,mapped,model,output,video=video,title=title,legend=legend,footer=footer,
                   targets=targets,start_s=start_s,end_s=end_s,trail=trail)
    summary.update({'input_eye_frames':len(eye),'eye_mapping_status_counts':dict(eye_counts),
                    'accuracy_on_applied_frames':'unknown; mapped frames are not measured against any target'})
    dump_json(output/'summary.json',summary)
    print(json.dumps({'output':str(output),'eye_status':dict(eye_counts),'preview_status':summary['preview_status_counts'],'frames':summary['output_frames']},indent=2))


def render_validation(recording,eye_run,mapping_path,recovery,method,output):
    """Use this recording's fitted mapping and observed target positions, without fitting again."""
    model=json.loads(mapping_path.read_text(encoding='utf8'))
    correspondence=json.loads((mapping_path.parent/'correspondences.json').read_text(encoding='utf8'))
    scenes=read_index(recording/'environment-frames.csv')
    if method=='slides':
        from .calibration import load_scene_targets
        targets=load_scene_targets(recovery,scenes)
        segments=correspondence
    else:
        from .marker_calibration import load_markers,overlay_targets
        markers,_=load_markers(recovery,scenes)
        targets,segments=overlay_targets(markers,correspondence)
    if not any(t['target_valid'] for t in targets):
        raise ValueError('这段录像没有检出有效的标定目标。')
    eye,eyes=load_eye_samples(recording,eye_run)
    hull=support_hull(model,correspondence)
    output.mkdir(parents=True,exist_ok=False)
    mapped,_=map_eye_samples(model,hull,eye,output/'gaze_samples.csv')
    summary=render(recording,eye,eyes,scenes,mapped,model,output,video='calibrated_scene_overlay.mp4',
                   targets=targets,segments=segments,title='标定验证 ｜ 黄色：注视估计 ｜ 青色：标定目标',
                   legend='橙色虚线圈：估计点落在拟合点的范围之外',
                   footer=f"{len(model['fit_target_ids'])} 点{KIND_ZH.get(model['kind'],model['kind'])}拟合。时间差是场景帧和所用眼帧到达主机的时间之差，不是曝光同步。",
                   progress=lambda done,total:print(f'progress validation {done} {total}',flush=True),chinese=True)
    if not any(summary['preview_status_counts'].get(status) for status in DRAWN):
        raise ValueError('场景画面没有匹配到可绘制的注视估计。')
    summary['size_px']=[WIDTH,HEIGHT]
    dump_json(output/'overlay_summary.json',summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording',required=True)
    parser.add_argument('--eye-results',required=True)
    parser.add_argument('--mapping',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--start',type=float,help='seconds after the first scene frame; default: recording start')
    parser.add_argument('--end',type=float,help='seconds after the first scene frame; default: recording end')
    parser.add_argument('--targets',help='scene_targets.jsonl of the same recording; draws detected targets')
    parser.add_argument('--video',default='transferred_calibration_overlay.mp4')
    parser.add_argument('--trail',type=int,default=0,help='past output frames drawn as a fading line; display only')
    parser.add_argument('--validation-method',choices=('slides','card'),help='render observed targets from a fitted calibration')
    parser.add_argument('--recovery',help='target detection directory for the same recording')
    args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    if args.validation_method:
        if not args.recovery:parser.error('--validation-method requires --recovery')
        render_validation(root/args.recording,root/args.eye_results,root/args.mapping,root/args.recovery,
                          args.validation_method,root/args.output)
        return
    run(root,root/args.recording,root/args.eye_results,root/args.mapping,root/args.output,start_s=args.start,end_s=args.end,
        targets_path=root/args.targets if args.targets else None,video=args.video,trail=args.trail)


if __name__=='__main__':main()
