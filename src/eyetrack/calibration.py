"""Fit and validate a recording-specific 2D mapping from visually recovered targets."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .apply_calibration import load_eye_samples,map_eye_samples,render,support_hull
from .cli import digest,dump_json
from .mapping import RIDGE_CANDIDATES,fit_model,predict,select_model
from .recording import read_index,read_jpeg
from .scene_demo import nearest_index


def robust_keep(points):
    points=np.asarray(points,float)
    center=np.median(points,axis=0)
    mad=np.median(np.abs(points-center),axis=0)
    # At least two native eye pixels; prevent zero-MAD rejection of real jitter.
    threshold=np.maximum(3.5*1.4826*mad,2.)
    return np.all(np.abs(points-center)<=threshold,axis=1)


def attach_roles(segments,manifest):
    expected=[r for r in manifest['slides'] if r['kind']=='target' and r['role']!='prepare_not_fit']
    segments=[s for s in segments if s['duration_s']>=.8]
    if len(segments)!=len(expected):
        raise ValueError(f'Target plateau count {len(segments)} does not match expected {len(expected)}; inspect target_segments.jpg before assigning roles')
    out=[]
    for seg,target in zip(segments,expected):
        distance=np.linalg.norm(np.array(seg['target_norm'])-[target['x_norm'],target['y_norm']])
        if distance>.045:
            raise ValueError(f"Segment {seg['segment']} does not match slide {target['slide']}: distance={distance}")
        row=dict(seg,role=target['role'],target_id=target['target_id'],slide=target['slide'],expected_norm=[target['x_norm'],target['y_norm']],position_disagreement=float(distance))
        # The first preparation target and the first C5 share a position with no visible switch.
        # Only the end of that plateau is used for C5; transition time is not invented.
        duration=min(seg['duration_s'],float(target['duration_s']))
        if duration<2:
            # A short hold, as in the recording of a live screen calibration (1.2 s): the eye has arrived 0.4 s
            # after the plateau began, and the last 0.1 s may already show the move to the next target.
            row['window_start_us']=int(seg['start_host_us']+.4e6);row['window_end_us']=int(seg['end_host_us']-.1e6)
            row['window_rule']='short dwell: from 0.4 s after the start to 0.1 s before the end'
        else:
            row['window_start_us']=int(seg['end_host_us']-duration*1e6+max(.75,duration*.4)*1e6)
            row['window_end_us']=int(seg['end_host_us']-.25e6)
            row['window_rule']='last target-duration seconds of plateau; discard initial max(0.75s,40%) and final 0.25s'
        out.append(row)
    return out


def summarize_errors(errors):
    e=np.asarray(errors,float)
    return {'samples':len(e),'median_px':float(np.median(e)),'p95_px':float(np.percentile(e,95)),
            'mean_px':float(np.mean(e)),'rms_px':float(np.sqrt(np.mean(e*e))),'max_px':float(np.max(e))} if len(e) else {'samples':0}


def with_output_frame(model,scale):
    """Record that a fitted model predicts native scene pixels divided by ``scale``."""
    model['output_coordinate_system']=f'native distorted scene pixels divided by {scale.astype(int).tolist()}'
    model['output_scale']=scale.tolist()
    return model


SCOPE='this wearer, this wearing session, approximate calibration distance; not physical 3D gaze'


def source_label(path,root):
    """Path relative to the project root when it lies inside it, the absolute path otherwise."""
    try:return str(Path(path).relative_to(root))
    except ValueError:return str(path)


def fit_and_evaluate(correspondence,window_rows,scale,scope=SCOPE):
    """Fit the mapping on the stable fit targets and score every target under it.

    Shared by the slide calibration of a recording and the live screen calibration. ``correspondence`` holds
    one row per target (``role``, ``target_id``, ``usable``, ``stability_warning``, ``eye_median``,
    ``target_scene_median``); ``window_rows`` the individual eye samples of each window with the target
    position they were paired with (``segment``, ``eye_x``, ``eye_y``, ``target_x``, ``target_y``). Nothing is
    written: the caller saves the model, the selection report, the candidate models and the evaluations.
    """
    if any(not r['usable'] for r in correspondence if r['role']=='fit'):
        raise ValueError('Missing usable calibration target; inspect correspondences.json')
    excluded_fit=[r for r in correspondence if r['role']=='fit' and r.get('stability_warning')]
    fit=[r for r in correspondence if r['role']=='fit' and not r.get('stability_warning')]
    if len(fit)<6:
        raise ValueError('Too few stable calibration points; report needs new calibration recording')
    x=np.array([r['eye_median'] for r in fit]);target=np.array([r['target_scene_median'] for r in fit])
    model,selection=select_model(x,target/scale)
    model=with_output_frame(model,scale)
    model['fit_target_ids']=[r['target_id'] for r in fit]
    model['excluded_fit_target_ids']=[r['target_id'] for r in excluded_fit]
    model['scope']=scope
    # Every candidate considered above, kept so later applications can flag model-dependent samples.
    candidates={'affine':fit_model(x,target/scale,'affine',0.0)}
    candidates.update({f'quadratic_r{ridge}':fit_model(x,target/scale,'quadratic',ridge) for ridge in RIDGE_CANDIDATES})
    candidates={name:with_output_frame(candidate,scale) for name,candidate in candidates.items()}
    evaluations=[]
    for r in correspondence:
        samples=[w for w in window_rows if w['segment']==r['segment']]
        if not samples:continue
        predicted=predict(model,[[w['eye_x'],w['eye_y']] for w in samples])*scale
        truth=np.array([[w['target_x'],w['target_y']] for w in samples])
        error=np.linalg.norm(predicted-truth,axis=1)
        median_prediction=predict(model,[r['eye_median']])[0]*scale
        median_error=float(np.linalg.norm(median_prediction-np.array(r['target_scene_median'])))
        evaluations.append({'segment':r['segment'],'role':r['role'],'target_id':r['target_id'],'used_for_fit':r['target_id'] in model['fit_target_ids'] and r['role']=='fit',**summarize_errors(error),
                            'predicted_center':median_prediction.tolist(),'target_center':r['target_scene_median'],'center_error_px':median_error})
    return model,selection,candidates,evaluations


def cross_validated_errors(correspondence,model):
    """Error of each fitted target under the same kind of model refitted without it, in scene pixels."""
    from .mapping import leave_one_out
    fit=[r for r in correspondence if r['role']=='fit' and r['target_id'] in model['fit_target_ids']]
    x=np.array([r['eye_median'] for r in fit]);scale=np.asarray(model['output_scale']);out={}
    for r,refit in zip(fit,leave_one_out(model,x,np.array([r['target_scene_median'] for r in fit])/scale)):
        if 'model' not in refit:continue
        point=predict(refit['model'],[r['eye_median']])[0]*scale
        out[r['target_id']]=float(np.linalg.norm(point-np.array(r['target_scene_median'])))
    return out


def accuracy_summary(correspondence,evaluations,model):
    """The three figures of a slide calibration in Chinese, for the console and the report: fitted points,
    leave-one-out cross-validation and held-out targets, all centre errors in scene pixels."""
    loo=cross_validated_errors(correspondence,model)
    used=[e for e in evaluations if e['role']=='fit' and e['target_id'] in model['fit_target_ids']]
    held=[e for e in evaluations if e['role']=='validation_unseen']
    width,height=model['output_scale'];points=[r['target_scene_median'] for r in correspondence if r['role']=='fit' and r['target_id'] in model['fit_target_ids']]
    return {'fit_points':len(used),'model_kind':model['kind'],'excluded_unstable_fit_targets':model.get('excluded_fit_target_ids',[]),
            'in_sample':summarize_errors([e['center_error_px'] for e in used]),
            'cross_validated':summarize_errors([loo.get(e['target_id']) for e in used if e['target_id'] in loo]),
            'cross_validated_by_target':{k:round(v,1) for k,v in loo.items()},
            'held_out':summarize_errors([e['center_error_px'] for e in held]),
            'coverage':[round((max(p[0] for p in points)-min(p[0] for p in points))/width,3),round((max(p[1] for p in points)-min(p[1] for p in points))/height,3)],
            'rows':[{'target_id':e['target_id'],'role':e['role'],'used_for_fit':bool(e['used_for_fit']),'center_error_px':round(e['center_error_px'],1)} for e in evaluations if e['role'] in ('fit','validation_unseen')],
            'units':'native scene pixels; centre errors are medians over targets unless stated','unseen_targets':len(held)}


def scene_scale(recording):
    """Width and height of the scene pictures of a recording, read from its first frame."""
    first=read_index(recording/'environment-frames.csv')[0]
    with (recording/'environment.mjpeg').open('rb') as stream:image=cv2.imdecode(np.frombuffer(read_jpeg(stream,first),np.uint8),cv2.IMREAD_GRAYSCALE)
    if image is None:raise ValueError('Cannot decode the first scene frame')
    return np.array([float(image.shape[1]),float(image.shape[0])])


def load_scene_targets(recovery,scenes):
    with (recovery/'scene_targets.jsonl').open(encoding='utf8') as stream:
        targets=[json.loads(line) for line in stream]
    if [(t['frame'],t['host_batch_us']) for t in targets]!=[(r.frame,r.host_batch_us) for r in scenes]:
        raise ValueError('屏幕目标检测结果与场景帧索引不一致。')
    return targets


def run(root,recording,eye_run,recovery,manifest_path,output,overlay=True):
    output.mkdir(parents=True,exist_ok=False)
    scale=scene_scale(recording)
    eye,eyes=load_eye_samples(recording,eye_run)
    segs=json.loads((recovery/'segments.json').read_text(encoding='utf8'))
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    segments=attach_roles(segs,manifest)
    scene_records=read_index(recording/'environment-frames.csv')
    targets=load_scene_targets(recovery,scene_records)
    scene_times=[r.host_batch_us for r in scene_records]
    eye_times=[int(r['host_batch_us']) for r in eye]
    correspondence=[];window_rows=[]
    for s in segments:
        candidates=[r for r in eye if s['window_start_us']<=int(r['host_batch_us'])<=s['window_end_us']]
        valid=[r for r in candidates if r['status_2d']=='valid']
        if not valid:
            correspondence.append(dict(s,usable=False,total_window_frames=len(candidates),valid_frames=0));continue
        points=np.array([[float(r['pupil_x_px']),float(r['pupil_y_px'])] for r in valid])
        keep=robust_keep(points);selected=[r for r,k in zip(valid,keep) if k]
        actual=[r for r in targets if s['window_start_us']<=r['host_batch_us']<=s['window_end_us'] and r['target_valid']]
        usable=len(selected)>=30 and len(actual)>=12
        spread=float(np.linalg.norm(np.percentile(points[keep],95,axis=0)-np.percentile(points[keep],5,axis=0)))
        row=dict(s,usable=usable,total_window_frames=len(candidates),valid_frames=len(valid),kept_frames=len(selected),scene_target_frames=len(actual),
                 eye_median=np.median(points[keep],axis=0).tolist(),eye_p05=np.percentile(points[keep],5,axis=0).tolist(),eye_p95=np.percentile(points[keep],95,axis=0).tolist(),
                 eye_spread_p05_p95_px=spread,stability_warning=spread>5,
                 target_scene_median=np.median([r['target_scene'] for r in actual],axis=0).tolist() if actual else None)
        correspondence.append(row)
        for r in selected:
            scene=targets[nearest_index(scene_times,int(r['host_batch_us']))]
            if scene['target_valid'] and abs(scene['host_batch_us']-int(r['host_batch_us']))<=20000:
                window_rows.append({'eye_frame':int(r['frame']),'target_id':s['target_id'],'role':s['role'],'segment':s['segment'],
                                    'eye_x':float(r['pupil_x_px']),'eye_y':float(r['pupil_y_px']),
                                    'target_x':scene['target_scene'][0],'target_y':scene['target_scene'][1]})
    dump_json(output/'correspondences.json',correspondence)
    model,selection,candidates,evaluations=fit_and_evaluate(correspondence,window_rows,scale)
    dump_json(output/'mapping.json',model);dump_json(output/'model_selection.json',selection);dump_json(output/'candidate_models.json',candidates)
    dump_json(output/'target_evaluation.json',evaluations)
    unseen=[r['center_error_px'] for r in evaluations if r['role']=='validation_unseen']
    fit_errors=[r['center_error_px'] for r in evaluations if r['role']=='fit' and r['target_id'] in model['fit_target_ids']]
    fit=model['fit_target_ids'];excluded_fit=model['excluded_fit_target_ids']
    report={'recording':recording.name,'eye_frames':len(eye),'scene_frames':len(targets),
            'fit_points':len(fit),'model_kind':model['kind'],'fit_target_center_errors':dict(summarize_errors(fit_errors), in_sample=True),
            'quality_status':'provisional_demo' if excluded_fit else 'requires_independent_validation',
            'excluded_unstable_fit_targets':excluded_fit,
            'stability_threshold_note':'5 eye-pixel p05-p95 diagonal is a heuristic warning, not validated accuracy',
            'independent_unseen_target_center_errors':summarize_errors(unseen),
            'validation_not_used_for_fitting_or_model_choice':True,
            'timing':'host reception timestamps, not exposure sync; stable dwell windows only',
            'units':f'native {int(scale[0])}x{int(scale[1])} scene pixels; no unsupported degree conversion',
            'scene_target_detection':'four-corner refinement plus target template; observed plateaus matched by position and order',
            'sources':{source_label(p,root):digest(p) for p in [recording/'eye.mjpeg',recording/'environment.mjpeg',eye_run/'samples.csv',manifest_path]},
            'mapping_source_sha256':digest(Path(__file__).with_name('mapping.py')),
            'pipeline_source_sha256':{p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('apply_calibration.py'))}}
    dump_json(output/'report.json',report)
    plot_evaluation(evaluations,output,tuple(scale))
    summary=accuracy_summary(correspondence,evaluations,model)
    dump_json(output/'accuracy_zh.json',summary)
    (output/'准确度报告.md').write_text(accuracy_markdown(summary,f'幻灯片标定，录像 {recording.name}',tuple(model['output_scale'])),encoding='utf8')
    if not overlay:return model
    hull=support_hull(model,correspondence)
    mapped,eye_counts=map_eye_samples(model,hull,eye,output/'gaze_samples.csv',list(candidates.values()))
    rendered=render(recording,eye,eyes,scene_records,mapped,model,output,video='calibrated_scene_overlay.mp4',targets=targets,segments=segments,
                    title='CALIBRATED DEMO (PROVISIONAL) | YELLOW: estimate | CYAN: target',
                    legend='Orange dashed: outside the support of the fitted points',
                    footer=f"{len(fit)}-point {model['kind']} fit. Head/distance changes may reduce accuracy.")
    dump_json(output/'overlay_summary.json',rendered)
    print(json.dumps(report,indent=2));print(output)
    return model


def accuracy_markdown(summary,title,scene_size=(1920,1080)):
    """``accuracy_summary`` as a short Chinese report: the three ways of scoring, every target, and the limits."""
    width,height=[int(v) for v in scene_size]
    def px(value):return '—' if value is None else f'{value:.1f}'
    def line(block):
        return (f"中位数 {px(block['median_px'])}，P95 {px(block['p95_px'])}，最大 {px(block['max_px'])}" if block.get('samples') else '没有可用的目标。')+f"（{block.get('samples',0)} 个）"
    use={'fit':'拟合','validation_unseen':'独立检验','recheck_not_fit':'复测','prepare_not_fit':'准备'}
    lines=[f'# 屏幕标定准确度报告：{title}','',
           f'标定时佩戴者依次注视屏幕上的圆环目标，场景画面里检出的目标位置当作注视真值，映射估计点到它的距离记为偏差。'
           f'单位是场景相机原生像素（{width}×{height}），下文各口径都是每个目标中心偏差的汇总。','',
           '## 三种口径','',
           f"- **拟合点**（{summary['fit_points']} 个，参与拟合，模型见过这些数据，偏乐观）。{line(summary['in_sample'])}",
           f"- **留一交叉验证**（每个拟合点轮流拿出来，用其余点重新拟合后预测它）。{line(summary['cross_validated'])}",
           f"- **独立检验点**（{summary['unseen_targets']} 个，标定时走过、从未参与拟合的位置，最接近实际任务里的表现）。{line(summary['held_out'])}",
           f"- 模型：{'仿射' if summary['model_kind']=='affine' else '二阶'}；拟合点覆盖画面横向 {summary['coverage'][0]*100:.0f}%、纵向 {summary['coverage'][1]*100:.0f}% 的范围。",'',
           '有独立检验点时以它为准；没有时看留一交叉验证。','', '## 每个目标','',
           '| 目标 | 用途 | 留一交叉验证偏差 | 中心偏差 |','|---|---|---:|---:|']
    for r in summary['rows']:
        note='（不稳定，未参与拟合）' if r['role']=='fit' and not r['used_for_fit'] else ''
        cross=summary['cross_validated_by_target'].get(r['target_id'])
        lines.append(f"| {r['target_id']} | {use.get(r['role'],r['role'])}{note} | {px(cross)} | {px(r['center_error_px'])} |")
    lines+=['','## 这些数字的含义和限制','',
            '- 拟合点上的偏差偏乐观；留一交叉验证和独立检验点更接近“标定过的范围内、没直接用过的位置”的表现。',
            '- 这些数字只对标定时屏幕所在的距离有效。看更近或更远的物体会有额外偏差，大小取决于两路相机在眼镜上的安装位置，目前没有测量；超出标定覆盖范围的画面区域属于外推。',
            '- 这是二维映射在画面上的误差，不是三维视线方向的误差。眼镜挪动后需要重新标定。','']
    return '\n'.join(lines)


def plot_evaluation(evaluations,output,size=(1920,1080)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,6))
    for r in evaluations:
        t=np.array(r['target_center']);p=np.array(r['predicted_center'])
        color='tab:orange' if r.get('used_for_fit') else ('tab:blue' if r['role']=='validation_unseen' else 'gray')
        ax.scatter(*t,marker='+',s=100,color=color);ax.scatter(*p,marker='o',s=35,color=color)
        ax.plot([t[0],p[0]],[t[1],p[1]],color=color,lw=1)
        ax.text(t[0]+8,t[1],f"{r['target_id']} / {r['role']}",fontsize=7)
    ax.set_xlim(0,size[0]);ax.set_ylim(size[1],0);ax.set_aspect('equal')
    ax.set(title='Target (+) vs median mapped point (o): orange=fit, blue=unseen validation',xlabel='Scene x (native px)',ylabel='Scene y (native px)')
    fig.tight_layout();fig.savefig(output/'validation_plot.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording',required=True)
    parser.add_argument('--eye-results',required=True)
    parser.add_argument('--recovery',required=True,help='folder written by scripts/detect_recorded_targets.py')
    parser.add_argument('--manifest',default='calibration/mapping_calibration_short_20261205/target_manifest.json')
    parser.add_argument('--output',required=True)
    parser.add_argument('--no-overlay',action='store_true',help='skip the English diagnostic overlay video')
    args=parser.parse_args();root=Path(__file__).resolve().parents[2]
    run(root,root/args.recording,root/args.eye_results,root/args.recovery,root/args.manifest,root/args.output,overlay=not args.no_overlay)


if __name__=='__main__':main()
