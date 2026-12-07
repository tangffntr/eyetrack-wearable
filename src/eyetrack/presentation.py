"""Presentation previews with Chinese captions, rendered from results saved earlier.

One command writes three videos: the 2D pupil ellipse, the 3D eye model view laid out like the
diagnostic model preview, and the calibrated gaze drawn on the scene video as a smooth "gaze
bubble" in the style of a live gaze preview. Nothing is fitted here. The bubble is a display
filter: every sample keeps its own status in the data tables and the summary counts those
statuses, the bubble itself looks the same whatever the status, and it disappears when no
recent sample is valid.
"""
from __future__ import annotations
import argparse
import json
import math
import multiprocessing
import queue
import sys
import traceback
from bisect import bisect_right
from collections import Counter
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from .apply_calibration import (DRAWN,HEIGHT,INSET,SCENE_HEIGHT,TEXT_X,WIDTH,calibration_context,candidate_models,
                                load_eye_samples,map_eye_samples,support_hull)
from .cli import digest,dump_json
from .diagnostics import _number,_status
from .parallel import _end_with_parent,allow_pool,pipelined,worker_count
from .recording import read_index,read_jpeg,write_image
from .scene_demo import nearest_index
from .zh import Captions,shade

FPS=30.
WHITE=(235,235,235);MUTED=(165,165,165);GREEN=(60,230,80);ORANGE=(40,165,245);GREY=(150,150,150)
ELLIPSE=(0,255,80)
PUPIL_VIDEO='01_二维瞳孔椭圆.mp4';MODEL_VIDEO='02_三维眼模型.mp4';GAZE_VIDEO='03_场景注视叠加.mp4'
STATUS_ZH={'valid':'有效','low_confidence':'置信度低','implausible_axes':'椭圆轴长不合理','invalid_ellipse':'椭圆无效','nonfinite_detection':'数值无效',
           'center_out_of_frame':'中心出画','processing_error':'处理异常','not_processed':'未处理','model_estimate':'模型估计','warmup_estimate':'预热中',
           'post_gap_estimate':'间隙后首次估计','invalid_2d':'二维检测无效','invalid_model_geometry':'模型几何无效','nonfinite_model':'数值无效',
           'model_out_of_range':'超出模型范围','low_3d_detection_confidence':'三维检测置信度低','not_requested':'未请求'}
KIND_ZH={'affine':'仿射','quadratic':'二阶'}
# Settings of the live preview this look is taken from; lengths are pixels of a 1280-px-wide scene.
BUBBLE={'radius':72.,'follow_speed':12.,'trail_ms':200.,'glow':32.,'wobble':6.}
MAX_POINTS=14;HISTORY_STEP_S=.014;SUBSTEP_S=1/240
PROGRESS_EVERY=30       # frames between two progress reports
TOGETHER=4              # processes from which on the three videos are made at the same time, one process each
KINDS={'ValueError':ValueError,'RuntimeError':RuntimeError,'FileNotFoundError':FileNotFoundError,'OSError':OSError,'KeyError':KeyError}   # a failed video is raised again as what it was
FRESH_S=.05       # a valid sample at least this recent counts as current
HOLD_S=.15        # without one for this long the bubble has faded out
FADE_S=.2
HOLD_OPACITY=.5
# Rim and glow colour of the bubble in RGB: the same for every sample that can be drawn.
AMBER=(np.array([1.,.80,.45]),np.array([1.,.58,.20]))
INK=np.array([.005,.009,.015])


def zh_status(code):
    """Chinese name of a status code; less common codes keep the English in brackets."""
    if code in ('valid','model_estimate'):return STATUS_ZH[code]
    return f'{STATUS_ZH[code]}（{code}）' if code in STATUS_ZH else code


def cfr_rows(eye,fps=FPS):
    """Rows of the constant-frame-rate sampling the diagnostic previews use: the first frame, then
    one frame per 1/fps slot that has one. Gaps are not filled."""
    first=None;next_slot=0.;picked=[]
    for i,row in enumerate(eye):
        t=_number(row.get('timestamp_s'))
        if t is None:continue
        if first is None:first=t
        elapsed=t-first
        if elapsed+1e-9<next_slot:continue
        picked.append(i);next_slot=(math.floor(elapsed*fps+1e-9)+1)/fps
    return picked


def open_writer(path,size):
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),FPS,(int(size[0]),int(size[1])),True)
    if not writer.isOpened():
        writer.release();raise RuntimeError(f'Cannot encode {path}; this OpenCV build may not support the mp4v codec')
    return writer


def eye_gray(stream,rec):
    gray=cv2.imdecode(np.frombuffer(read_jpeg(stream,rec),np.uint8),0)
    if gray is None:raise ValueError(f'Cannot decode eye {rec.frame}')
    return gray


def pupil_video(recording,eye,eyes,output,video=PUPIL_VIDEO,scale=3,progress=None):
    """The eye image enlarged with the fitted ellipse. A rejected detection gets no ellipse."""
    picked=cfr_rows(eye);previews={min(len(picked)-1,int(len(picked)*f)) for f in (.2,.5,.7,.9)}
    writer=None;size=None;drawn=0
    try:
        with (recording/'eye.mjpeg').open('rb') as stream:
            for n,i in enumerate(picked):
                row=eye[i];gray=eye_gray(stream,eyes[i])
                if writer is None:
                    size=(gray.shape[1]*scale,gray.shape[0]*scale);writer=open_writer(output/video,size)
                image=cv2.cvtColor(cv2.resize(gray,size,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
                status=_status(row,'status_2d');valid=status=='valid'
                # Caption sizes are fixed pixels, so the dark bands behind them are too.
                shade(image,(0,0),(size[0],96),.55);shade(image,(0,size[1]-56),(size[0],size[1]),.55)
                c=Captions(image)
                c.text('二维瞳孔检测（2D）',(24,14),30,bold=True)
                if valid:
                    x,y,a0,a1,angle=(_number(row[k]) for k in ('pupil_x_px','pupil_y_px','ellipse_axis0_px','ellipse_axis1_px','ellipse_angle_deg'))
                    centre=(round(x*scale),round(y*scale))
                    cv2.ellipse(image,centre,(max(1,round(a0*scale/2)),max(1,round(a1*scale/2))),angle,0,360,ELLIPSE,3,cv2.LINE_AA)
                    cv2.circle(image,centre,4,ELLIPSE,-1,cv2.LINE_AA);drawn+=1
                    confidence=_number(row.get('confidence_2d'))
                    c.text(f'状态：有效 ｜ 置信度 {confidence:.2f} ｜ 瞳孔中心 ({x:.0f}, {y:.0f}) px' if confidence is not None
                           else f'状态：有效 ｜ 瞳孔中心 ({x:.0f}, {y:.0f}) px',(24,58),22,GREEN)
                else:
                    c.text(f'状态：{zh_status(status)} ｜ 本帧不绘制椭圆',(24,58),22,ORANGE)
                t=_number(row.get('timestamp_s'))
                c.text(f"帧 {row.get('frame')} ｜ t={t:.2f} s" if t is not None else f"帧 {row.get('frame')}",(24,size[1]-40),20,WHITE)
                c.close();writer.write(image)
                if progress and n%PROGRESS_EVERY==0:progress('pupil',n,len(picked))
                if n in previews:write_image(output/f'preview_pupil_{n//int(FPS):02d}s.jpg',image,92)
    finally:
        if writer:writer.release()
    if not size:raise ValueError('No eye frame could be sampled')
    return {'video':video,'output_frames':len(picked),'size_px':list(size),'frames_with_ellipse':drawn,
            'sampling':'constant 30 fps; one source frame per slot, gaps are not filled','time_basis':'host reception time, not exposure time'}


def model_frame(eye_image,row,width=1280):
    """One frame of the model view: enlarged eye crop and orthographic sphere/pupil panels.

    Only a ``model_estimate`` row with complete geometry shows the sphere, pupil disk and normal
    arrows. The arrows are local model directions, not gaze, and all lengths are model units.
    Returns the frame and whether the model was drawn.
    """
    s=width/960;W,H=round(960*s),round(540*s);line=max(1,round(s))
    panel=np.zeros((H,W,3),np.uint8)
    if eye_image.ndim==2:eye_image=cv2.cvtColor(eye_image,cv2.COLOR_GRAY2BGR)
    status=_status(row,'status_3d').lower();status2=_status(row,'status_2d')
    values={name:_number(row.get(name)) for name in ('sphere_x','sphere_y','sphere_z','sphere_radius','circle_center_x','circle_center_y','circle_center_z',
                                                       'pupil_radius_model','normal_x','normal_y','normal_z')}
    complete=all(v is not None for v in values.values())
    show=status=='model_estimate' and complete and values['sphere_radius']>0 and values['pupil_radius_model']>0
    color=(75,230,90) if show else (135,135,135)
    c=Captions(panel)
    c.text('三维眼模型预览',(18*s,28*s),16.5*s,WHITE,anchor='ls')
    eye_h,eye_w=eye_image.shape[:2];target=(round(440*s),round(330*s));x0,y0=round(18*s),round(86*s)
    panel[y0:y0+target[1],x0:x0+target[0]]=cv2.resize(eye_image,target,interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(panel,(x0,y0),(x0+target[0]-1,y0+target[1]-1),(90,90,90),line)
    c.text(f'眼部原图 {eye_w}×{eye_h} px ｜ 二维检测：{zh_status(status2)}',(x0,y0-12*s),11.5*s,WHITE,anchor='ls')
    detection=_number(row.get('confidence_3d'));internal=_number(row.get('model_confidence'))
    c.text('三维检测质量 '+(f'{detection:.3f}' if detection is not None else '无')+'  ｜  模型内部置信度 '+(f'{internal:.3f}' if internal is not None else '无'),
           (18*s,472*s),11.5*s,(205,205,205),anchor='ls')
    c.text(f'三维状态：{zh_status(status)}',(18*s,504*s),11.5*s,color,anchor='ls')
    t=_number(row.get('timestamp_s'))
    c.text(f"帧 {row.get('frame')} ｜ t={t:.2f} s" if t is not None else f"帧 {row.get('frame')}",(W-18*s,504*s),11.5*s,(205,205,205),anchor='rs')
    if not show:
        c.text('当前状态下没有可用的模型几何',(485*s,145*s),14*s,color,anchor='ls')
        c.text('不推断眼球球心或方向。',(485*s,178*s),11.5*s,color,anchor='ls')
        c.close();return panel,False

    center=np.array([values[f'sphere_{a}'] for a in 'xyz']);sphere_radius=values['sphere_radius']
    circle_center=np.array([values[f'circle_center_{a}'] for a in 'xyz']);pupil_radius=values['pupil_radius_model']
    normal=np.array([values[f'normal_{a}'] for a in 'xyz']);length=np.linalg.norm(normal)
    if length<=1e-12:
        c.text('模型几何不可用：法线为零',(485*s,145*s),11.5*s,(135,135,135),anchor='ls');c.close();return panel,False
    normal/=length
    # Orthographic panels share one model-unit scale. The pupil disk is drawn as the circle it is
    # in each plane, and the arrow starts at the pupil-circle centre.
    views=[('XY 视图：+X 向右，+Y 向下',580,(0,1,2)),('XZ 视图：图中 +Z 向上',820,(0,2,1))]
    scale=76./sphere_radius
    for title,cx,(ix,iy,iz) in views:
        cx=round(cx*s);cy=round(280*s);radius_px=max(2,round(sphere_radius*scale*s))
        c.text(title,(cx-98*s,78*s),10.5*s,(220,220,220),anchor='ls')
        cv2.ellipse(panel,(cx,cy),(radius_px,radius_px),0,0,360,(110,110,110),line,cv2.LINE_AA)
        for fraction in (-.65,-.32,.32,.65):
            ring_y=cy-round(fraction*radius_px);ring_rx=max(1,round(radius_px*math.sqrt(max(0.,1.-fraction*fraction))))
            cv2.ellipse(panel,(cx,ring_y),(ring_rx,max(1,round(radius_px*.13))),0,0,360,(75,75,75),line,cv2.LINE_AA)
        for fraction in (-.72,-.36,.36,.72):
            ring_rx=max(1,round(radius_px*abs(fraction)))
            cv2.ellipse(panel,(cx,cy),(ring_rx,radius_px),0,0,360,(75,75,75),line,cv2.LINE_AA)
        offset=circle_center-center
        disk_x=cx+round(offset[ix]*scale*s);sign=1 if iy==1 else -1;disk_y=cy+sign*round(offset[iy]*scale*s)
        reference=np.array([1.,0.,0.]) if abs(normal[0])<.9 else np.array([0.,1.,0.])
        tangent=np.cross(normal,reference);tangent/=np.linalg.norm(tangent);bitangent=np.cross(normal,tangent)
        angles=np.linspace(0,2*np.pi,65)
        disk=offset[:,None]+pupil_radius*(tangent[:,None]*np.cos(angles)+bitangent[:,None]*np.sin(angles))
        points=np.stack((cx+disk[ix]*scale*s,cy+sign*disk[iy]*scale*s),axis=1)
        cv2.polylines(panel,[np.round(points).astype(np.int32)],True,color,max(2,line),cv2.LINE_AA)
        cv2.circle(panel,(disk_x,disk_y),max(3,line+1),color,-1,cv2.LINE_AA)
        arrow=max(8,round(sphere_radius*.38*scale*s))
        cv2.arrowedLine(panel,(disk_x,disk_y),(disk_x+round(normal[ix]*arrow),disk_y+sign*round(normal[iy]*arrow)),color,max(2,line),cv2.LINE_AA,tipLength=.22)
        c.text(f'球半径 r={sphere_radius:.3g}（模型单位）',(cx-30*s,405*s),9.5*s,(190,190,190),anchor='ls')
        c.text(f'瞳孔半径 r={pupil_radius:.3g}（模型单位）',(cx-30*s,428*s),9.5*s,color,anchor='ls')
    c.text('线框为球面投影示意；箭头是局部法线，不是视线。',(478*s,490*s),10*s,(180,180,180),anchor='ls')
    c.close();return panel,True


def model_video(recording,eye,eyes,output,video=MODEL_VIDEO,width=1280,progress=None):
    picked=cfr_rows(eye);previews={min(len(picked)-1,int(len(picked)*f)) for f in (.2,.5,.7,.9)}
    writer=None;shown=0;size=None
    try:
        with (recording/'eye.mjpeg').open('rb') as stream:
            for n,i in enumerate(picked):
                panel,drawn=model_frame(eye_gray(stream,eyes[i]),eye[i],width)
                if writer is None:size=(panel.shape[1],panel.shape[0]);writer=open_writer(output/video,size)
                writer.write(panel);shown+=drawn
                if progress and n%PROGRESS_EVERY==0:progress('model',n,len(picked))
                if n in previews:write_image(output/f'preview_model_{n//int(FPS):02d}s.jpg',panel,92)
    finally:
        if writer:writer.release()
    if not size:raise ValueError('No eye frame could be sampled')
    return {'video':video,'output_frames':len(picked),'size_px':list(size),'frames_with_model_geometry':shown,
            'model_gate':'sphere drawn only for model_estimate; warmup and first frame after a gap are labelled but not drawn',
            'geometry':'assumed intrinsics; lengths in model units, not millimetres; arrows are local normals, not gaze'}


class GazeBubble:
    """Display filter that chases the estimates with a damped spring and keeps a short history,
    which stretches the bubble into a trail while it moves and vanishes when it rests."""

    def __init__(self,settings):
        self.s=settings;self.alive=False;self.xy=np.zeros(2);self.v=np.zeros(2);self.target=np.zeros(2)
        self.motion=0.;self.history=[];self.clock=0.;self._acc=0.

    def start(self,xy):
        self.alive=True;self.xy=np.array(xy,float);self.target=self.xy.copy();self.v[:]=0;self.motion=0.
        self.history=[(self.xy.copy(),0.)];self._acc=0.

    def chase(self,xy):self.target=np.array(xy,float)

    def advance(self,seconds):
        steps=max(1,math.ceil(seconds/SUBSTEP_S));dt=seconds/steps
        for _ in range(steps):self._step(dt)

    def _step(self,dt):
        delta=self.target-self.xy;distance=float(np.hypot(*delta))
        speed=self.s['follow_speed']*(1.32 if distance>180 else 1.14 if distance>80 else 1.)
        self.v+=(speed*speed*delta-2*speed*self.v)*dt;self.xy+=self.v*dt
        moving=float(np.clip((np.linalg.norm(self.v)-35)/420,0,1))
        self.motion+=(moving-self.motion)*(1-math.exp(-(12 if moving>self.motion else 7)*dt))
        self.clock+=dt;self._acc+=dt
        # Points that have only left the current spot take part; at rest the history collapses to one circle.
        self.history=[(p,age+dt) for p,age in self.history if age+dt<=self.s['trail_ms']/1000]
        if self._acc>=HISTORY_STEP_S or not self.history:
            self.history.insert(0,(self.xy.copy(),0.));self.history=self.history[:MAX_POINTS];self._acc=0.
        else:self.history[0]=(self.xy.copy(),0.)

    def trail(self):
        """Current point and trailing points with their weights, newest first."""
        out=[]
        for n,(p,age) in enumerate(self.history):
            if n==0:out.append((p,1.));continue
            progress=min(age/(self.s['trail_ms']/1000),1)
            presence=float(np.clip((np.linalg.norm(p-self.history[0][0])-2)/18,0,1))
            out.append((p,1.08*(1-progress)**.92*presence*math.sqrt(self.motion)))
        return out

    def copy(self):
        """The bubble as it is now, apart from it: what a frame is drawn from while the bubble itself moves on."""
        other=GazeBubble(self.s);other.alive=self.alive
        other.xy=self.xy.copy();other.v=self.v.copy();other.target=self.target.copy();other.motion=self.motion
        other.history=[(p.copy(),age) for p,age in self.history];other.clock=self.clock;other._acc=self._acc
        return other


def bubble_opacity(idle):
    """Opacity after ``idle`` seconds without a valid sample: dim while a blink lasts, then fade."""
    if idle<FRESH_S:return 1.
    if idle<=HOLD_S:return HOLD_OPACITY
    if idle<=HOLD_S+FADE_S:return HOLD_OPACITY*(1-(idle-HOLD_S)/FADE_S)
    return 0.


def draw_bubble(image,bubble,opacity,palette=AMBER,settings=BUBBLE):
    """Paint the bubble into the frame; only the pixels around its points are touched.

    The same field as the live preview: Gaussians around the current point and its short trail,
    a bright rim where the field crosses a contour, a dark translucent inside and a soft glow.
    """
    points=bubble.trail()
    if opacity<=0 or not points:return
    xs=[p[0] for p,w in points if w>1e-3];ys=[p[1] for p,w in points if w>1e-3]
    if not xs:return
    pad=settings['radius']*2.4+settings['glow']*1.8;h,w=image.shape[:2]
    x0=max(0,int(min(xs)-pad));x1=min(w,int(max(xs)+pad)+1);y0=max(0,int(min(ys)-pad));y1=min(h,int(max(ys)+pad)+1)
    if x1<=x0 or y1<=y0:return
    cool,mist=palette;glow=settings['glow']/28;t=bubble.clock
    columns=np.arange(x0,x1,dtype=np.float32)+.5;rows=np.arange(y0,y1,dtype=np.float32)+.5
    field=np.zeros((len(rows),len(columns)),np.float32)
    for n,(p,weight) in enumerate(points):
        if weight<=1e-3:continue
        radius=settings['radius']*.96*(1-.44*n/(MAX_POINTS-1))
        field+=weight*np.exp(-(rows-p[1])**2/(2*radius*radius))[:,None]*np.exp(-(columns-p[0])**2/(2*radius*radius))[None,:]
    theta=np.arctan2(rows[:,None]-points[0][0][1],columns[None,:]-points[0][0][0])
    organic=(np.sin(3*theta+.72*t)*.55+np.sin(5*theta-.43*t)*.3+np.sin((columns[None,:]+rows[:,None])*.012+.31*t)*.15)
    threshold=.6+organic*(settings['wobble']/100)*bubble.motion
    distance=np.abs(field-threshold)
    edge=np.exp(-(distance/.036)**2);near=np.exp(-distance/max(.055,glow*.012));far=np.exp(-distance/max(.1,glow*.026))
    inside=np.clip((field-(threshold-.2))/.22,0,1);inside=inside*inside*(3-2*inside)
    alpha=np.clip(edge*.96+near*.34+far*.09+inside*.48,0,.96)*opacity
    # The compositing, channel by channel on arrays that run forwards (with the palette turned round instead
    # of the image, NumPy keeps to its fast loops); the arithmetic is the same as on the whole frame at once.
    rim=np.clip(edge+near*.65,0,1)
    under=rim.astype(np.float64);over=(1-rim).astype(np.float64);solid=alpha.astype(np.float64);keep=1-alpha
    pale=(edge*1.25+near*.34).astype(np.float64);soft=(far*.1).astype(np.float64)
    region=image[y0:y1,x0:x1].astype(np.float32)/255
    result=np.empty(region.shape,np.uint8)
    # Rounding, not truncation: where the bubble adds nothing the frame must come back unchanged.
    for channel,(ink,tint,glow_colour) in enumerate(zip(INK[::-1],cool[::-1],mist[::-1])):
        tone=ink*over+(tint*pale+glow_colour*soft)*under
        result[...,channel]=np.rint(np.clip((tone*solid+region[...,channel]*keep)*255,0,255)).astype(np.uint8)
    image[y0:y1,x0:x1]=result


def bubble_caption(state,latest):
    """Line shown while the bubble is not tracking a current sample; nothing while it is.

    The support status of the estimate is deliberately not shown on the video. It stays in the
    data table and in the per-frame counts of the summary.
    """
    if state=='holding':return '暂无有效瞳孔样本：气泡停在上次位置并变淡',GREY
    if state=='hidden':
        if latest=='out_of_scene':return '估计点落在画面之外，不显示气泡',GREY
        if latest:return f'瞳孔检测无效（{zh_status(latest)}），不显示气泡',GREY
        return '尚无有效样本，不显示气泡',GREY
    return '',GREY


_STREAMS={}
def _stream(path):
    """A reading handle on ``path`` for the process that asks for it, opened once."""
    key=str(path)
    if key not in _STREAMS:_STREAMS[key]=open(path,'rb')
    return _STREAMS[key]


def gaze_frame(job,recording,footer,scale,settings):
    """One frame of the gaze video from what it shows: the scene frame, the eye frame nearest to it, where the
    bubble is and how it reads. Nothing in it depends on an earlier frame, so frames come out the same on
    whichever process draws them."""
    scene,eye_rec,row,bubble,opacity,state,latest,index=job
    image=cv2.imdecode(np.frombuffer(read_jpeg(_stream(recording/'environment.mjpeg'),scene),np.uint8),1)
    if image is None:raise ValueError(f'Cannot decode scene {scene.frame}')
    if (image.shape[1],image.shape[0])!=scale:raise ValueError('Scene resolution differs from calibration')
    frame=np.full((HEIGHT,WIDTH,3),(18,18,18),np.uint8);frame[:SCENE_HEIGHT]=cv2.resize(image,(WIDTH,SCENE_HEIGHT))
    if bubble.alive:draw_bubble(frame,bubble,opacity,settings=settings)
    # The eye inset is the eye frame nearest the scene frame; the ellipse only when the detection passed.
    inset=cv2.cvtColor(eye_gray(_stream(recording/'eye.mjpeg'),eye_rec),cv2.COLOR_GRAY2BGR)
    if row['status_2d']=='valid':
        cv2.ellipse(inset,tuple(round(float(row[f])) for f in ('pupil_x_px','pupil_y_px')),
                    tuple(max(1,round(float(row[f])/2)) for f in ('ellipse_axis0_px','ellipse_axis1_px')),float(row['ellipse_angle_deg']),0,360,ELLIPSE,1,cv2.LINE_AA)
    frame[SCENE_HEIGHT+2:SCENE_HEIGHT+2+INSET[1],0:INSET[0]]=cv2.resize(inset,INSET)
    caption,colour=bubble_caption(state,latest)
    c=Captions(frame)
    c.text('场景注视叠加',(TEXT_X,SCENE_HEIGHT+8),20,bold=True)
    if caption:c.text(caption,(TEXT_X,SCENE_HEIGHT+40),19,colour)
    c.text(f't={index/FPS:.2f} s ｜ 场景帧 {scene.frame} ｜ {footer}',(TEXT_X,SCENE_HEIGHT+74),18,MUTED)
    c.close()
    return frame


def gaze_video(recording,eye,eyes,scenes,mapped,model,output,video=GAZE_VIDEO,*,start_s=None,end_s=None,context=None,settings=BUBBLE,progress=None,workers=1):
    """Scene video with the gaze bubble, for the whole recording or one time range of it.

    Each output frame takes the latest eye sample at or before its time, as a live preview would.
    The spring then chases that sample's position, so the bubble lags a saccade slightly and
    never jumps; this is presentation only and is not written to any data table.
    The bubble is followed frame by frame here; a frame is then drawn from what it shows alone, so
    with ``workers`` greater than one the frames are drawn on several processes and only written in order.
    """
    origin=scenes[0].host_batch_us
    selected=[s for s in scenes if (start_s is None or s.host_batch_us>=origin+start_s*1e6) and (end_s is None or s.host_batch_us<=origin+end_s*1e6)]
    if len(selected)<2:raise ValueError('Time range selects fewer than two scene frames')
    scene_times=[s.host_batch_us for s in scenes];eye_times=[int(r['host_batch_us']) for r in eye]
    if any(b<a for a,b in zip(eye_times,eye_times[1:])):raise ValueError('Eye timestamps are not in order')
    preview_scale=np.array([WIDTH,SCENE_HEIGHT])/np.asarray(model['output_scale'])
    count=int((selected[-1].host_batch_us-selected[0].host_batch_us)/1e6*FPS)+1
    previews=sorted({min(count-1,int(count*f)) for f in (.2,.5,.7,.9)})
    points=(context or {}).get('fit_points');kind=KIND_ZH.get(model['kind'],model['kind'])
    footer=f'{points} 点{kind}拟合' if points else f'{kind}拟合'
    bubble=GazeBubble(settings);states=Counter();last_valid=None;target=None;opacity=0.;latest=None
    def showing():
        """What every frame shows, in order: the bubble follows the latest sample from frame to frame."""
        nonlocal last_valid,target,opacity,latest
        for i in range(count):
            time=selected[0].host_batch_us+int(i/FPS*1e6)
            scene=scenes[nearest_index(scene_times,time)]
            j=bisect_right(eye_times,time)-1;value=mapped[j] if j>=0 else None
            if value and value['mapping_status'] in DRAWN:
                last_valid=(eye_times[j],value['mapping_status'])
                target=np.array([float(value['x_scene_px']),float(value['y_scene_px'])])*preview_scale
            if value:latest=value['mapping_status']
            idle=(time-last_valid[0])/1e6 if last_valid else math.inf
            fresh=idle<FRESH_S
            if fresh and not bubble.alive:bubble.start(target)
            if bubble.alive:
                if fresh:bubble.chase(target)
                bubble.advance(1/FPS)
            opacity=bubble_opacity(idle)
            if opacity<=0:bubble.alive=False
            state=last_valid[1] if fresh else ('holding' if opacity>0 else 'hidden')
            states[state]+=1
            k=nearest_index(eye_times,scene.host_batch_us)
            yield scene,eyes[k],eye[k],bubble.copy(),opacity,state,latest,i
    look=partial(gaze_frame,recording=recording,footer=footer,scale=tuple(model['output_scale']),settings=settings)
    writer=open_writer(output/video,(WIDTH,HEIGHT))
    try:
        for i,frame in enumerate(pipelined(showing(),look,workers)):
            writer.write(frame)
            if progress and i%PROGRESS_EVERY==0:progress('gaze',i,count)
            if i in previews:write_image(output/f'preview_gaze_{i//int(FPS):02d}s.jpg',frame,92)
    finally:
        writer.release()
    return {'video':video,'output_frames':count,'size_px':[WIDTH,HEIGHT],'range_seconds':[start_s,end_s],
            'first_scene_frame':selected[0].frame,'last_scene_frame':selected[-1].frame,
            'bubble_frames':dict(states),'bubble_settings':dict(settings),
            'bubble_colour':'one colour for every drawn sample; the support status is counted, not shown',
            'hold_without_valid_sample_s':HOLD_S,'fade_s':FADE_S,
            'accuracy_on_applied_frames':'unknown; these frames are not measured against any target',
            'note':'bubble follows the latest sample with a damped spring for display; data tables keep every sample and status'}


def _make(kind,recording,eye_run,mapping_path,output,*,start_s,end_s,settings,progress,loaded,workers=1):
    """One video of the set and its entry in the summary. ``loaded`` is what every video needs from the results:
    the eye rows, the eye and scene records, the mapping and the support of its fitted points."""
    eye,eyes,model,hull,scenes=loaded
    if kind=='pupil':return pupil_video(recording,eye,eyes,output,progress=progress)
    if kind=='model':return model_video(recording,eye,eyes,output,progress=progress)
    mapped,counts=map_eye_samples(model,hull,eye,output/'gaze_samples.csv',candidate_models(mapping_path))
    context=calibration_context(mapping_path,recording)
    entry=gaze_video(recording,eye,eyes,scenes,mapped,model,output,start_s=start_s,end_s=end_s,context=context,settings=settings,progress=progress,workers=workers)
    entry['calibration_context']=context;entry['eye_mapping_status_counts']=dict(counts)
    return entry


def _render(kind,news,recording,eye_run,mapping_path,output,start_s,end_s,settings,loaded,workers):
    """One video in a process of its own: its progress and how it ended go back through the queue ``news``."""
    _end_with_parent();allow_pool()
    cv2.setNumThreads(1)       # the videos are next to each other, a process each; threads of their own would only compete
    try:
        entry=_make(kind,recording,eye_run,mapping_path,output,start_s=start_s,end_s=end_s,settings=settings,loaded=loaded,workers=workers,
                    progress=lambda video,done,total:news.put(('progress',video,done,total)))
        news.put(('done',kind,entry))
    except BaseException as error:
        news.put(('failed',kind,type(error).__name__,str(error),''.join(traceback.format_exception(type(error),error,error.__traceback__))))
    finally:
        news.close();news.join_thread()


def _together(recording,eye_run,mapping_path,output,*,start_s,end_s,settings,progress,loaded,gaze_workers):
    """The three videos at the same time, one process each: the entries of the summary, as when one follows the
    other. A video that fails is raised here as what it was, and the others are stopped."""
    context=multiprocessing.get_context('spawn');news=context.Queue();children={}
    for kind in ('pupil','model','gaze'):
        children[kind]=context.Process(target=_render,name=kind,args=(kind,news,recording,eye_run,mapping_path,output,start_s,end_s,settings,loaded,gaze_workers if kind=='gaze' else 1))
        children[kind].start()
    entries={};failure=None
    while len(entries)+(failure is not None)<len(children):
        try:message=news.get(timeout=1.)
        except queue.Empty:
            # A video that ended without a word (killed, or out of memory): its exit code says so.
            gone=[kind for kind,process in children.items() if not process.is_alive() and kind not in entries]
            if gone and news.empty():failure=('failed',gone[0],'RuntimeError',f'The {gone[0]} video ended without a result (exit code {children[gone[0]].exitcode}).','')
            continue
        if message[0]=='progress':
            if progress:progress(*message[1:])
        elif message[0]=='done':entries[message[1]]=message[2]
        else:failure=message
    for process in children.values():
        if process.is_alive():process.terminate()      # one video failed: the others are stopped
    for process in children.values():process.join()
    news.close()
    if failure:
        _,kind,name,text,trace=failure
        if trace:print(trace,file=sys.stderr,end='')
        raise KINDS.get(name,RuntimeError)(text)
    return entries


def run(recording,eye_run,mapping_path,output,*,start_s=None,end_s=None,only=None,settings=BUBBLE,progress=None):
    """Write all three videos into a new folder, or the ``only`` subset into an existing one.

    Rendering a subset keeps the other videos and merges their entries, so the summary always
    describes every video in the folder. ``progress(video, done, total)`` is called while each video is rendered.
    With ``EYETRACK_WORKERS`` at four or more the three videos are made at the same time, one process each, and
    the frames of the gaze video are drawn on the remaining processes; the videos come out the same either way.
    """
    summary_path=output/'presentation_summary.json'
    if only:
        output.mkdir(parents=True,exist_ok=True)
        summary=json.loads(summary_path.read_text(encoding='utf8')) if summary_path.exists() else {}
    else:
        output.mkdir(parents=True,exist_ok=False);summary={}
    eye,eyes=load_eye_samples(recording,eye_run)
    model=json.loads(mapping_path.read_text(encoding='utf8'))
    correspondences=json.loads((mapping_path.parent/'correspondences.json').read_text(encoding='utf8'))
    hull=support_hull(model,correspondences);scenes=read_index(recording/'environment-frames.csv')
    loaded=(eye,eyes,model,hull,scenes)
    wanted=only or ('pupil','model','gaze');workers=worker_count() if not only else 1
    if workers>=TOGETHER and wanted==('pupil','model','gaze'):
        entries=_together(recording,eye_run,mapping_path,output,start_s=start_s,end_s=end_s,settings=settings,progress=progress,loaded=loaded,gaze_workers=workers-2)
    else:
        entries={kind:_make(kind,recording,eye_run,mapping_path,output,start_s=start_s,end_s=end_s,settings=settings,progress=progress,loaded=loaded,workers=max(1,workers-1)) for kind in wanted}
    for kind in ('pupil','model','gaze'):
        if kind in entries:summary[kind]=entries[kind]
    summary.update({'recording':recording.name,'eye_detection_run':str(eye_run),'mapping':str(mapping_path),
                    'videos':[name for name in ('pupil','model','gaze') if name in summary],
                    'sources':{str(p):digest(p) for p in (recording/'eye.mjpeg',recording/'environment.mjpeg',eye_run/'samples.csv',mapping_path)},
                    'source_code_sha256':{p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('zh.py'))}})
    dump_json(summary_path,summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2)[:5000]);print(output)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording',required=True);parser.add_argument('--eye-results',required=True,help='run with 2D and 3D columns')
    parser.add_argument('--mapping',required=True,help='mapping.json; the video with the bubble needs correspondences.json beside it')
    parser.add_argument('--output',required=True)
    parser.add_argument('--gaze-start',type=float,help='seconds from the first scene frame; default is the recording start')
    parser.add_argument('--gaze-end',type=float,help='seconds from the first scene frame; default is the recording end')
    parser.add_argument('--only',choices=('pupil','model','gaze'),action='append',help='render a subset into an existing folder')
    parser.add_argument('--progress',action='store_true',help='print one line per 30 frames: progress <video> <done> <total>')
    for name in BUBBLE:
        parser.add_argument('--'+name.replace('_','-'),type=float,default=BUBBLE[name],help='gaze bubble setting')
    args=parser.parse_args();root=Path(__file__).resolve().parents[2]   # paths on the command line are relative to the project root
    settings={name:getattr(args,name) for name in BUBBLE}
    run(root/args.recording,root/args.eye_results,root/args.mapping,root/args.output,start_s=args.gaze_start,end_s=args.gaze_end,
        only=args.only,settings=settings,progress=(lambda video,done,total:print(f'progress {video} {done} {total}',flush=True)) if args.progress else None)


if __name__=='__main__':main()
