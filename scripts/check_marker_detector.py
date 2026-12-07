"""Synthetic robustness check of the marker detector on real scene frames.

Markers are warped onto frames of an existing recording with size, rotation, perspective,
blur, motion blur and JPEG re-encoding varied; the detected centre is compared with the
known projected centre. This exercises the code path, not the physical camera optics.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from eyetrack.marker import DEFAULT_MARKER_ID,detect_marker,make_detector,marker_raster,paste_marker,quad_centre
from eyetrack.recording import read_index,read_jpeg,write_image


def project_quad(centre,side,rotation_deg,tilt_deg,focal=1000.):
    """Corners of a square of ``side`` px seen face-on, rotated and tilted about a random axis."""
    half=side/2;corners=np.array([[-half,-half,0],[half,-half,0],[half,half,0],[-half,half,0]])
    rotation,_=cv2.Rodrigues(np.radians(rotation_deg)*np.array([0,0,1.]))
    axis=np.array([np.cos(np.radians(37)),np.sin(np.radians(37)),0.]);tilt,_=cv2.Rodrigues(np.radians(tilt_deg)*axis)
    points=(tilt@rotation@corners.T).T+np.array([0,0,focal])
    return (points[:,:2]/points[:,2:3]*focal+np.asarray(centre)).astype(np.float32)


def degrade(image,blur,motion,quality,generator):
    if blur:cv2.GaussianBlur(image,(0,0),blur)
    if motion:
        angle=generator.uniform(0,360);kernel=np.zeros((motion,motion),np.uint8);kernel[motion//2,:]=1
        kernel=cv2.warpAffine(kernel,cv2.getRotationMatrix2D((motion/2-.5,motion/2-.5),angle,1),(motion,motion))
        cv2.filter2D(image,-1,kernel/kernel.sum())
    ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,quality])
    return cv2.imdecode(encoded,1)


def run(root,args):
    args.output.mkdir(parents=True,exist_ok=False)
    detector=make_detector();raster,source=marker_raster(DEFAULT_MARKER_ID,40)
    records=read_index(root/args.recording/'environment-frames.csv')
    backgrounds=[]
    with (root/args.recording/'environment.mjpeg').open('rb') as stream:
        for frame in np.linspace(0,len(records)-1,12).astype(int):
            backgrounds.append(cv2.imdecode(np.frombuffer(read_jpeg(stream,records[frame]),np.uint8),1))
    generator=np.random.default_rng(args.seed);rows=[];samples=[]
    for trial in range(args.trials):
        side=float(generator.choice([40,60,80,110,150,220]));blur=float(generator.choice([0,.8,1.5]));motion=int(generator.choice([0,7,15]))
        tilt=float(generator.choice([0,25,45,60]));quality=int(generator.choice([60,80]));rotation=float(generator.uniform(0,360))
        centre=(generator.uniform(180,1740),generator.uniform(150,930))
        quad=project_quad(centre,side,rotation,tilt)
        if quad.min()<8 or quad[:,0].max()>1912 or quad[:,1].max()>1072:continue
        image=backgrounds[trial%len(backgrounds)].copy()
        # Print is not pure black/white and takes the camera's colour cast: blend towards the frame tint.
        grey=paste_marker(image,raster,source,quad)
        tint=image.reshape(-1,3).mean(axis=0)/image.reshape(-1,3).mean()
        image=np.clip(grey*tint[None,None,:]*.92+image*.08,0,255).astype(np.uint8)
        image=degrade(image,blur,motion,quality,generator)
        result=detect_marker(image,detector)
        truth=quad_centre(quad)
        error=None
        if result['detected']:error=float(np.linalg.norm(np.array(result['center'])-truth))
        rows.append({'side':side,'blur':blur,'motion':motion,'tilt':tilt,'quality':quality,'detected':result['detected'],'error':error})
        if len(samples)<args.samples:write_image(args.output/f'sample_{trial:03d}.jpg',image);samples.append(1)
    summary={'trials':len(rows),'detected':sum(r['detected'] for r in rows),
             'note':'synthetic markers on real frames; not a test of the physical camera or printer'}
    errors=[r['error'] for r in rows if r['error'] is not None]
    summary['centre_error_px']={'median':float(np.median(errors)),'p95':float(np.percentile(errors,95)),'max':float(np.max(errors))} if errors else None
    for key in ('side','blur','motion','tilt','quality'):
        summary[key]={str(value):{'trials':sum(r[key]==value for r in rows),'detected':sum(r[key]==value and r['detected'] for r in rows)} for value in sorted({r[key] for r in rows},key=float)}
    false=0
    for image in backgrounds:
        if detect_marker(image,detector)['detected']:false+=1
    summary['false_positives_on_marker_free_frames']=f'{false}/{len(backgrounds)}'
    (args.output/'trials.csv').write_text('side,blur,motion,tilt,quality,detected,error\n'+''.join(f"{r['side']},{r['blur']},{r['motion']},{r['tilt']},{r['quality']},{r['detected']},{'' if r['error'] is None else round(r['error'],2)}\n" for r in rows))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording',default='UVC-dual-1796464512821')
    parser.add_argument('--output',required=True)
    parser.add_argument('--trials',type=int,default=300)
    parser.add_argument('--samples',type=int,default=6)
    parser.add_argument('--seed',type=int,default=7)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1];args.output=root/args.output
    run(root,args)


if __name__=='__main__':main()
