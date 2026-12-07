"""Uncalibrated direction-to-scene illustration, not measured scene gaze."""
from __future__ import annotations
import argparse
from bisect import bisect_left
from collections import Counter
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .cli import digest, dump_json
from .recording import read_index, read_jpeg, write_image


def nearest_index(times, target):
    if not len(times):
        raise ValueError("Empty timestamp sequence")
    i = bisect_left(times, target)
    candidates = [j for j in (i-1, i) if 0 <= j < len(times)]
    return min(candidates, key=lambda j: (abs(int(times[j])-int(target)), j))


def direction_basis(normals):
    center = np.median(np.asarray(normals, dtype=float), axis=0)
    center /= np.linalg.norm(center)
    right = np.cross(center, [0., 1., 0.])
    if np.linalg.norm(right) < 1e-6:
        raise ValueError("Reference direction parallel to assumed vertical")
    right /= np.linalg.norm(right)
    down = np.cross(right, center)
    return np.stack((right, down, center))


def project_direction(normal, basis, width, height, horizontal_fov_deg=90.):
    if not 0 < horizontal_fov_deg < 170:
        raise ValueError("Illustrative FOV must be between 0 and 170 degrees")
    normal = np.asarray(normal, dtype=float)
    if normal.shape != (3,) or not np.isfinite(normal).all():
        return None, "invalid_direction"
    x, y, z = basis @ normal
    if z <= 1e-6:
        return None, "behind_assumed_view"
    focal = width / (2 * math.tan(math.radians(horizontal_fov_deg)/2))
    u, v = width/2 + focal*x/z, height/2 + focal*y/z
    if not (0 <= u < width and 0 <= v < height):
        return (u, v), "outside_assumed_view"
    return (u, v), "illustrative_point"


def render(root, output, fov=90.):
    run = root / "outputs/eye3d-f320-final"
    source = root / "UVC-dual-1796307558329"
    output.mkdir(parents=True, exist_ok=False)
    with (run / "samples.csv").open(newline="") as stream:
        eye = list(csv.DictReader(stream))
    eye_index = {r.frame:r for r in read_index(source / "eye-frames.csv")}
    scene = read_index(source / "environment-frames.csv")
    eye_times = [int(r["host_batch_us"]) for r in eye]
    scene_times = [r.host_batch_us for r in scene]
    normals = [[float(r["normal_"+k]) for k in "xyz"] for r in eye if r["status_3d"] == "model_estimate"]
    basis = direction_basis(normals)
    width, height, fps = 1280, 720, 30.
    settings = {
        "kind":"UNCALIBRATED_DIRECTION_ILLUSTRATION",
        "horizontal_fov_deg_assumed":fov,
        "reference_direction_basis_rows":basis.tolist(),
        "reference_assumption":"componentwise median of accepted eye model normals is placed at scene center; not known fixation",
        "orientation_assumption":"native model +X and +Y are taken as approximate scene right/down; no measured eye-to-scene rotation",
        "projection":"u=W/2+f*dot(n,right)/dot(n,reference), v=H/2+f*dot(n,down)/dot(n,reference)",
        "no_scene_depth":True,"no_scene_intrinsics":True,"no_visual_axis_calibration":True,
        "max_eye_scene_host_difference_us":10000,
        "eye_selection":"nearest original sample, never nearest valid sample; invalid samples remain invalid",
        "display":"30fps CFR; each output time selects nearest scene frame; repeated scene frames are logged",
        "resolution":[width,height],"fps":fps,"smoothing":"none",
        "sources":{str(p.relative_to(root)):digest(p) for p in [source/'eye.mjpeg',source/'eye-frames.csv',source/'environment.mjpeg',source/'environment-frames.csv',run/'samples.csv']},
        "code_sha256":digest(Path(__file__)),
    }
    dump_json(output/'settings.json',settings)
    writer = cv2.VideoWriter(str(output/'scene_direction_demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
    if not writer.isOpened():
        raise RuntimeError("Cannot open MP4 writer")
    fields=['output_frame','output_time_s','scene_frame','scene_host_batch_us','scene_to_output_us','eye_frame','eye_host_batch_us','scene_minus_eye_us','eye_status_3d','display_status','x_px','y_px','repeated_scene_frame']
    counts=Counter(); previous_scene=None; cached_scene=None; current_scene_id=None
    frame_count=int(math.floor((scene_times[-1]-scene_times[0])/1e6*fps))+1
    try:
        with (source/'environment.mjpeg').open('rb') as sf, (source/'eye.mjpeg').open('rb') as ef, (output/'frame_associations.csv').open('w',newline='',encoding='utf8') as table:
            csvwriter=csv.DictWriter(table,fieldnames=fields);csvwriter.writeheader()
            for frame in range(frame_count):
                timestamp=int(round(scene_times[0]+frame/fps*1e6))
                sc=scene[nearest_index(scene_times,timestamp)]
                if sc.frame != current_scene_id:
                    decoded=cv2.imdecode(np.frombuffer(read_jpeg(sf,sc),np.uint8),cv2.IMREAD_COLOR)
                    if decoded is None:raise ValueError(f"Cannot decode scene {sc.frame}")
                    cached_scene=cv2.resize(decoded,(width,height),interpolation=cv2.INTER_AREA)
                    current_scene_id=sc.frame
                image=cached_scene.copy()
                sample=eye[nearest_index(eye_times,sc.host_batch_us)]
                delta=sc.host_batch_us-int(sample['host_batch_us'])
                point=None;status=sample['status_3d']
                if abs(delta)>10000:status='time_uncertain'
                elif status=='model_estimate':
                    point,status=project_direction([float(sample['normal_'+k]) for k in 'xyz'],basis,width,height,fov)
                if status=='illustrative_point':
                    x,y=map(round,point)
                    cv2.circle(image,(x,y),19,(0,0,0),5,cv2.LINE_AA)
                    cv2.circle(image,(x,y),19,(0,220,255),2,cv2.LINE_AA)
                    cv2.line(image,(x-28,y),(x+28,y),(0,220,255),2,cv2.LINE_AA)
                    cv2.line(image,(x,y-28),(x,y+28),(0,220,255),2,cv2.LINE_AA)
                cv2.rectangle(image,(0,0),(width,90),(18,18,18),-1)
                cv2.putText(image,'UNCALIBRATED DEMO - DIRECTION ONLY',(20,32),cv2.FONT_HERSHEY_SIMPLEX,.85,(0,220,255),2,cv2.LINE_AA)
                cv2.putText(image,'Position is guessed. Not measured gaze. No scene calibration.',(20,63),cv2.FONT_HERSHEY_SIMPLEX,.63,(235,235,235),1,cv2.LINE_AA)
                eye_rec=eye_index[int(sample['frame'])]
                gray=cv2.imdecode(np.frombuffer(read_jpeg(ef,eye_rec),np.uint8),cv2.IMREAD_GRAYSCALE)
                if gray is None:raise ValueError(f"Cannot decode eye {eye_rec.frame}")
                inset=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
                if sample['status_2d']=='valid':
                    cv2.ellipse(inset,(round(float(sample['pupil_x_px'])),round(float(sample['pupil_y_px']))),(round(float(sample['ellipse_axis0_px'])/2),round(float(sample['ellipse_axis1_px'])/2)),float(sample['ellipse_angle_deg']),0,360,(0,255,80),1,cv2.LINE_AA)
                image[height-260:height-20,20:340]=inset
                cv2.rectangle(image,(20,height-285),(340,height-260),(18,18,18),-1)
                cv2.putText(image,'EYE / 3D INPUT',(28,height-267),cv2.FONT_HERSHEY_SIMPLEX,.5,(235,235,235),1,cv2.LINE_AA)
                cv2.rectangle(image,(355,height-95),(width,height),(18,18,18),-1)
                cv2.putText(image,f't={frame/fps:.2f}s  status: {status}',(372,height-65),cv2.FONT_HERSHEY_SIMPLEX,.57,(0,220,255) if status=='illustrative_point' else (180,180,180),1,cv2.LINE_AA)
                cv2.putText(image,f'scene {sc.frame} | eye {sample["frame"]} | host delta {delta/1000:+.2f}ms',(372,height-38),cv2.FONT_HERSHEY_SIMPLEX,.53,(225,225,225),1,cv2.LINE_AA)
                cv2.putText(image,'Host receipt matching, not exposure synchronization',(372,height-13),cv2.FONT_HERSHEY_SIMPLEX,.48,(190,190,190),1,cv2.LINE_AA)
                writer.write(image)
                counts[status]+=1
                csvwriter.writerow(dict(zip(fields,[frame+1,frame/fps,sc.frame,sc.host_batch_us,sc.host_batch_us-timestamp,sample['frame'],sample['host_batch_us'],delta,sample['status_3d'],status,point[0] if point else '',point[1] if point else '',sc.frame==previous_scene])))
                previous_scene=sc.frame
                if frame in (750,1050,1500):
                    write_image(output/f'preview_{frame/fps:.0f}s.jpg',image)
    finally:writer.release()
    summary={'output_frames':frame_count,'duration_seconds':frame_count/fps,'source_scene_frames':len(scene),'display_status_counts':dict(counts),'warning':'Demonstration of relative model direction only. Guessed placement; no gaze accuracy claim.'}
    dump_json(output/'summary.json',summary)
    print(json.dumps(summary,indent=2));print(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='outputs/scene-direction-demo')
    parser.add_argument('--assumed-hfov',type=float,default=90.)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    render(root,root/args.output,args.assumed_hfov)


if __name__=='__main__':main()
