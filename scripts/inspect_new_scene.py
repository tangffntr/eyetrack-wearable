"""Sample a recording's scene track without assuming its slide timing."""
import argparse
from pathlib import Path
import cv2
import numpy as np

from eyetrack.recording import read_index, read_jpeg, write_image
from eyetrack.scene_demo import nearest_index
from eyetrack.scene_targets import screen_quad

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--recording',required=True)
parser.add_argument('--output',required=True)
parser.add_argument('--step',type=float,default=4.)
args=parser.parse_args()
source=root/args.recording
output=root/args.output
output.mkdir(parents=True,exist_ok=False)
records=read_index(source/'environment-frames.csv');times=[r.host_batch_us for r in records]
duration=(times[-1]-times[0])/1e6
images=[]
with (source/'environment.mjpeg').open('rb') as stream:
    for k,second in enumerate(np.arange(0,duration,args.step)):
        rec=records[nearest_index(times,times[0]+second*1000000)]
        image=cv2.imdecode(np.frombuffer(read_jpeg(stream,rec),np.uint8),1)
        if k%8==0:write_image(output/f'scene_{second:06.2f}s.jpg',image)
        quad=screen_quad(image)
        preview=cv2.resize(image,(480,270))
        if quad is not None:cv2.polylines(preview,[np.round(quad*0.25).astype(np.int32)],True,(0,255,0),2)
        cv2.rectangle(preview,(0,0),(480,25),(0,0,0),-1)
        cv2.putText(preview,f'{second:.1f}s f{rec.frame} screen={"Y" if quad is not None else "N"}',(6,18),0,.5,(0,255,255),1)
        images.append(preview)
while len(images)%4:images.append(np.zeros_like(images[0]))
write_image(output/'contact.jpg',np.vstack([np.hstack(images[i:i+4]) for i in range(0,len(images),4)]))
print(output,'duration',duration)
