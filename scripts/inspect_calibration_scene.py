"""Sample the newly recorded scene without assuming its slide timing."""
from pathlib import Path
import cv2
import numpy as np

from eyetrack.recording import read_index, read_jpeg, write_image
from eyetrack.scene_demo import nearest_index

root=Path(__file__).resolve().parents[1]
source=root/'UVC-dual-1796441282847'
output=root/'outputs/session-1796441282847-scene-inspection'
output.mkdir(parents=True,exist_ok=False)
records=read_index(source/'environment-frames.csv');times=[r.host_batch_us for r in records]
images=[]
with (source/'environment.mjpeg').open('rb') as stream:
    for second in range(0,95,4):
        rec=records[nearest_index(times,times[0]+second*1000000)]
        image=cv2.imdecode(np.frombuffer(read_jpeg(stream,rec),np.uint8),1)
        write_image(output/f'scene_{second:03d}s.jpg',image)
        preview=cv2.resize(image,(480,270))
        cv2.rectangle(preview,(0,0),(480,25),(0,0,0),-1)
        cv2.putText(preview,f'{second}s frame {rec.frame}',(6,18),0,.55,(0,255,255),1)
        images.append(preview)
while len(images)%4:images.append(np.zeros_like(images[0]))
write_image(output/'contact.jpg',np.vstack([np.hstack(images[i:i+4]) for i in range(0,len(images),4)]))
print(output)
