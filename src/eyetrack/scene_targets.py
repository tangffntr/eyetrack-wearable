"""Recover projected slide planes and fixation targets from recorded screen images."""
from __future__ import annotations
import cv2
import numpy as np

SIZE=(960,540)
CORNERS=np.array([[.03,.055],[.97,.055],[.97,.945],[.03,.945]],np.float32)


def order_quad(points):
    p=np.asarray(points,dtype=np.float32).reshape(4,2)
    out=np.empty((4,2),np.float32)
    total=p.sum(axis=1);diff=np.diff(p,axis=1)[:,0]
    out[0]=p[np.argmin(total)];out[2]=p[np.argmax(total)]
    out[1]=p[np.argmin(diff)];out[3]=p[np.argmax(diff)]
    return out


def screen_quad(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    # The slide is the large illuminated display, not its dark bezel.
    for threshold in (125,105,145,165):
        _,mask=cv2.threshold(gray,threshold,255,cv2.THRESH_BINARY)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours,key=cv2.contourArea,reverse=True)[:3]:
            if cv2.contourArea(cnt)<gray.size*.16:continue
            peri=cv2.arcLength(cnt,True)
            approx=cv2.approxPolyDP(cnt,.018*peri,True)
            if len(approx)==4:
                quad=order_quad(approx)
                if abs(cv2.contourArea(quad))>gray.size*.16:return quad
    return None


def warp_slide(image,quad):
    dst=np.array([[0,0],[SIZE[0]-1,0],[SIZE[0]-1,SIZE[1]-1],[0,SIZE[1]-1]],np.float32)
    transform=cv2.getPerspectiveTransform(quad,dst)
    return cv2.warpPerspective(image,transform,SIZE),transform


def find_corner_markers(rectified):
    gray=cv2.cvtColor(rectified,cv2.COLOR_BGR2GRAY)
    points=[];scores=[]
    # White squares with black center; each search is restricted to one corner.
    for u,v in CORNERS:
        cx,cy=int(u*SIZE[0]),int(v*SIZE[1]);r=22
        x0=max(0,cx-r);y0=max(0,cy-r);roi=gray[y0:cy+r+1,x0:cx+r+1]
        template=np.full((13,13),200,np.uint8)
        cv2.rectangle(template,(1,1),(11,11),255,-1)
        cv2.rectangle(template,(4,4),(8,8),30,-1)
        template=cv2.GaussianBlur(template,(3,3),.7)
        match=cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,pos=cv2.minMaxLoc(match)
        points.append((x0+pos[0]+6,y0+pos[1]+6));scores.append(score)
    return np.asarray(points,np.float32),scores


def target_template(radius,blur):
    side=2*radius+11;center=side//2
    t=np.full((side,side),155,np.uint8)
    cv2.circle(t,(center,center),radius,25,-1,cv2.LINE_AA)
    cv2.circle(t,(center,center),max(2,round(radius*.105/.18)),245,-1,cv2.LINE_AA)
    cv2.circle(t,(center,center),max(1,round(radius*.037/.18)),25,-1,cv2.LINE_AA)
    return cv2.GaussianBlur(t,(3,3),blur)


TEMPLATES=[target_template(r,b) for r in (5,6,7,8) for b in (.5,1.1)]
TARGET_SCORE=.65   # below this the best match is not taken for a target
HINT_RADIUS=60     # with the expected position known, this neighbourhood (rectified pixels) is searched first


def best_template(roi,x0,y0):
    best=(-1.,None,None)
    for template in TEMPLATES:
        match=cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,pos=cv2.minMaxLoc(match)
        cx=x0+pos[0]+template.shape[1]//2;cy=y0+pos[1]+template.shape[0]//2
        if score>best[0]:best=(score,(cx,cy),template.shape[0])
    return best


def detect_target(rectified,near=None):
    """The ring target in a rectified slide. ``near`` = (x, y) in slide fractions when the position is already
    expected, as with a target the program itself put on the screen: only that neighbourhood is searched,
    the whole central area only when nothing convincing is found there."""
    gray=cv2.cvtColor(rectified,cv2.COLOR_BGR2GRAY)
    # All calibration/demo points are inside the central 80%, outside labels and corners.
    x0,y0,x1,y1=70,45,890,488
    if near is not None:
        cx,cy=int(round(near[0]*SIZE[0])),int(round(near[1]*SIZE[1]))
        a,b,c,d=max(x0,cx-HINT_RADIUS),max(y0,cy-HINT_RADIUS),min(x1,cx+HINT_RADIUS),min(y1,cy+HINT_RADIUS)
        best=best_template(gray[b:d,a:c],a,b)
        if best[0]>=TARGET_SCORE:return best
    return best_template(gray[y0:y1,x0:x1],x0,y0)


def detect_scene(image,near=None):
    """The slide in a scene image and, if one is shown, the ring target. ``near`` (x, y in slide fractions)
    narrows the search for the target to where it is expected; see :func:`detect_target`."""
    quad=screen_quad(image)
    if quad is None:return {'screen_found':False},None
    try:return _on_slide(image,quad,near)
    except (np.linalg.LinAlgError,cv2.error):return {'screen_found':False},None     # a quad too crooked to unfold: not a screen


def _on_slide(image,quad,near):
    rect,H=warp_slide(image,quad)
    corners,corner_scores=find_corner_markers(rect)
    # Refine the plane only when all four observed marks are convincing.
    markers_good=min(corner_scores)>=.48
    if markers_good:
        correction=cv2.getPerspectiveTransform(corners,CORNERS*np.array(SIZE,np.float32))
        H=correction@H
        rect=cv2.warpPerspective(image,H,SIZE)
    score,center,size=detect_target(rect,near)
    inv=np.linalg.inv(H)
    native=cv2.perspectiveTransform(np.array([[center]],np.float32),inv)[0,0]
    return {'screen_found':True,'corners':quad.tolist(),'homography':H.tolist(),
            'marker_scores':corner_scores,'markers_found':markers_good,
            'target_score':float(score),'target_rectified':list(center),
            'target_norm':[center[0]/SIZE[0],center[1]/SIZE[1]],'target_scene':native.tolist(),
            'template_size':size},rect


def recorded_target(frame,origin=0):
    """What a recorded scene frame holds, for ``scripts/detect_recorded_targets``: the :func:`detect_scene`
    result of the frame (``(record, JPEG bytes)``) with the frame's number and time, and whether the target
    counts as seen. A frame's result does not depend on any other frame, so this runs on any process of a pool."""
    rec,data=frame
    image=cv2.imdecode(np.frombuffer(data,np.uint8),1)
    if image is None:raise ValueError(f'Cannot decode {rec.frame}')
    result,_=detect_scene(image)
    result.update(frame=rec.frame,host_batch_us=rec.host_batch_us,time_s=(rec.host_batch_us-origin)/1e6)
    result['target_valid']=bool(result.get('markers_found') and result.get('target_score',0)>=.65)
    return result
