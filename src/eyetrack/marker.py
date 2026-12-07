"""ArUco marker detection in the scene image, used as a portable calibration target.

The calibration target is a single printed or screen-displayed ArUco code. Its image
position is recovered in every scene frame, so the card may be hand-held and moved
through the field of view: each frame gives one (pupil position, marker position) pair
whenever the wearer fixates the marker centre.
"""
from __future__ import annotations
import cv2
import numpy as np

DICTIONARY_NAME='DICT_5X5_50'
#: Id 35 of DICT_5X5_50: the centre module is black and its four orthogonal neighbours are
#: white, so the wearer has a distinct black square to fixate in the middle of the code.
DEFAULT_MARKER_ID=35
#: Markers smaller than this (native pixels, long side) are ignored: too imprecise to fixate.
MIN_SIDE_PX=30.


def dictionary(name=DICTIONARY_NAME):
    """A predefined OpenCV dictionary, e.g. ``DICT_5X5_50`` (5x5 code, 50 ids)."""
    try:return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,name))
    except AttributeError:raise ValueError(f'Unknown ArUco dictionary {name!r}') from None


def make_detector(name=DICTIONARY_NAME):
    params=cv2.aruco.DetectorParameters()
    # Wide threshold range: the marker ranges from a few dozen to several hundred pixels.
    params.adaptiveThreshWinSizeMin=5;params.adaptiveThreshWinSizeMax=55;params.adaptiveThreshWinSizeStep=10
    params.minMarkerPerimeterRate=.02
    params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize=5;params.cornerRefinementMaxIterations=50;params.cornerRefinementMinAccuracy=.01
    # 5x5 code plus border: enough pixels per cell to decode blurred or small markers.
    params.perspectiveRemovePixelPerCell=8
    return cv2.aruco.ArucoDetector(dictionary(name),params)


def code_modules(marker_id,name=DICTIONARY_NAME):
    """Ink grid of the code itself (True = black), without the black border."""
    book=dictionary(name);side=book.markerSize;k=8
    # The generator always includes the border; sample the centre of each inner module.
    image=cv2.aruco.generateImageMarker(book,marker_id,(side+2)*k)
    inner=image[k:-k,k:-k]
    return np.array([[inner[r*k+k//2,c*k+k//2]==0 for c in range(side)] for r in range(side)])


def marker_raster(marker_id=DEFAULT_MARKER_ID,pixels_per_module=60,name=DICTIONARY_NAME,margin_modules=2):
    """Return ``(raster, source_corners)``: the marker with a white quiet margin, and the
    raster coordinates of the outer corners of its black border (TL, TR, BR, BL)."""
    modules=code_modules(marker_id,name);side=modules.shape[0];total=side+2+2*margin_modules
    raster=np.full((total,total),255,np.uint8)
    raster[margin_modules:margin_modules+side+2,margin_modules:margin_modules+side+2]=0            # black border
    raster[margin_modules+1:margin_modules+1+side,margin_modules+1:margin_modules+1+side]=np.where(modules,0,255)
    raster=cv2.resize(raster,(total*pixels_per_module,)*2,interpolation=cv2.INTER_NEAREST)
    low=margin_modules*pixels_per_module;high=(margin_modules+side+2)*pixels_per_module
    return raster,np.array([[low,low],[high,low],[high,high],[low,high]],np.float32)


def centre_module_is_ink(marker_id=DEFAULT_MARKER_ID,name=DICTIONARY_NAME):
    """True when the middle module is black and its four orthogonal neighbours are white."""
    modules=code_modules(marker_id,name);mid=modules.shape[0]//2
    return bool(modules[mid,mid]) and not any(modules[mid+dy,mid+dx] for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)))


def quad_centre(corners):
    """Intersection of both diagonals: the projected physical centre of the card code."""
    a,b,c,d=[np.asarray(p,float) for p in corners]
    # Solve a + s(c-a) = b + t(d-b).
    matrix=np.column_stack([c-a,-(d-b)])
    s,_=np.linalg.solve(matrix,b-a)
    return a+s*(c-a)


def detect_marker(image,detector,marker_id=DEFAULT_MARKER_ID):
    """Locate one marker ID in a scene image; report its centre in native pixels.

    ``side_ratio`` (shortest/longest side) is a proxy for how obliquely the card is held;
    slivers below .3 are discarded as unreliable.
    """
    corners,ids,_=detector.detectMarkers(image)
    result={'detected':False,'marker_id':marker_id}
    if ids is None:return result
    for quad,found in zip(corners,ids.reshape(-1)):
        if int(found)!=marker_id:continue
        quad=quad.reshape(4,2);sides=np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1)
        if sides.mean()<MIN_SIDE_PX or sides.min()<.3*sides.max():continue
        result.update(detected=True,center=quad_centre(quad).tolist(),corners=quad.tolist(),
                      side_px=float(sides.mean()),side_ratio=float(sides.min()/sides.max()))
    return result


def paste_marker(image,raster,source,quad):
    """Draw a marker raster onto ``image`` so that its black border fills ``quad``.

    ``source`` are the raster coordinates returned by :func:`marker_raster`; the white
    quiet margin travels with the marker. Returns a copy.
    """
    height,width=raster.shape
    transform=cv2.getPerspectiveTransform(source,np.asarray(quad,np.float32))
    warped=cv2.warpPerspective(raster,transform,(image.shape[1],image.shape[0]),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
    alpha=cv2.warpPerspective(np.full((height,width),1.,np.float32),transform,(image.shape[1],image.shape[0]),flags=cv2.INTER_AREA)
    return np.clip(image*(1-alpha[...,None])+warped[...,None]*alpha[...,None],0,255).astype(np.uint8)
