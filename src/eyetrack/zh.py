"""Chinese captions on OpenCV frames. OpenCV's built-in fonts have no CJK glyphs, so text goes
through Pillow with a TrueType font that is cached per size."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REGULAR = 'C:/Windows/Fonts/msyh.ttc'
BOLD = 'C:/Windows/Fonts/msyhbd.ttc'

# Status codes and model kinds as captions name them; the data files keep the codes.
STATUS_ZH = {'valid': '有效', 'low_confidence': '置信度低', 'implausible_axes': '椭圆轴长不合理', 'invalid_ellipse': '椭圆无效',
             'nonfinite_detection': '数值无效', 'center_out_of_frame': '中心出画', 'processing_error': '处理异常', 'not_processed': '未处理',
             'model_estimate': '模型估计', 'warmup_estimate': '预热中', 'post_gap_estimate': '间隙后首次估计', 'invalid_2d': '二维检测无效',
             'invalid_model_geometry': '模型几何无效', 'nonfinite_model': '数值无效', 'model_out_of_range': '超出模型范围',
             'low_3d_detection_confidence': '三维检测置信度低', 'not_requested': '未请求'}
MAPPING_ZH = {'mapped_in_support': '标定范围内', 'extrapolated': '外推', 'out_of_scene': '出画', 'time_uncertain': '眼帧与场景帧时间差过大'}
KIND_ZH = {'affine': '仿射', 'quadratic': '二阶'}


def zh_status(code):
    """Chinese name of a status code; less common codes keep the English in brackets."""
    if code in ('valid', 'model_estimate'): return STATUS_ZH[code]
    return f'{STATUS_ZH[code]}（{code}）' if code in STATUS_ZH else code


def mapping_status_zh(code):
    """The same for where a gaze estimate lies; a missing pupil falls back to the eye detection's status."""
    return MAPPING_ZH.get(code, zh_status(code))


@lru_cache(maxsize=None)
def font(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = Path(BOLD if bold else REGULAR)
    if not path.exists():
        raise FileNotFoundError(f'Chinese caption font not found: {path}')
    return ImageFont.truetype(str(path), max(8, int(round(size))))


class Captions:
    """Text for one OpenCV frame, composited when ``close`` is called.

    Captions collect on a transparent layer, so shapes drawn on the frame with OpenCV before or
    after adding text are kept. Colours are BGR tuples like everywhere else in this project.
    """

    MARGIN = 2     # pixels around a caption's box, so that the faintest edge of a glyph is inside it

    def __init__(self, image: np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3:
            raise ValueError('Captions need a uint8 BGR frame')
        self._image = image
        self._layer = None
        self._boxes: list[list[int]] = []

    def text(self, text: str, xy, size: float = 18, color=(235, 235, 235), bold: bool = False, anchor: str = 'lt'):
        """Add a caption. Anchors follow Pillow: ``lt`` is the top-left of the line, ``ls`` the left end of the baseline."""
        if self._layer is None:
            self._layer = Image.new('RGBA', (self._image.shape[1], self._image.shape[0]), (0, 0, 0, 0))
        typeface = font(size, bold)
        x, y = float(xy[0]), float(xy[1])
        draw = ImageDraw.Draw(self._layer)
        draw.text((x, y), text, font=typeface, fill=tuple(int(c) for c in color[::-1]) + (255,), anchor=anchor)
        left, top, right, bottom = draw.textbbox((x, y), text, font=typeface, anchor=anchor)
        width, height = self._layer.size
        margin = self.MARGIN
        self._boxes.append([max(0, math.floor(left) - margin), max(0, math.floor(top) - margin),
                            min(width, math.ceil(right) + margin + 1), min(height, math.ceil(bottom) + margin + 1)])
        return self

    def close(self):
        layer, self._layer, boxes, self._boxes = self._layer, None, self._boxes, []
        if layer is None:
            return
        # Only the boxes around the captions go through Pillow: outside them the layer is transparent, and a
        # transparent layer leaves every pixel of the frame as it was. Boxes that meet are joined first, so
        # that a place where two captions overlap is composited once, as one layer over the frame.
        while True:
            joined = False
            for first in range(len(boxes)):
                for second in range(first + 1, len(boxes)):
                    a, b = boxes[first], boxes[second]
                    if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                        boxes[first] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                        del boxes[second]
                        joined = True
                        break
                if joined:
                    break
            if not joined:
                break
        for x0, y0, x1, y1 in boxes:
            if x1 <= x0 or y1 <= y0:
                continue
            patch = self._image[y0:y1, x0:x1]
            base = Image.fromarray(cv2.cvtColor(np.ascontiguousarray(patch), cv2.COLOR_BGR2RGB)).convert('RGBA')
            merged = Image.alpha_composite(base, layer.crop((x0, y0, x1, y1))).convert('RGB')
            patch[:] = cv2.cvtColor(np.asarray(merged), cv2.COLOR_RGB2BGR)


def shade(image: np.ndarray, top, bottom: tuple, strength: float = .5):
    """Darken a rectangle in place so captions stay readable over the video."""
    x0, y0 = top; x1, y1 = bottom
    region = image[y0:y1, x0:x1]
    region[:] = (region * (1. - strength)).astype(np.uint8)
