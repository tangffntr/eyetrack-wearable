"""Split a concatenated JPEG byte stream, as a camera or FFmpeg writes it, into whole frames."""
from __future__ import annotations
import sys
import time

SOI = b'\xff\xd8'
MAX_BUFFER = 64 << 20      # bytes without a complete frame before the stream is declared broken


def host_time_us():
    """Wall-clock time in microseconds. On Windows this is the precise system clock, not the
    coarse one ``time.time()`` reads there, so frames that arrive close together keep their order."""
    if sys.platform == 'win32':
        import ctypes
        try:
            ticks = ctypes.c_ulonglong()
            ctypes.windll.kernel32.GetSystemTimePreciseAsFileTime(ctypes.byref(ticks))
            return (ticks.value - 116444736000000000) // 10          # 100 ns since 1601 -> us since 1970
        except Exception:
            pass
    return time.time_ns() // 1000


class JpegSplitter:
    """Feed it bytes as they arrive; ``feed`` hands back every complete JPEG, in order.

    Frames are found by walking the marker structure of each JPEG rather than by looking for the
    first end marker: an application segment can hold a thumbnail JPEG with end markers of its own.
    Whatever lies between frames is dropped.
    """

    def __init__(self):
        self.buffer = bytearray()
        self.start = 0          # where the image being assembled begins
        self.pos = 0            # next byte to look at
        self.inside = False     # an image has begun and is not finished
        self.scan = False       # inside the image: entropy-coded data until the next marker

    def feed(self, data):
        buf = self.buffer; buf += data
        frames = []; pos = self.pos; start = self.start; inside = self.inside; scan = self.scan
        while True:
            if not inside:
                i = buf.find(SOI, pos)
                if i < 0:
                    pos = max(pos, len(buf) - 1); break           # an SOI may straddle two reads
                start, pos, inside = i, i + 2, True; scan = False
            if scan:
                i = buf.find(0xFF, pos)
                if i < 0: pos = len(buf); break
                if i + 1 >= len(buf): pos = i; break              # the byte after 0xFF has not arrived
                m = buf[i + 1]
                if m == 0x00 or 0xD0 <= m <= 0xD7: pos = i + 2; continue      # stuffed byte or restart marker
                scan = False                                        # any other byte: a marker follows, fill bytes included
                pos = i; continue
            if pos + 1 >= len(buf): break
            if buf[pos] != 0xFF:                                  # damaged stream: look for the next image
                inside = False; pos += 1; continue
            m = buf[pos + 1]
            if m == 0xFF: pos += 1; continue                      # fill bytes
            if m == 0xD9:                                         # end of image
                frames.append(bytes(buf[start:pos + 2])); pos += 2; inside = False; continue
            if m == 0x01 or 0xD0 <= m <= 0xD7: pos += 2; continue # standalone markers carry no length
            if pos + 3 >= len(buf): break
            length = (buf[pos + 2] << 8) | buf[pos + 3]
            if length < 2: inside = False; pos += 2; continue
            scan = m == 0xDA                                      # start of scan: what follows has no lengths
            pos += 2 + length
        if not inside: start = pos
        if len(buf) > MAX_BUFFER and not frames:
            del buf[:pos]; start = pos = 0; inside = scan = False
        elif start:
            del buf[:start]; pos -= start; start = 0
        self.buffer = buf; self.start = start; self.pos = pos; self.inside = inside; self.scan = scan
        return frames
