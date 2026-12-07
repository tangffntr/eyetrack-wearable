"""Hand-over of frames between threads: one producer, any number of consumers."""
from __future__ import annotations
import queue
import threading


class Frame:
    """One JPEG as it arrived: the bytes, the host time it arrived at (microseconds since the epoch) and its number."""
    __slots__ = ('data', 't_us', 'seq')

    def __init__(self, data, t_us, seq):
        self.data = data; self.t_us = t_us; self.seq = seq


class Hub:
    """One-to-many hand-over. Every subscriber has a short queue; a subscriber that falls behind loses its oldest item."""

    def __init__(self, capacity):
        self.lock = threading.Lock(); self.subs = []; self.capacity = capacity

    def subscribe(self, capacity=None):
        """A queue for one consumer; ``capacity`` overrides the hub's default (a recorder wants a deep one)."""
        q = queue.Queue(maxsize=self.capacity if capacity is None else capacity)
        with self.lock: self.subs.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subs: self.subs.remove(q)

    def count(self):
        with self.lock: return len(self.subs)

    def publish(self, item):
        with self.lock: subs = list(self.subs)
        for q in subs:
            try: q.put_nowait(item)
            except queue.Full:
                try: q.get_nowait()
                except queue.Empty: pass
                try: q.put_nowait(item)
                except queue.Full: pass
