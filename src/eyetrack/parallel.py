"""Work spread over several processes.

Where the marker is in a scene frame, or the ring target on a screen, is a property of that frame alone: it does
not depend on the frame before it, nor on which process looks at it. Such steps can hand their frames to a pool
of processes. :func:`pipelined` keeps the step written like a loop: it gives the results back in the order of the
items while later items are already being worked on.

Set ``EYETRACK_WORKERS`` in the environment to choose the number of processes yourself (``1``: no pool, every
frame is looked at in the process that runs the command). The eye detection is not among these steps: its 2D
detector takes the detection before into account, so it has to see the frames in order.
"""
from __future__ import annotations
import collections
import concurrent.futures
import concurrent.futures.process
import multiprocessing
import os
import pickle
import sys
import threading
import time

from .recording import read_jpeg

MOST=8        # on a 6-core, 12-thread machine more processes than this did not make the scene steps any faster


def worker_count(most=MOST):
    """Processes a step may use: what ``EYETRACK_WORKERS`` says, else the logical processors, at most ``most``."""
    try:wanted=int(os.environ.get('EYETRACK_WORKERS',''))
    except ValueError:wanted=0
    return max(1,wanted or min(most,os.cpu_count() or 1))


def frames(path,records):
    """``(record, JPEG bytes)`` of every frame of an indexed recording: read here, looked at somewhere else."""
    with open(path,'rb') as stream:
        for rec in records:yield rec,read_jpeg(stream,rec)


def _end_with_parent():
    """Called in a process of the pool: it ends by itself once the process that started the pool is gone,
    so a step that is killed leaves no workers behind."""
    parent=os.getppid()
    def watch():
        if sys.platform=='win32':
            import ctypes
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32];kernel.OpenProcess.restype=ctypes.c_void_p
            kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32];kernel.WaitForSingleObject.restype=ctypes.c_uint32
            kernel.CloseHandle.argtypes=[ctypes.c_void_p]
            handle=kernel.OpenProcess(0x00100000,0,parent)       # SYNCHRONIZE: the right to wait for its end
            if not handle:
                if ctypes.get_last_error()==87:os._exit(0)       # ERROR_INVALID_PARAMETER: no such process any more
                return
            kernel.WaitForSingleObject(handle,0xFFFFFFFF);kernel.CloseHandle(handle)
        else:
            while os.getppid()==parent:time.sleep(1)
        os._exit(0)
    if parent>0:threading.Thread(target=watch,daemon=True).start()


def _start():
    import cv2
    cv2.setNumThreads(1)            # every frame has a process to itself; OpenCV's own threads would only compete
    _end_with_parent()


_POOL_OK=False


def allow_pool():
    """Said by a process that was started on purpose to do work that may need a pool of its own. Every other
    process that is not the first one keeps away from pools: one that is started for a pool and has to import
    the program again would otherwise start pools of its own, and so on without end."""
    global _POOL_OK
    _POOL_OK=True


def _call(work,item):return work(item)


def _ping():return None


START_S=120.        # how long the processes of a pool may take to come up before they are given up on
NONE=object()       # no item taken from ``items`` yet


def _drain(reader):
    """Read off what waits in the pool's pipe for processes that will not read it, so that the thread feeding the
    pipe can finish. (Python waits for the pool's own thread when the program ends, and that thread waits for
    the feeding one.) The bytes are taken as they come, without their framing: a process killed half way
    through a message leaves the framing off. Ends when nothing has come for ten seconds or the pipe is closed."""
    import _winapi
    while True:
        try:
            if reader.closed or not reader.poll(10.):return   # closed: the pool's own thread has finished with it
            overlapped,err=_winapi.ReadFile(reader._handle,1<<20,overlapped=True)
            if err==_winapi.ERROR_IO_PENDING:_winapi.WaitForSingleObject(overlapped.event,0xFFFFFFFF)
            overlapped.GetOverlappedResult(True)       # whatever was there is thrown away
        except (OSError,EOFError,ValueError,TypeError):return


def _abandon(pool):
    """Leave a pool whose processes are gone or stuck without waiting for it."""
    for process in list(getattr(pool,'_processes',{}).values()):
        if process.is_alive():process.terminate()
    reader=getattr(getattr(pool,'_call_queue',None),'_reader',None)       # before shutdown: that forgets the queue
    pool.shutdown(wait=False,cancel_futures=True)
    if reader is not None:threading.Thread(target=_drain,args=(reader,),daemon=True).start()


def pipelined(items,work,workers):
    """``work(item)`` for every item. The results come back in the order of the items; while one is waited for,
    up to ``2 * workers`` later items are already with the processes. ``work`` and the results travel between
    processes, so ``work`` is a module-level function (or a ``partial`` of one) and the data plain.

    With one process, or in a process that may not start a pool (see :func:`allow_pool`), ``work`` is simply
    called here. Should the processes fail to start, or die, what is left is done in this process instead,
    and a line says so.
    """
    items=iter(items)
    if workers<=1 or not (_POOL_OK or multiprocessing.current_process().name=='MainProcess'):
        for item in items:yield work(item)
        return
    gone=(concurrent.futures.process.BrokenProcessPool,concurrent.futures.TimeoutError,EOFError)      # the processes are no use any more
    pickle.dumps(work)                             # what cannot be sent to a process is refused here, before any is started
    waiting=collections.deque();taken=NONE;holding=None
    pool=concurrent.futures.ProcessPoolExecutor(workers,initializer=_start,mp_context=multiprocessing.get_context('spawn'))
    try:
        pool.submit(_ping).result(START_S)            # the processes are up before any frame is handed to them
        for taken in items:
            waiting.append((taken,pool.submit(_call,work,taken)));taken=NONE
            while len(waiting)>2*workers:
                holding=waiting.popleft();yield holding[1].result();holding=None
        while waiting:
            holding=waiting.popleft();yield holding[1].result();holding=None
    except gone:
        _abandon(pool)
        print('The worker processes could not be used: the rest is done in this process instead (slower).',flush=True)
        for item,future in ([holding] if holding else [])+([(taken,None)] if taken is not NONE else [])+list(waiting):
            if future is not None and future.done() and not future.cancelled() and future.exception() is None:yield future.result()
            else:yield work(item)
        for item in items:yield work(item)
    except BaseException:                             # a frame that failed, or a caller that stopped early
        _abandon(pool);raise
    else:pool.shutdown(wait=True)
