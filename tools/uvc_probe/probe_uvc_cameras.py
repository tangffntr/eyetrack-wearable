"""Probe the two UVC cameras of the wearable on a Windows PC, for a live gaze overlay on a screen.

It reports what the cameras are and how they are connected (USB), which capture formats they offer
(DirectShow), what OpenCV gets from each on its own (DSHOW and MSMF backends), and whether both can
be captured at once. Frames are not saved unless ``--save-frame`` is given; nothing is uploaded.

    py -m pip install opencv-python numpy pygrabber
    py probe_uvc_cameras.py --output probe_report

Windows only. The output folder must not exist. ``probe_report.md`` summarises the findings,
``probe_report.json`` holds every number, the raw listings are kept as text files beside them, and
the folder ``jobs`` holds what each test was asked, what it returned and what it printed.
"""
import argparse
import base64
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCENE_TARGET=(1920,1080,30.,'MJPG')   # what the phone app records: MJPEG 1920x1080 at 30 fps
EYE_TARGET=(320,240,120.,'MJPG')      # and MJPEG 320x240 at 120 fps
BACKENDS={'DSHOW':cv2.CAP_DSHOW,'MSMF':cv2.CAP_MSMF}
# Two cameras at once: both backends, both opening orders, and the mixed one in case only it works.
PAIR_PLANS=[('DSHOW','DSHOW','scene first'),('DSHOW','DSHOW','eye first'),('MSMF','MSMF','scene first'),('DSHOW','MSMF','scene first')]
CAMERA=cv2.VideoCapture
PAUSE_S=1.       # no reading for this long, then the next frames show whether any had queued up
WORKERS='child process'   # tests set 'in process' to run the jobs where their fake cameras are
JOB_TIMEOUT=240  # seconds one job may take
TARGET={'scene':SCENE_TARGET,'eye':EYE_TARGET}
TITLE={'scene':'场景相机','eye':'眼相机'}
# The two cameras as Windows names them, from the hardware listing of 2026-12-02; the USB number is the sure sign.
KNOWN={'scene':{'name':'HBVCAM Camera','usb':'0BDA:0567'},'eye':{'name':'USB Camera','usb':'0C45:6366'}}

PNP_SCRIPT=r'''
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$ErrorActionPreference='SilentlyContinue'
$keys='DEVPKEY_Device_BusReportedDeviceDesc','DEVPKEY_Device_Manufacturer','DEVPKEY_Device_LocationInfo','DEVPKEY_Device_Parent'
$rows=foreach($d in Get-PnpDevice -PresentOnly | Where-Object { $_.Class -in 'Camera','Image','USB' -or $_.InstanceId -like 'USB\*' }) {
  $p=@{}
  foreach($x in Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName $keys) { $p[$x.KeyName]=$x.Data }
  [pscustomobject]@{Name=$d.FriendlyName;Class=$d.Class;Status=[string]$d.Status;InstanceId=$d.InstanceId;
    Bus=$p['DEVPKEY_Device_BusReportedDeviceDesc'];Maker=$p['DEVPKEY_Device_Manufacturer'];
    Location=$p['DEVPKEY_Device_LocationInfo'];Parent=$p['DEVPKEY_Device_Parent']}
}
ConvertTo-Json -InputObject @($rows) -Depth 3 -Compress
'''

COMPUTER_SCRIPT=r'''
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$ErrorActionPreference='SilentlyContinue'
$os=Get-CimInstance Win32_OperatingSystem
$cs=Get-CimInstance Win32_ComputerSystem
[pscustomobject]@{OS=$os.Caption;Version=$os.Version;Build=$os.BuildNumber;Architecture=$os.OSArchitecture;
  Maker=$cs.Manufacturer;Model=$cs.Model;RAM_GB=[math]::Round($cs.TotalPhysicalMemory/1GB,1);
  CPU=@(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed);
  GPU=@(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,CurrentHorizontalResolution,CurrentVerticalResolution,CurrentRefreshRate)} |
  ConvertTo-Json -Depth 4 -Compress
'''


def powershell(script,timeout=180):
    """Run a script block and return its JSON output, or an error string."""
    encoded=base64.b64encode(script.encode('utf-16le')).decode()
    try:
        done=subprocess.run(['powershell','-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-EncodedCommand',encoded],
                            capture_output=True,timeout=timeout)
    except (OSError,subprocess.SubprocessError) as error:return None,f'PowerShell could not run: {error!r}'
    text=done.stdout.decode('utf-8','replace').strip()
    if not text:return None,f'PowerShell returned nothing (exit {done.returncode}): {done.stderr.decode("utf-8","replace")[:400]}'
    try:return json.loads(text),None
    except ValueError:return None,f'PowerShell output is not JSON: {text[:300]}'


def pnp_devices():
    """Cameras and every present USB device, each with the chain of devices up to its USB root hub."""
    rows,error=powershell(PNP_SCRIPT)
    if error:return None,error
    rows=[r for r in rows if r and r.get('InstanceId')]
    by_id={r['InstanceId'].upper():r for r in rows}   # the same ID is reported in different cases
    for r in rows:
        chain=[];parent=(r.get('Parent') or '').upper()
        while parent in by_id and parent not in chain and len(chain)<8:
            chain.append(parent);parent=(by_id[parent].get('Parent') or '').upper()
        r['parents']=[by_id[step]['Name'] for step in chain]
    return rows,None


def computer_info():
    info,error=powershell(COMPUTER_SCRIPT,60)
    return info or {},error


def directshow_devices():
    """Every video input device in DirectShow order, with the formats it advertises.

    The index is the one OpenCV uses with ``cv2.CAP_DSHOW``. A device that cannot be added to a
    graph (a virtual camera that is not running, for example) keeps its place in the list, with
    the error in its record.
    """
    try:
        from pygrabber.dshow_graph import FilterGraph
    except Exception as error:return None,f'pygrabber is not installed or failed to import: {error!r}'
    try:names=FilterGraph().get_input_devices()
    except Exception as error:return None,f'DirectShow enumeration failed: {error!r}'
    devices=[]
    for index,name in enumerate(names):
        record={'index':index,'name':name,'current_size':None,'formats':None,'error':None}
        try:
            graph=FilterGraph();graph.add_video_input_device(index);device=graph.get_input_device()
            advertised=sorted({(f['media_type_str'],f['width'],f['height'],round(f['max_framerate'],2),round(f['min_framerate'],2)) for f in device.get_formats()},
                              key=lambda m:(-m[1]*m[2],-m[3],m[0]))
            record['formats']=[list(m) for m in advertised];record['current_size']=list(device.get_current_format())
        except Exception as error:record['error']=repr(error)
        finally:graph=device=None
        devices.append(record)
    return devices,None


def ffmpeg_formats(devices):
    """FFmpeg's own listing of devices and formats, when FFmpeg is on the PATH."""
    path=shutil.which('ffmpeg')
    if not path:return None
    def run(arguments):
        try:
            done=subprocess.run([path,'-hide_banner','-nostdin',*arguments],capture_output=True,timeout=60)
            return done.stderr.decode('utf-8','replace')
        except (OSError,subprocess.SubprocessError) as error:return f'{error!r}'
    return '\n'.join([run(['-list_devices','true','-f','dshow','-i','dummy'])]+
                     [f"=== {d['name']}\n"+run(['-list_options','true','-f','dshow','-i',f"video={d['name']}"]) for d in devices if d.get('name')])


def fourcc_text(value):
    value=int(value)&0xFFFFFFFF
    return ''.join(chr((value>>(8*i))&0xFF) for i in range(4)) if value else ''


def settings(cap):
    """The mode a camera reports once a frame has been read: this is what it actually runs in."""
    return {'backend':cap.getBackendName(),'width':cap.get(cv2.CAP_PROP_FRAME_WIDTH),'height':cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            'fps':cap.get(cv2.CAP_PROP_FPS),'fourcc':fourcc_text(cap.get(cv2.CAP_PROP_FOURCC)),
            'format':cap.get(cv2.CAP_PROP_FORMAT),'convert_rgb':cap.get(cv2.CAP_PROP_CONVERT_RGB),'buffer_frames':cap.get(cv2.CAP_PROP_BUFFERSIZE)}


def safe_release(cap):
    """OpenCV can raise from a DirectShow capture that never opened; a crash there is what the child
    processes are for."""
    try:cap.release()
    except Exception:pass


def open_camera(index,backend,mode=None):
    """Open one camera and request ``mode`` = (width, height, fps, fourcc).

    The time origin of a DirectShow camera restarts when it is reconfigured, so ``t_zero``, the
    origin the device timestamps are compared with, is taken after the request.
    """
    start=time.perf_counter();cap=CAMERA(index,backend)
    info={'open_ms':round((time.perf_counter()-start)*1000,1),'opened':cap.isOpened()}
    if not info['opened']:safe_release(cap);return None,info
    if mode:
        width,height,fps,fourcc=mode
        if fourcc:cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*fourcc))
        if width:cap.set(cv2.CAP_PROP_FRAME_WIDTH,width)
        if height:cap.set(cv2.CAP_PROP_FRAME_HEIGHT,height)
        if fps:cap.set(cv2.CAP_PROP_FPS,fps)
    info.update(requested=list(mode) if mode else None,t_zero=time.perf_counter())
    return cap,info


def measure(cap,seconds,pause=None,t_zero=None):
    """Read frames for ``seconds``; then stop reading for ``pause`` and read five more.

    ``fps`` and ``interval_ms`` come from the arrival times of the frames. ``device_delay_ms``
    compares each frame's device timestamp with the wall clock: an estimate of how long a frame
    takes from the camera to the program, when the camera gives timestamps at all. After the pause a fresh frame keeps up
    with the wall clock, so ``lags`` stay near 0; frames that had queued up come out older, by
    about the length of the pause for the first one, until the queue is drained.
    """
    if pause is None:pause=PAUSE_S
    start=time.perf_counter();times=[];clocks=[];ages=[];reads=[];sizes={};failed=0;first_ms=None;frame=None;info=None
    while True:
        t0=time.perf_counter()
        if t0-start>=seconds:break
        ok,frame=cap.read();t1=time.perf_counter()
        if not ok:failed+=1;time.sleep(.005);continue
        if first_ms is None:
            first_ms=(t1-start)*1000;info=settings(cap)
        times.append(t1);clocks.append(time.monotonic());reads.append((t1-t0)*1000);ages.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        key=f'{frame.shape[1]}x{frame.shape[0]}';sizes[key]=sizes.get(key,0)+1
    out={'reading_seconds':round(time.perf_counter()-start,2),'frames':len(times),'failed_reads':failed,'sizes':sizes,
         'first_frame_ms':round(first_ms,1) if first_ms is not None else None}
    if info is not None:out['read_back']=info
    if len(times)<2:
        out['fps']=None
        return out,frame
    out['fps']=round((len(times)-1)/(times[-1]-times[0]),2)
    gaps=np.diff(times)*1000
    out['interval_ms']={'median':round(float(np.median(gaps)),2),'p95':round(float(np.percentile(gaps,95)),2),'max':round(float(gaps.max()),2)}
    out['read_ms_median']=round(float(np.median(reads)),2)
    if ages[-1]>ages[0] and max(ages)>0:   # the device gives real timestamps
        # Media Foundation stamps a frame with milliseconds since boot, a camera that counts from the start of
        # its stream needs the time since opening instead. Keep whichever clock gives the smaller delay.
        candidates={'since boot':np.array(clocks)*1000-np.array(ages)}
        if t_zero is not None:candidates['since opening']=(np.array(times)-t_zero)*1000-np.array(ages)
        clock,delay=min(candidates.items(),key=lambda item:abs(float(np.median(item[1]))))
        if abs(float(np.median(delay)))<60000:
            out['device_delay_ms']={'clock':clock,'median':round(float(np.median(delay)),1),'min':round(float(delay.min()),1),'max':round(float(delay.max()),1)}
    time.sleep(pause)
    lags=[];previous=ages[-1];wall=times[-1]
    for _ in range(5):
        ok,frame=cap.read();now=time.perf_counter()
        if not ok:break
        age=cap.get(cv2.CAP_PROP_POS_MSEC)
        if age<=0:break
        lags.append(round((now-wall)*1000-(age-previous),1));previous=age;wall=now
    if lags:out['after_pause_ms']={'pause':pause,'lags':lags}
    return out,frame


def run_camera(index,backend,mode,seconds):
    """Open, configure and read one camera for ``seconds``; returns its record and the last frame."""
    cap,info=open_camera(index,BACKENDS[backend],mode)
    result={**info,'backend':backend,'index':index}
    if cap is None:return result,None
    try:
        measured,frame=measure(cap,seconds,t_zero=info['t_zero'])
        result.update(measured)
    except Exception as error:result['error']=repr(error);frame=None
    finally:safe_release(cap)
    return result,frame


def identify(devices,scene_index,eye_index,observed,usb_ids=None):
    """Which DirectShow device is the scene camera and which is the eye camera.

    The known cameras come first, by USB number. Failing that, the scene camera is the one that
    offers at least 1920x1080 and the eye camera is another device, preferring one that offers
    320x240. ``observed`` holds the frame width seen when a device was opened without a request,
    for devices whose formats could not be listed; ``usb_ids`` maps a device name to its VID:PID
    from the Windows device list. Both roles can be forced on the command line.
    """
    usb_ids=usb_ids or {}
    def sizes(d):return {(w,h) for _,w,h,*_ in d['formats']} if d.get('formats') else set()
    def width(d):return max((w for w,h in sizes(d)),default=observed.get(d['index'],0))
    def known(role,d):
        if not d.get('name') or d.get('error'):return False
        if usb_ids.get(d['name'])==KNOWN[role]['usb']:return True
        return d['name']==KNOWN[role]['name'] and (width(d)>=1920 if role=='scene' else (320,240) in sizes(d))
    scene=next((d for d in devices if d['index']==scene_index),None) if scene_index is not None else \
        next((d for d in devices if known('scene',d)),None) or next((d for d in devices if width(d)>=1920),None)
    others=[d for d in devices if d is not scene and (sizes(d) or observed.get(d['index']))]
    eye=next((d for d in devices if d['index']==eye_index),None) if eye_index is not None else \
        next((d for d in others if known('eye',d)),None) or next((d for d in others if (320,240) in sizes(d)),others[0] if others else None)
    return scene,eye


def modes_for(device,role):
    """Modes worth trying on one camera: the recorded one first, then the same size in another
    pixel format or at a lower rate, then one or two neighbouring sizes."""
    formats=device.get('formats') or []
    fastest={(s,w,h):max(f for t,x,y,f,_ in formats if (t,x,y)==(s,w,h)) for s,w,h,*_ in formats if len(s)==4}   # RGB24 and the like cannot be asked for
    width,height,fps,fourcc=TARGET[role]
    modes=[]
    if not formats or (fourcc,width,height) in fastest:modes.append((width,height,fps,fourcc))
    if role=='eye':modes+=[(width,height,rate,fourcc) for rate in (60.,30.) if not formats or (fourcc,width,height) in fastest]
    for (kind,w,h),top in fastest.items():
        if (w,h)==(width,height) and kind!=fourcc:modes.append((w,h,top,kind))
        if kind==fourcc and (w,h)!=(width,height) and width*height//4<=w*h<=width*height and (role=='scene' or top>=100.):
            modes.append((w,h,top,kind))
    return modes[:7]


def accepted(row):
    """The camera runs the requested size.

    The pixel format cannot be checked this way: OpenCV does not report it reliably (DirectShow
    returns nonsense, Media Foundation nothing), and with MJPG it decodes inside the graph. Which
    format a size runs in follows from the camera's own list and from the rate it delivers.
    """
    mode=row.get('requested');got=row.get('read_back') or {}
    if not mode:return True
    return abs((got.get('width') or 0)-mode[0])<=2 and abs((got.get('height') or 0)-mode[1])<=2


def meets_rate(row):
    """The measured rate is within 10% of the requested one; the camera's default mode counts as met."""
    return bool(row.get('fps')) and (row.get('requested') is None or row['fps']>=.9*row['requested'][2])


def best_mode(rows,backend,role):
    """For two-camera tests: the recorded mode if it ran on this backend, else the fastest that did."""
    good=[r for r in rows if r['backend']==backend and r.get('requested') and r.get('accepted') and r.get('fps')]
    if not good:return None
    exact=[r for r in good if tuple(r['requested'])==TARGET[role] and meets_rate(r)]
    return list(exact[0]['requested'] if exact else max(good,key=lambda r:r['fps'])['requested'])


def pair_test(plan,indices,modes,seconds):
    """Two cameras captured at once, one thread each, opened in the order the plan names; both are
    open before either is measured."""
    scene_backend,eye_backend,order=plan
    opened_first=threading.Event();both_open=threading.Barrier(2);results={}
    def worker(role,backend,mode,first):
        cap=None;result={'backend':backend,'index':indices[role][backend],'opened':False}
        try:
            if not first:opened_first.wait(20)
            cap,info=open_camera(result['index'],BACKENDS[backend],mode);result.update(info)
            if first:opened_first.set()
            both_open.wait(20)
            if cap is not None:result.update(measure(cap,seconds,t_zero=info['t_zero'])[0])
        except Exception as error:result['error']=repr(error)
        finally:
            if cap is not None:safe_release(cap)
            opened_first.set()
        results[role]=result
    jobs=[('scene',scene_backend,modes['scene']),('eye',eye_backend,modes['eye'])]
    if order=='eye first':jobs.reverse()
    threads=[threading.Thread(target=worker,args=(role,backend,mode,n==0)) for n,(role,backend,mode) in enumerate(jobs)]
    for thread in threads:thread.start()
    for thread in threads:thread.join()
    return {'plan':f'场景 {scene_backend}，眼 {eye_backend}，{order}','scene':results.get('scene'),'eye':results.get('eye')}


def pair_verdict(test):
    if test.get('skipped'):return '跳过：'+test.get('error','')
    if test.get('error'):return '测试本身出错'
    scene,eye=test.get('scene') or {},test.get('eye') or {}
    if not(scene.get('opened') and eye.get('opened')):return '至少一路打不开'
    if not(scene.get('fps') and eye.get('fps')):return '两路都打开了，但至少一路读不到帧'
    if meets_rate(scene) and meets_rate(eye):return '两路都达到请求的帧率'
    return '两路都能读，但帧率低于请求值'


def hardware_id(instance_id):
    found=re.search(r'VID_([0-9A-Fa-f]{4})&PID_([0-9A-Fa-f]{4})',instance_id or '')
    return f'{found.group(1)}:{found.group(2)}' if found else ''


def markdown(report):
    """The findings in Chinese, conclusions first."""
    def rate(row):return f"{row.get('fps')} fps" if row and row.get('fps') else '—'
    def mode_text(mode):return f"{mode[0]}×{mode[1]} {mode[3]} {mode[2]:g} fps" if mode else '默认模式'
    def interval(row):return f"中位 {row['interval_ms']['median']}、P95 {row['interval_ms']['p95']}、最大 {row['interval_ms']['max']} ms" if row and row.get('interval_ms') else '—'
    lines=['# UVC 相机探测报告','',f"生成时间：{report['created']}",'','## 结论速览','']
    single=report.get('single') or {}
    for role in ('scene','eye'):
        device=report['roles'].get(role)
        if not device:lines.append(f"- **{TITLE[role]}：没有识别到。** 用 `--{role}-index` 指定 DirectShow 序号后重跑。");continue
        listed=f"，提供 {len(device['formats'])} 种格式" if device.get('formats') else '，格式没能列出'
        same=(report.get('usb_ids') or {}).get(device.get('name'))==KNOWN[role]['usb']
        lines.append(f"- **{TITLE[role]}：**DirectShow 序号 {device['index']}“{device.get('name') or '名称未知'}”{listed}"
                     +(f"，USB {KNOWN[role]['usb']}，与 12 月 2 日数据汇总里的{TITLE[role]}是同一款。" if same else ''))
        if 'MSMF' in report['backends']:
            match=(report.get('msmf') or {}).get(str(device['index']))
            lines.append('  - Media Foundation 序号 '+(f"{match['msmf_index']}（{match['how']}）。" if match and match.get('msmf_index') is not None else f"没有对应上：{match.get('how') if match else '没有做对应'}。"))
        for backend in report['backends']:
            on_backend=[r for r in single.get(role,[]) if r['backend']==backend]
            row=next((r for r in on_backend if r.get('requested')==list(TARGET[role])),None) or next((r for r in on_backend if r.get('skipped') or r.get('crashed')),None)
            if row is None:lines.append(f"  - {backend}：这台相机{'没有提供' if device.get('formats') else '没能确认是否提供'} {mode_text(TARGET[role])}，目标模式没有测试。")
            elif row.get('skipped'):lines.append(f"  - {backend}：跳过。{row.get('error','')}")
            elif row.get('crashed'):lines.append(f"  - {backend}：测试进程崩溃，后面的模式没有测。")
            elif not row.get('opened'):lines.append(f"  - {backend}：打不开。")
            else:lines.append(f"  - {backend}：目标模式 {mode_text(TARGET[role])}，尺寸{'被接受' if row['accepted'] else '没有被接受'}；实测 {rate(row)}，{'达到' if meets_rate(row) else '低于'}请求的帧率；帧间隔 {interval(row)}。")
    good=[t for t in report.get('pair') or [] if t.get('verdict')=='两路都达到请求的帧率']
    lines+=['',f"- **双路同时采集：**"+((report.get('why_no_pair') or '没有做') if not report.get('pair') else
            (f"{len(good)}/{len(report['pair'])} 个方案里两路都达到请求的帧率"+(f"，例如“{good[0]['plan']}”。" if good else '；见下文各方案的结果。'))),'']
    lines+=['## 双路同时采集','']
    if not report.get('pair'):lines.append('没有做双路测试：'+(report.get('why_no_pair') or '原因未记录'))
    for test in report.get('pair') or []:lines.append(f"- {test['plan']}：**{test['verdict']}**；场景相机 {rate(test.get('scene'))}，眼相机 {rate(test.get('eye'))}。"+(f"出错：{test['error']}。" if test.get('error') else ''))
    lines+=['','## 设备与 USB 连接','','| 设备 | 类别 | 状态 | VID:PID | 端口位置 | 硬件实例 ID | 上级设备链（直到主控） |','|---|---|---|---|---|---|---|']
    cameras=[r for r in report.get('pnp') or [] if r.get('Class') in ('Camera','Image') or 'VID_' in (r.get('InstanceId') or '') and 'Camera' in (r.get('Name') or '')]
    for r in cameras:lines.append(f"| {r['Name']} | {r['Class']} | {r['Status']} | {hardware_id(r['InstanceId'])} | {r.get('Location') or '—'} | `{r['InstanceId']}` | {' → '.join(r.get('parents') or []) or '—'} |")
    if not cameras:lines.append('| （没有列出相机设备：没有接相机，或者用了 `--skip-pnp`） | | | | | | |')
    listed=[d for d in report.get('devices') or [] if d.get('formats')]
    lines+=['','全部 USB 设备在 `pnp_usb.txt`。','']
    if listed:lines+=['## 采集格式（DirectShow 枚举）','','DirectShow 报告的每种像素格式、分辨率和帧率范围。','']
    for device in listed:
        lines+=[f"**序号 {device['index']}：{device['name']}**"+(f"，当前默认 {device['current_size'][0]}×{device['current_size'][1]}" if device.get('current_size') else ''),'',
                '| 像素格式 | 分辨率 | 最高帧率 | 最低帧率 |','|---|---|---:|---:|']
        lines+=[f"| {s} | {w}×{h} | {top:g} | {low:g} |" for s,w,h,top,low in device['formats']]
        lines.append('')
    if report.get('ffmpeg') is not None:lines+=['FFmpeg 的完整列表在 `ffmpeg_formats.txt`。','']
    lines+=['## 单路实测（OpenCV）','','每个模式单独打开相机。实测 fps 是程序实际读到的帧率；读回 fps 是相机报告的协商值，不一定等于实测。帧间隔是相邻两帧到达之间的时间，最大值远大于中位说明有卡顿。延迟按相机给每帧盖的时间戳估计（DirectShow 不提供时间戳时为 —）。最后一列：停读 1 秒后接着读 5 帧，每帧比应有的时间旧了多少毫秒；接近 0 说明每次读到的都是新帧，第一个数接近 1000 说明停读期间有帧排着队。','','| 相机 | 后端 | 请求的模式 | 尺寸 | 实测 fps | 读回 fps | 帧间隔 | 打开 | 首帧 | 采集到读出的延迟 | 暂停后前几帧的滞后 |','|---|---|---|---|---:|---:|---|---:|---:|---|---|']
    for role in ('scene','eye'):
        for r in single.get(role,[]):
            delay=r.get('device_delay_ms');pause=r.get('after_pause_ms')
            back=r.get('read_back') or {}
            lines.append(f"| {TITLE[role]} | {r['backend']} | {mode_text(r.get('requested'))} | {'是' if r.get('accepted') else '否'} | {rate(r) if r.get('opened') else '跳过' if r.get('skipped') else '崩溃' if r.get('crashed') else '打不开'} | {round(back['fps'],2) if back.get('fps') else '—'} | {interval(r)} | "
                         f"{r.get('open_ms','—')} ms | {r.get('first_frame_ms') or '—'} ms | {str(delay['median'])+' ms（'+{'since boot':'按开机时钟','since opening':'按打开后的时钟'}.get(delay['clock'],delay['clock'])+'）' if delay else '—'} | {pause['lags'] if pause else '—'} ms |")
    lines+=['','## 双路同时采集的明细','','| 方案 | 相机 | 请求的模式 | 实测 | 帧间隔 | 打开 |','|---|---|---|---|---|---|']
    for test in report.get('pair') or []:
        for role in ('scene','eye'):
            r=test.get(role) or {}
            if test.get('skipped'):lines.append(f"| {test['plan']} | — | — | 跳过 | — | — |");continue
            lines.append(f"| {test['plan']} | {TITLE[role]} | {mode_text(r.get('requested'))} | {rate(r) if r.get('opened') else '崩溃' if test.get('crashed') else '打不开'} | {interval(r)} | {'是' if r.get('opened') else '否'} |")
    computer=report.get('computer') or {}
    lines+=['','## 电脑环境','']
    if computer:
        lines.append(f"- 系统：{computer.get('OS')} {computer.get('Version')}（内部版本 {computer.get('Build')}，{computer.get('Architecture')}）")
        lines.append(f"- 电脑：{computer.get('Maker')} {computer.get('Model')}，内存 {computer.get('RAM_GB')} GB")
        lines.append('- 处理器：'+'；'.join(f"{c.get('Name')}（{c.get('NumberOfCores')} 核 {c.get('NumberOfLogicalProcessors')} 线程）" for c in computer.get('CPU') or []))
        lines.append('- 显卡与当前显示：'+'；'.join(f"{g.get('Name')}，{g.get('CurrentHorizontalResolution')}×{g.get('CurrentVerticalResolution')} @ {g.get('CurrentRefreshRate')} Hz" for g in computer.get('GPU') or []))
    python=report.get('python') or {}
    lines.append(f"- Python {python.get('python')}，OpenCV {python.get('opencv')}，numpy {python.get('numpy')}，pygrabber {python.get('pygrabber')}")
    lines+=['','## 出错与建议','']
    problems=list(report.get('errors') or [])
    for role,rows in single.items():
        problems+=[{'step':f"{TITLE[role]} {r['backend']} {mode_text(r.get('requested'))}",'error':r.get('error',''),'hint':'把 `jobs` 文件夹里对应子文件夹的 `stderr.txt` 一起发回。'}
                   for r in rows if r.get('crashed')]
    lines+=[f"- **{p['step']}：**{p['error']} 建议：{p['hint']}" for p in problems] or ['- 没有出错。']
    return '\n'.join(lines)+'\n'


def one_test(job,mode):
    """One camera, one mode; the row says what was asked, what came back and what was measured."""
    try:row,frame=run_camera(job['index'],job['backend'],mode,job['seconds'])
    except Exception as error:row={'backend':job['backend'],'index':job['index'],'opened':False,'requested':list(mode) if mode else None,'error':repr(error)};frame=None
    row['accepted']=bool(row.get('opened')) and accepted(row)
    if frame is not None and row['accepted'] and tuple(mode or ())==TARGET[job['role']] and job.get('save_frame'):
        try:cv2.imwrite(job['save_frame'],frame)
        except Exception:pass
    return row


def thumbnail(index,backend,warm=.6):
    """A small normalised grey image from a camera opened in its default mode, with the frame size.

    Only the 32x32 picture is kept, in memory, to tell cameras apart; no frame is written anywhere.
    """
    cap,info=open_camera(index,BACKENDS[backend],None)
    if cap is None:return None
    try:
        ok,frame=cap.read();start=time.perf_counter()
        while ok and time.perf_counter()-start<warm:ok,frame=cap.read()   # let the exposure settle
        if not ok or frame is None:return None
        small=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(32,32),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        small-=small.mean();norm=float(np.linalg.norm(small))
        return {'size':[frame.shape[1],frame.shape[0]],'image':small/(norm if norm>1e-6 else 1.)}
    finally:safe_release(cap)


def map_msmf(indices,count):
    """Which Media Foundation index is which DirectShow device, for the devices in ``indices``.

    The two backends number cameras independently, so the same number can be different cameras.
    The default frame size tells cameras apart first; the picture settles it when two cameras share
    a size, because a camera seen through both backends gives nearly the same image and two
    cameras usually do not. An entry with ``msmf_index`` None could not be matched.
    """
    dshow={i:thumbnail(i,'DSHOW') for i in indices}
    msmf={}
    for j in range(min(count,8)):   # a number that will not open, a virtual camera that is off, is left out
        shot=thumbnail(j,'MSMF')
        if shot is not None:msmf[j]=shot
    out={}
    for i in indices:
        mine=dshow.get(i)
        if mine is None:continue
        same=[j for j,shot in msmf.items() if shot['size']==mine['size']]
        scored=sorted(((float(mine['image']@msmf[j]['image']),j) for j in same or msmf),reverse=True)
        if not scored:out[i]={'msmf_index':None,'how':'Media Foundation 一个相机也打不开'};continue
        best,second=scored[0],(scored[1] if len(scored)>1 else (0.,None))
        if same and len(same)==1:out[i]={'msmf_index':best[1],'how':f'默认分辨率相同且唯一（{mine["size"][0]}×{mine["size"][1]}），画面相似度 {best[0]:.2f}'}
        elif best[0]>=.8 and best[0]-second[0]>=.05:out[i]={'msmf_index':best[1],'how':f'画面相似度 {best[0]:.2f}，次高 {second[0]:.2f}'}
        else:out[i]={'msmf_index':None,'how':f'对应关系不确定：最像的是 Media Foundation 序号 {best[1]}，相似度 {best[0]:.2f}'}
    for i,entry in out.items():   # two cameras that ended on one index are not settled either
        if entry['msmf_index'] is not None and sum(e['msmf_index']==entry['msmf_index'] for e in out.values())>1:
            entry.update(msmf_index=None,how=entry['how']+'，但另一台相机也对应到这个序号')
    return out


def worker(job):
    """One job in this process."""
    kind=job['kind']
    if kind=='single':return [one_test(job,mode) for mode in [None,*job['modes']]]
    if kind=='pair':return pair_test(job['plan'],job['indices'],job['modes'],job['seconds'])
    if kind=='look':return run_camera(job['index'],'DSHOW',None,1.)[0]
    if kind=='enumerate':return list(directshow_devices())
    if kind=='map':return map_msmf(job['indices'],job['count'])
    return {'error':f'unknown job {kind!r}'}


def run_child(request,result):
    """Write the result to ``result`` as the job goes, so a crash keeps what finished before it."""
    job=json.loads(Path(request).read_text(encoding='utf8'))
    def write(value):Path(result).write_text(json.dumps(value,ensure_ascii=False,default=str),encoding='utf8')
    try:
        if job['kind']=='single':
            rows=[]
            for mode in [None,*job['modes']]:rows.append(one_test(job,mode));write(rows)
        else:write(worker(job))
    except Exception as error:write({'error':repr(error),'crashed':True})


def run_job(job,output):
    """Run one job and return its result.

    Each job normally runs in a child process: a camera driver can take a process down, and that
    must cost one test rather than the report. The request, the result and anything the child
    printed are kept in a folder inside the report, for whoever looks into a failure.
    """
    (output/'jobs').mkdir(exist_ok=True)   # every job keeps its request, result and what the child printed
    folder=Path(tempfile.mkdtemp(prefix=f"{job['kind']}_",dir=output/'jobs'));request=folder/'request.json';result=folder/'result.json'
    request.write_text(json.dumps(job,ensure_ascii=False),encoding='utf8')
    if WORKERS=='in process':run_child(request,result)
    else:
        done=None
        try:
            done=subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--job',str(request),'--result',str(result)],capture_output=True,timeout=JOB_TIMEOUT)
            (folder/'stderr.txt').write_bytes(done.stderr[-20000:])
        except subprocess.TimeoutExpired as error:(folder/'stderr.txt').write_bytes((error.stderr or b'')[-20000:])
    if result.exists():return json.loads(result.read_text(encoding='utf8'))
    return {'error':'the child process ended without a result'+(f' (exit code {done.returncode})' if done else ' (timed out)'),'crashed':True}


def probe(args,output):
    """Run every step that can run; each failure is recorded instead of stopping the rest, and the
    report on disk is brought up to date after every step."""
    report={'created':datetime.now().isoformat(timespec='seconds'),'backends':[b.strip() for b in args.backends.split(',') if b.strip()],'errors':[]}
    def failed(step,error,hint):report['errors'].append({'step':step,'error':error,'hint':hint})
    def save():
        (output/'probe_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=1,default=str),encoding='utf8')
        (output/'probe_report.md').write_text(markdown(report),encoding='utf8')
    report.update(roles={'scene':None,'eye':None},single={},pair=[]);save()

    print('1/5 读取电脑信息 …',flush=True)
    report['computer'],error=computer_info()
    if error:failed('电脑信息',error,'不影响其余测试；请手动记下电脑型号和系统版本。')
    report['python']={'python':platform.python_version(),'opencv':cv2.__version__,'numpy':np.__version__}
    try:report['python']['pygrabber']=importlib.metadata.version('pygrabber')
    except importlib.metadata.PackageNotFoundError:report['python']['pygrabber']='未安装'
    (output/'computer.txt').write_text(json.dumps(report['computer'],ensure_ascii=False,indent=2),encoding='utf8');save()

    print('2/5 列出相机和 USB 设备 …',flush=True)
    if args.skip_pnp:report['pnp']=None
    else:
        report['pnp'],error=pnp_devices()
        if error:failed('列出 USB 设备',error,'PowerShell 可能被安全软件或组策略拦了；在设备管理器里把“照相机”和“通用串行总线控制器”两项截图。')
    (output/'pnp_usb.txt').write_text(json.dumps(report['pnp'],ensure_ascii=False,indent=1) if report['pnp'] else '未列出。',encoding='utf8');save()

    print('3/5 枚举采集格式 …',flush=True)
    listed=run_job({'kind':'enumerate'},output)
    report['devices'],error=(listed[0],listed[1]) if isinstance(listed,list) and len(listed)==2 else (None,str(listed))
    if error or not isinstance(report['devices'],list):
        failed('枚举相机格式',error or '枚举没有返回设备列表','运行 py -m pip install pygrabber 后重跑；没有它时只能按已知模式试开序号 0–2。')
        report['devices']=[{'index':i,'name':None,'current_size':None,'formats':None,'error':None} for i in range(3)]
    report['ffmpeg']=ffmpeg_formats(report['devices'])
    if report['ffmpeg'] is not None:(output/'ffmpeg_formats.txt').write_text(report['ffmpeg'],encoding='utf8')
    observed={}
    for device in report['devices']:
        if device.get('formats') is None and not device.get('error'):
            looked=run_job({'kind':'look','index':device['index']},output)
            if isinstance(looked,dict) and (looked.get('read_back') or {}).get('width'):observed[device['index']]=looked['read_back']['width']
    report['usb_ids']={r['Name']:hardware_id(r['InstanceId']) for r in report['pnp'] or [] if hardware_id(r.get('InstanceId'))}
    scene,eye=identify(report['devices'],args.scene_index,args.eye_index,observed,report['usb_ids'])
    report['roles']={'scene':scene,'eye':eye}
    wanted=sorted({d['index'] for d in (scene,eye) if d is not None})
    report['msmf']=run_job({'kind':'map','indices':wanted,'count':len(report['devices'])},output) if wanted and 'MSMF' in report['backends'] else {}
    if not isinstance(report['msmf'],dict):report['msmf']={}
    save()

    print('4/5 逐路试开 …',flush=True)
    for role,device in (('scene',scene),('eye',eye)):
        if device is None:continue
        rows=[]
        for backend in report['backends']:
            match=report['msmf'].get(str(device['index']),{}) if backend=='MSMF' else {}
            if backend=='MSMF' and match.get('msmf_index') is None:
                rows.append({'backend':backend,'index':None,'opened':False,'requested':None,'accepted':False,'skipped':True,
                             'error':'Media Foundation 的相机序号没能对应上：'+match.get('how','没有做对应')+'。'});continue
            index=match['msmf_index'] if backend=='MSMF' else device['index']
            job={'kind':'single','role':role,'index':index,'backend':backend,'modes':modes_for(device,role),'seconds':args.seconds,
                 'save_frame':str(output/f'frame_{role}.jpg') if args.save_frame else None}
            print(f"    {TITLE[role]} {backend}：默认模式和 {len(job['modes'])} 个模式 …",flush=True)
            done=run_job(job,output)
            rows+=done if isinstance(done,list) else [{'backend':backend,'index':device['index'],'opened':False,'requested':None,'accepted':False,'crashed':True,'error':done.get('error')}]
        report['single'][role]=rows;save()

    print('5/5 双路同时采集 …',flush=True)
    modes={(role,backend):best_mode(report['single'].get(role,[]),backend,role) for role in ('scene','eye') for backend in report['backends']}
    if scene is None or eye is None:report['why_no_pair']='没有识别出两路相机。'
    elif args.skip_pair:report['why_no_pair']='用了 --skip-pair。'
    elif scene['index']==eye['index'] and not args.allow_same_device:report['why_no_pair']='两个角色指向同一台设备：确实只有一路相机可用，或者另一台是没在运行的虚拟摄像头。'
    else:
        for plan in PAIR_PLANS:
            if plan[0] not in report['backends'] or plan[1] not in report['backends']:continue
            chosen={'scene':modes.get(('scene',plan[0])),'eye':modes.get(('eye',plan[1]))};label=f'场景 {plan[0]}，眼 {plan[1]}，{plan[2]}'
            numbers={role:{backend:device['index'] if backend=='DSHOW' else report['msmf'].get(str(device['index']),{}).get('msmf_index') for backend in plan[:2]}
                     for role,device in (('scene',scene),('eye',eye))}
            if any(number is None for per_camera in numbers.values() for number in per_camera.values()):
                report['pair'].append({'plan':label,'skipped':True,'error':'Media Foundation 的相机序号没能对应上','verdict':'跳过：Media Foundation 的相机序号没能对应上'});save();continue
            print(f'    {label} …',flush=True)
            done=run_job({'kind':'pair','plan':list(plan),'indices':numbers,'modes':chosen,'seconds':args.pair_seconds},output)
            test=done if isinstance(done,dict) and 'scene' in done else {'crashed':True,'error':done.get('error') if isinstance(done,dict) else repr(done)}
            test.setdefault('plan',label);test['verdict']=pair_verdict(test)
            report['pair'].append(test);save()
    if report.get('why_no_pair'):print('    跳过：'+report['why_no_pair'],flush=True)
    save()
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output',default=None,help='新建的报告文件夹')
    parser.add_argument('--seconds',type=float,default=2.,help='每个单路测试的读取时长，秒（默认 2）')
    parser.add_argument('--pair-seconds',type=float,default=6.,help='每个双路测试的读取时长，秒（默认 6）')
    parser.add_argument('--backends',default='DSHOW,MSMF',help='逗号分隔，可选 DSHOW、MSMF')
    parser.add_argument('--scene-index',type=int,default=None,help='场景相机的 DirectShow 序号，自动识别不对时用')
    parser.add_argument('--eye-index',type=int,default=None,help='眼相机的 DirectShow 序号')
    parser.add_argument('--skip-pnp',action='store_true',help='不列出 USB 设备')
    parser.add_argument('--skip-pair',action='store_true',help='不做双路同时采集')
    parser.add_argument('--save-frame',action='store_true',help='每路相机各存一帧画面到报告文件夹（默认不存）')
    parser.add_argument('--allow-same-device',action='store_true',help='两个角色指向同一台设备时也做双路测试（测试脚本时用）')
    parser.add_argument('--job',default=None,help=argparse.SUPPRESS)   # internal: one job, run by run_job in a child process
    parser.add_argument('--result',default=None,help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(errors='replace')
    if args.job:return run_child(args.job,args.result)
    if args.output is None:parser.error('--output is required')
    if platform.system()!='Windows':sys.exit('This probe only runs on Windows.')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    print('探测开始，约三到五分钟，期间相机的指示灯会亮。画面不会保存，也不会上传。',flush=True)
    report=probe(args,output)
    text=markdown(report)
    print();print(text.split('## 设备与 USB 连接')[0].strip());print(f'报告已写入 {output.resolve()}')
    return report


if __name__=='__main__':
    main()
