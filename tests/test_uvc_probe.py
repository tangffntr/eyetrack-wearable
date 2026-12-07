import importlib.util
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pytest



def load_probe():
    path=Path(__file__).resolve().parents[1]/'tools/uvc_probe/probe_uvc_cameras.py'
    spec=importlib.util.spec_from_file_location('probe_uvc_cameras',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


probe=load_probe()


class ClosedCamera:
    def isOpened(self):return False
    def release(self):pass


class FakeCamera:
    """A camera that delivers a frame every 1/fps seconds. ``queue`` makes it hand out frames as fast
    as they are asked for while its clock still advances one frame per read, like a driver with a
    queue; ``latency`` is how old each frame is when it arrives."""
    opened=[]
    def __init__(self,index,backend,fps,width,height,queue=False,latency=0.):
        self.interval=1/fps;self.size=(height,width);self.queue=queue;self.latency=latency;self.number=index
        self.origin=time.perf_counter();self.next=self.origin;self.pos=0.;self.set_calls=[];self.released=False
    def isOpened(self):return True
    def getBackendName(self):return 'FAKE'
    def set(self,prop,value):self.set_calls.append(prop);self.origin=time.perf_counter();self.next=self.origin;return True
    def get(self,prop):
        return {cv2.CAP_PROP_POS_MSEC:self.pos,cv2.CAP_PROP_FRAME_WIDTH:self.size[1],cv2.CAP_PROP_FRAME_HEIGHT:self.size[0],cv2.CAP_PROP_FPS:1/self.interval,
                cv2.CAP_PROP_FOURCC:cv2.VideoWriter_fourcc(*'MJPG')}.get(prop,0.)
    def read(self):
        now=time.perf_counter()
        if not self.queue:
            self.next=max(self.next+self.interval,now)
            while time.perf_counter()<self.next:time.sleep(0)   # waits for the next frame boundary; sleep() alone is too coarse on Windows
            self.pos=(self.next-self.origin-self.latency)*1000
        else:self.pos+=self.interval*1000
        height,width=self.size   # vertical stripes on the even numbers, horizontal on the odd ones
        picture=(np.broadcast_to(np.arange(width)[None,:] if self.number%2==0 else np.arange(height)[:,None],(height,width))*255//12)%256
        return True,np.dstack([picture.astype(np.uint8)]*3)
    def release(self):self.released=True


def factory(sources):
    """A stand-in for cv2.VideoCapture: index -> (fps, width, height), or None for one that will not open."""
    def camera(index,backend):
        spec=sources.get(index)
        return ClosedCamera() if spec is None else FakeCamera(index,backend,*spec)
    return camera


def test_measure_reports_the_rate_the_delay_and_queued_frames():
    fresh=FakeCamera(0,'FAKE',250.,320,240,latency=.04);fresh.set(0,0)
    measured,frame=probe.measure(fresh,.1,t_zero=time.perf_counter())
    assert measured['fps']==pytest.approx(250.,rel=.08) and measured['frames']>15 and measured['sizes']=={'320x240':measured['frames']}
    assert measured['interval_ms']['median']==pytest.approx(4.,abs=.6) and measured['read_back']['fourcc']=='MJPG' and frame.shape==(240,320,3)
    assert measured['device_delay_ms']['median']==pytest.approx(40.,abs=8.) and abs(measured['after_pause_ms']['lags'][0])<3.
    # A queue: after a pause the first frames are older than the wall clock says they should be.
    queued=FakeCamera(0,'FAKE',250.,320,240,queue=True)
    measured,_=probe.measure(queued,.03,pause=.05)
    assert 30.<measured['after_pause_ms']['lags'][0]<65. and measured['after_pause_ms']['lags'][0]>measured['after_pause_ms']['lags'][-1]
    assert probe.measure(FakeCamera(0,'FAKE',250.,320,240),0.)[0]['fps'] is None and probe.meets_rate({'fps':29.,'requested':None})


def test_the_requested_mode_is_set_in_the_right_order_and_read_back(monkeypatch):
    monkeypatch.setattr(probe,'CAMERA',factory({0:(30.,1920,1080)}))
    cap,info=probe.open_camera(0,cv2.CAP_DSHOW,(1920,1080,30.,'MJPG'))
    assert info['opened'] and info['requested']==[1920,1080,30.,'MJPG'] and cap.set_calls==[cv2.CAP_PROP_FOURCC,cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FPS]
    cap.release()
    monkeypatch.setattr(probe,'CAMERA',factory({}))
    cap,info=probe.open_camera(3,cv2.CAP_MSMF)
    assert cap is None and info=={'open_ms':info['open_ms'],'opened':False}
    assert probe.fourcc_text(cv2.VideoWriter_fourcc(*'MJPG'))=='MJPG' and probe.fourcc_text(0)==''


def test_cameras_are_told_apart_and_the_right_modes_are_tried():
    scene={'index':0,'name':'scene','current_size':[1920,1080],'formats':[['MJPG',1920,1080,30.,30.],['MJPG',1280,720,120.,120.],['YUY2',640,480,30.,30.]],'error':None}
    eye={'index':1,'name':'eye','current_size':[320,240],'formats':[['MJPG',320,240,120.,120.],['MJPG',320,240,60.,60.],['MJPG',320,240,30.,30.],['YUY2',320,240,30.,30.],['MJPG',640,480,30.,30.]],'error':None}
    idle={'index':2,'name':'virtual','current_size':None,'formats':None,'error':'ValueError()'}
    devices=[eye,scene,idle]
    chosen_scene,chosen_eye=probe.identify(devices,None,None,{})
    assert chosen_scene is scene and chosen_eye is eye
    assert probe.identify(devices,2,0,{})==(idle,scene)
    # Without a format listing the width seen when opened decides.
    unknown=[{'index':i,'name':None,'formats':None,'error':None} for i in range(3)]
    assert probe.identify(unknown,None,None,{0:1280,1:1920})[0]['index']==1 and probe.identify(unknown,None,None,{0:1280,1:1920})[1]['index']==0
    assert probe.identify(unknown,None,None,{})==(None,None)
    # The recorded mode first, then the other rates and formats of that size, then neighbouring sizes.
    assert probe.modes_for(eye,'eye')==[(320,240,120.,'MJPG'),(320,240,60.,'MJPG'),(320,240,30.,'MJPG'),(320,240,30.,'YUY2')]
    assert probe.modes_for(scene,'scene')==[(1920,1080,30.,'MJPG'),(1280,720,120.,'MJPG')]
    assert probe.modes_for(unknown[0],'eye')==[(320,240,120.,'MJPG'),(320,240,60.,'MJPG'),(320,240,30.,'MJPG')]
    # RGB24 is five characters, not a value that can be asked for; and the reported pixel format
    # cannot be trusted, so only the size tells whether a request was honoured.
    webcam={'index':0,'formats':[['MJPG',1280,720,30.,30.],['RGB24',320,240,30.,30.],['YUY2',320,240,30.,30.]]}
    assert 'RGB24' not in [m[3] for m in probe.modes_for(webcam,'eye')] and (320,240,30.,'YUY2') in probe.modes_for(webcam,'eye')
    assert probe.accepted({'requested':[320,240,120.,'MJPG'],'read_back':{'width':320,'height':240,'fourcc':'YUY2'}})
    assert not probe.accepted({'requested':[1920,1080,30.,'MJPG'],'read_back':{'width':1280,'height':720}}) and probe.accepted({'requested':None})


def test_two_cameras_at_once_and_the_verdict(monkeypatch):
    target={'scene':list(probe.SCENE_TARGET),'eye':list(probe.EYE_TARGET)};indices={'scene':{'DSHOW':0,'MSMF':0},'eye':{'DSHOW':1,'MSMF':1}}
    monkeypatch.setattr(probe,'CAMERA',factory({0:(29.9,1920,1080),1:(119.,320,240)}))
    test=probe.pair_test(probe.PAIR_PLANS[0],indices,target,.3)
    assert test['scene']['fps']==pytest.approx(29.9,abs=1.) and test['eye']['fps']==pytest.approx(119.,abs=3.) and probe.pair_verdict(test)=='两路都达到请求的帧率'
    assert test['scene']['read_back']['width']==1920 and test['eye']['read_back']['height']==240
    monkeypatch.setattr(probe,'CAMERA',factory({0:(29.9,1920,1080),1:(70.,320,240)}))
    test=probe.pair_test(probe.PAIR_PLANS[2],indices,target,.3)
    assert probe.pair_verdict(test)=='两路都能读，但帧率低于请求值'
    # The order is in the plan: the second camera opens only once the first one has.
    order=[];inner=factory({0:(29.9,1920,1080),1:(119.,320,240)})
    def camera(index,backend):order.append(index);return inner(index,backend)
    monkeypatch.setattr(probe,'CAMERA',camera)
    probe.pair_test(probe.PAIR_PLANS[1],indices,target,.05)
    assert order==[1,0]
    monkeypatch.setattr(probe,'CAMERA',factory({0:(29.9,1920,1080)}))
    assert probe.pair_verdict(probe.pair_test(probe.PAIR_PLANS[0],indices,target,.05))=='至少一路打不开'


def test_best_mode_keeps_the_recorded_mode_when_it_ran():
    rows=[{'backend':'DSHOW','requested':[1920,1080,30.,'MJPG'],'accepted':True,'fps':29.5},{'backend':'DSHOW','requested':[1280,720,120.,'MJPG'],'accepted':True,'fps':119.},
          {'backend':'MSMF','requested':[1920,1080,30.,'MJPG'],'accepted':True,'fps':12.},{'backend':'MSMF','requested':[1280,720,120.,'MJPG'],'accepted':True,'fps':60.}]
    assert probe.best_mode(rows,'DSHOW','scene')==[1920,1080,30.,'MJPG']
    # On MSMF the recorded mode ran too slowly, so the fastest one that ran is used instead.
    assert probe.best_mode(rows,'MSMF','scene')==[1280,720,120.,'MJPG'] and probe.best_mode([r for r in rows if r['backend']=='DSHOW'],'MSMF','scene') is None


def fake_world(monkeypatch,sources,devices):
    monkeypatch.setattr(probe,'CAMERA',factory(sources));monkeypatch.setattr(probe,'PAUSE_S',.01);monkeypatch.setattr(probe,'WORKERS','in process')
    monkeypatch.setattr(probe,'directshow_devices',lambda:(devices,None))
    monkeypatch.setattr(probe,'computer_info',lambda:({'OS':'Windows 11','Version':'10.0','Build':'1','Architecture':'64','Maker':'M','Model':'X','RAM_GB':16.,'CPU':[],'GPU':[]},None))
    monkeypatch.setattr(probe,'ffmpeg_formats',lambda devices:None)
    monkeypatch.setattr(probe,'pnp_devices',lambda:([{'Name':'USB Camera','Class':'Camera','Status':'OK','InstanceId':'USB\\VID_1234&PID_5678&MI_00\\1','parents':['USB Video','Generic USB Hub','USB Root Hub']},
                                                     {'Name':'Generic USB Hub','Class':'USB','Status':'OK','InstanceId':'USB\\VID_0451&PID_1','parents':['USB Root Hub']}],None))


@pytest.mark.skipif(platform.system()!='Windows',reason='the probe is Windows only')
def test_the_whole_probe_with_two_cameras(tmp_path,monkeypatch):
    scene={'index':0,'name':'scene','current_size':[1920,1080],'formats':[['MJPG',1920,1080,30.,30.]],'error':None}
    eye={'index':1,'name':'eye','current_size':[320,240],'formats':[['MJPG',320,240,120.,120.]],'error':None}
    fake_world(monkeypatch,{0:(29.9,1920,1080),1:(119.,320,240)},[scene,eye])
    report=probe.main(['--output',str(tmp_path/'report'),'--seconds','.1','--pair-seconds','.2','--save-frame'])
    assert report['roles']['scene']==scene and report['roles']['eye']==eye and len(report['pair'])==4
    assert {t['verdict'] for t in report['pair']}=={'两路都达到请求的帧率'} and not report['errors']
    assert [r['requested'] for r in report['single']['scene']]==[None,[1920,1080,30.,'MJPG']]*2 and all(r['accepted'] for r in report['single']['scene'])
    saved=json.loads((tmp_path/'report/probe_report.json').read_text(encoding='utf8'))
    assert saved['pair'][0]['plan']=='场景 DSHOW，眼 DSHOW，scene first' and saved['ffmpeg'] is None
    text=(tmp_path/'report/probe_report.md').read_text(encoding='utf8')
    assert '结论速览' in text and '两路都达到请求的帧率' in text and 'USB Camera' in text and '1234:5678' in text and '没有出错' in text
    assert (tmp_path/'report/pnp_usb.txt').exists() and (tmp_path/'report/computer.txt').exists()
    # Saving a frame is optional: one picture per camera, only when asked for.
    assert (tmp_path/'report/frame_scene.jpg').exists() and (tmp_path/'report/frame_eye.jpg').exists()
    output=tmp_path/'again'
    report=probe.main(['--output',str(output),'--seconds','.05','--pair-seconds','.05','--skip-pnp'])
    assert not list(output.glob('*.jpg')) and report['pnp'] is None


@pytest.mark.skipif(platform.system()!='Windows',reason='the probe is Windows only')
def test_one_camera_or_a_failing_step_is_reported_not_fatal(tmp_path,monkeypatch):
    # Only the eye camera is there: no two-camera test, and the report says why.
    eye={'index':0,'name':'eye','current_size':[320,240],'formats':[['MJPG',320,240,120.,120.]],'error':None}
    virtual={'index':1,'name':'virtual','current_size':None,'formats':None,'error':'ValueError()'}
    fake_world(monkeypatch,{0:(119.,320,240)},[eye,virtual])
    report=probe.main(['--output',str(tmp_path/'a'),'--seconds','.05','--pair-seconds','.05','--skip-pnp'])
    assert report['roles']['eye']==eye and report['roles']['scene'] is None and report['pair']==[] and '没有识别出两路相机' in report['why_no_pair']
    assert '没有做双路测试' in (tmp_path/'a/probe_report.md').read_text(encoding='utf8')
    # Nothing can be listed: the probe still tries the first three device numbers and writes a report.
    monkeypatch.setattr(probe,'directshow_devices',lambda:(None,'pygrabber is not installed or failed to import: ImportError()'))
    monkeypatch.setattr(probe,'computer_info',lambda:(None,'PowerShell could not run: OSError()'))
    report=probe.main(['--output',str(tmp_path/'b'),'--seconds','.05','--skip-pair','--backends','DSHOW'])
    assert {e['step'] for e in report['errors']}=={'电脑信息','枚举相机格式'} and report['roles']['scene'] is None and report['roles']['eye']['index']==0
    # The same device asked to play both parts is refused unless told otherwise.
    monkeypatch.setattr(probe,'directshow_devices',lambda:([eye],None))
    report=probe.main(['--output',str(tmp_path/'c'),'--seconds','.05','--pair-seconds','.05','--skip-pnp','--scene-index','0','--eye-index','0'])
    assert report['pair']==[] and '同一台设备' in report['why_no_pair']
    report=probe.main(['--output',str(tmp_path/'d'),'--seconds','.05','--pair-seconds','.05','--skip-pnp','--scene-index','0','--eye-index','0','--allow-same-device','--backends','MSMF'])
    assert len(report['pair'])==1 and report['pair'][0]['verdict']=='两路都达到请求的帧率'


@pytest.mark.skipif(platform.system()!='Windows',reason='PowerShell listings are Windows only')
def test_the_windows_listings_run_on_this_machine():
    computer,error=probe.computer_info()
    assert error is None and ('OS' in computer or 'CPU' in computer)
    rows,error=probe.pnp_devices()
    assert error is None and rows and all('parents' in r for r in rows)


def test_each_job_normally_runs_in_a_child_process_and_a_crash_is_recorded(tmp_path,monkeypatch):
    # The real thing: a child process runs one job and hands its result back through a file.
    done=probe.run_job({'kind':'enumerate'},tmp_path)
    assert isinstance(done,list) and len(done)==2 and (done[0] is None or isinstance(done[0],list)) and (done[1] is None or 'pygrabber' in done[1])
    folder=next((tmp_path/'jobs').glob('enumerate_*'));assert (folder/'request.json').exists() and (folder/'result.json').exists()
    # A driver that takes the child down costs that one test, and nothing else.
    class Crashed:
        returncode=127;stderr=b''
    monkeypatch.setattr(probe.subprocess,'run',lambda *a,**k:Crashed())
    done=probe.run_job({'kind':'pair'},tmp_path)
    assert done['crashed'] and '127' in done['error']
    monkeypatch.setattr(probe,'WORKERS','in process');monkeypatch.setattr(probe,'pair_test',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('driver gone')))
    fake_world(monkeypatch,{},[{'index':0,'name':'a','formats':[['MJPG',1920,1080,30.,30.]],'error':None},{'index':1,'name':'b','formats':[['MJPG',320,240,120.,120.]],'error':None}])
    monkeypatch.setattr(probe,'WORKERS','in process');monkeypatch.setattr(probe,'pair_test',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('driver gone')))
    report=probe.main(['--output',str(tmp_path/'report'),'--seconds','.05','--pair-seconds','.05','--skip-pnp','--backends','DSHOW'])
    assert len(report['pair'])==2 and all(t['crashed'] and 'driver gone' in t['error'] and t['verdict']=='测试本身出错' for t in report['pair'])
    assert '出错：' in (tmp_path/'report/probe_report.md').read_text(encoding='utf8')


def test_media_foundation_numbers_are_matched_to_directshow_devices(monkeypatch):
    # Different default sizes settle it at once.
    monkeypatch.setattr(probe,'CAMERA',factory({0:(30.,1920,1080),1:(60.,320,240)}))
    matched=probe.map_msmf([0,1],2)
    assert [matched[i]['msmf_index'] for i in (0,1)]==[0,1] and all('唯一' in matched[i]['how'] for i in (0,1))
    # The same size and the same picture everywhere: nothing can be told apart, and nothing is claimed.
    same=factory({0:(30.,1280,720),1:(60.,1280,720)})
    class Blank:
        def __init__(self,index,backend):self.inner=same(index,backend)
        def __getattr__(self,name):return getattr(self.inner,name)
        def read(self):self.inner.pos+=1000.;return True,np.zeros((720,1280,3),np.uint8)
    monkeypatch.setattr(probe,'CAMERA',Blank)
    matched=probe.map_msmf([0,1],2)
    assert [matched[i]['msmf_index'] for i in (0,1)]==[None,None] and '不确定' in matched[0]['how']
    # A number that will not open on one backend is simply left out of the comparison.
    def half(index,backend):
        if backend==cv2.CAP_DSHOW:return factory({0:(30.,1920,1080),1:(60.,320,240)})(index,backend)
        return ClosedCamera() if index==1 else factory({0:(30.,1920,1080)})(index,backend)
    monkeypatch.setattr(probe,'CAMERA',half)
    assert probe.map_msmf([0],2)[0]['msmf_index']==0
    # The same size, different pictures, and the other backend numbers the cameras the other way round.
    reversed_=lambda index,backend:factory({0:(30.,1280,720),1:(60.,1280,720)})(index if backend==cv2.CAP_DSHOW else 1-index,backend)
    monkeypatch.setattr(probe,'CAMERA',reversed_)
    matched=probe.map_msmf([0,1],2)
    assert [matched[i]['msmf_index'] for i in (0,1)]==[1,0] and '画面相似度' in matched[0]['how']


def test_unmatched_numbers_skip_the_media_foundation_tests(tmp_path,monkeypatch):
    scene={'index':0,'name':'scene','current_size':[1920,1080],'formats':[['MJPG',1920,1080,30.,30.]],'error':None}
    eye={'index':1,'name':'eye','current_size':[320,240],'formats':[['MJPG',320,240,120.,120.]],'error':None}
    fake_world(monkeypatch,{0:(29.9,1920,1080),1:(119.,320,240)},[scene,eye])
    monkeypatch.setattr(probe,'map_msmf',lambda indices,count:{i:{'msmf_index':None,'how':'对应关系不确定'} for i in indices})
    report=probe.main(['--output',str(tmp_path/'report'),'--seconds','.05','--pair-seconds','.05','--skip-pnp'])
    assert all(r['skipped'] and r['index'] is None for r in report['single']['scene'] if r['backend']=='MSMF')
    assert [t['verdict'][:2] for t in report['pair']]==['两路','两路','跳过','跳过'] and report['pair'][0]['scene']['index']==0 and report['pair'][0]['eye']['index']==1
    text=(tmp_path/'report/probe_report.md').read_text(encoding='utf8')
    assert 'Media Foundation 序号 没有对应上' in text and '跳过' in text


def test_the_known_cameras_are_recognised_ahead_of_a_laptops_own_camera():
    laptop={'index':0,'name':'Integrated Camera','formats':[['MJPG',1920,1080,30.,30.]],'error':None}
    scene={'index':1,'name':'HBVCAM Camera','formats':[['MJPG',1920,1080,30.,30.],['MJPG',1280,720,30.,30.]],'error':None}
    eye={'index':2,'name':'USB Camera','formats':[['MJPG',320,240,120.,120.],['MJPG',640,480,30.,30.]],'error':None}
    # A laptop camera that also offers 1080p comes first in the list; the known camera still wins.
    assert probe.identify([laptop,scene,eye],None,None,{})==(scene,eye)
    # The USB number counts even when a camera is listed under another name, whatever the order.
    renamed=[dict(scene,name='Camera A'),dict(eye,name='Camera B')]
    usb={'Camera A':'0BDA:0567','Camera B':'0C45:6366'}
    assert probe.identify(renamed,None,None,{},usb)==(renamed[0],renamed[1]) and probe.identify(renamed[::-1],None,None,{},usb)==(renamed[0],renamed[1])
    # A name that fits but formats that do not are not enough.
    lookalike={'index':0,'name':'USB Camera','formats':[['MJPG',1280,720,30.,30.]],'error':None}
    assert probe.identify([scene,lookalike],None,None,{})==(scene,lookalike) and probe.identify([laptop,lookalike],None,None,{})==(laptop,lookalike)
    assert probe.identify([laptop,scene,eye],0,2,{})==(laptop,eye)
