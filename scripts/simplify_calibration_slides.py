"""Create a shorter copy while retaining the original target geometry and styling."""
from pathlib import Path
from copy import deepcopy
import csv
import hashlib
import json
import zipfile

from lxml import etree as E
from pptx import Presentation
from pptx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'calibration/mapping_calibration_20261205'
OUT=ROOT/'calibration/mapping_calibration_short_20261205'
NAME='场景注视映射标定_精简版.pptx'


def replace_text(slide, mapping):
    for shape in slide.shapes:
        if not shape.has_text_frame:continue
        for p in shape.text_frame.paragraphs:
            if p.text in mapping:
                p.runs[0].text=mapping[p.text]
                for run in list(p.runs)[1:]:p._p.remove(run._r)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    original=SOURCE/'场景注视映射标定_含录制引导.pptx'
    source_hash=hashlib.sha256(original.read_bytes()).hexdigest()
    manifest=json.loads((SOURCE/'target_manifest.json').read_text(encoding='utf8'))
    prs=Presentation(original)
    # Reuse existing pages; one calibration round and shorter validation/demo.
    selected=[1,2,4,7,8,9,10,11,*range(13,22),32,*range(33,38),38,*range(39,43),47,52,54]
    keep=set(selected)
    for i in range(len(prs.slides)-1,-1,-1):
        if i+1 not in keep:
            node=prs.slides._sldIdLst[i]
            prs.part.drop_rel(node.get(qn('r:id')))
            prs.slides._sldIdLst.remove(node)
    mapping={
        '前6页手动阅读；第7页是录制开始入口':'前3页手动阅读；第4页启动录制',
        '按一次右方向键开始，之后约3分22秒自动播放':'按一次右方向键开始，自动播放94秒',
        '使用说明  1 / 6':'使用说明  1 / 3',
        '录制准备  2 / 6':'录制准备  2 / 3',
        '佩戴者引导  4 / 6':'佩戴者引导  3 / 3',
        '标定和验证各停留4秒，不追读角落阶段编号':'标定每点4秒；验证每点3秒，只看中心',
        '完成这五个目标后再停止录制。':'看中心4秒后，等结束页再停止录制。',
        '每个位置停留5秒。':'四个位置各停留5秒。',
    }
    rows=[];elapsed=0.
    for index,(slide,old) in enumerate(zip(prs.slides,selected),1):
        row=deepcopy(manifest['slides'][old-1]);row['source_slide']=old;row['slide']=index
        duration=row['duration_s']
        if old==11:duration=5
        elif old in (32,38):duration=4
        elif old in range(33,38):duration=3
        elif old==47:duration=3
        row['duration_s']=duration
        row['planned_start_s']=elapsed if duration!='' else ''
        row['planned_end_s']=elapsed+duration if duration!='' else ''
        if duration!='':elapsed+=duration
        if old==52:row['target_id']='CENTER';row['role']='postcheck_repeated_center'
        replace_text(slide,mapping)
        if old in (32,38,47):
            for shape in slide.shapes:
                if shape.has_text_frame and '秒后自动继续' in shape.text:
                    replace_text(slide,{shape.text:f'{duration} 秒后自动继续'})
        if row['kind']=='target':
            for shape in slide.shapes:
                if shape.has_text_frame and ' | ' in shape.text:
                    replace_text(slide,{shape.text:f"{row['phase']}  |  {row['target_id']}  |  S{index:02d}"})
            row['notes']=(f"佩戴者：只看圆环中心小点，头部基本不动，正常眨眼。当前{row['phase']}，目标{row['target_id']}保持{duration}秒。"
                          f"全画布归一化坐标({row['x_norm']:.3f},{row['y_norm']:.3f})，不是场景像素。"
                          '操作者不要手动翻页、不要触碰眼镜。只有fit页用于拟合；验证、演示和中心复测均不参与拟合。')
        elif old==1:
            row['notes']='精简版流程：一轮九点标定36秒、五点验证15秒、演示20秒、中心复测4秒，加倒计时准备和提示共94秒。前3页手动阅读，第4页等待启动录制。完整说明见随附录制使用说明，不含语音。'
        elif old==7:
            row['notes']='现在启动手机双路录制，确认眼路与场景路都正常。将鼠标移出画布，按一次右方向键。后续94秒自动播放，不再翻页。录制可以早于目标序列；后处理以场景画面实际目标为准。'
        elif old==47:
            row['notes']='保持原姿势，不碰眼镜。接下来仅看中心4秒作粗略漂移检查，不替代完整多点复测。看到结束页再停止录制。'
        elif old==54:
            row['notes']='现在可以停止手机双路录制。保存原始MJPEG、逐帧CSV、配对表和diagnostics。记观看距离和异常。此次标定用于当前佩戴状态；摘戴或调整后重新标定。'
        elif old in (32,38):
            row['notes']=('独立验证即将开始，五点每点3秒，不参与拟合；V1至V4为未见位置，V5是中心重复检查。' if old==32 else '演示即将开始：四个目标每点5秒，不参与拟合。保持头部基本不动，只看目标中心。')+f' 本说明页{duration}秒。'
        slide.notes_slide.notes_text_frame.text=row['notes']
        transition=slide._element.find(qn('p:transition'))
        transition.set('advClick','1' if duration=='' else '0')
        if duration=='':transition.attrib.pop('advTm',None)
        else:transition.set('advTm',str(int(duration*1000)))
        rows.append(row)
    assert len(rows)==31 and elapsed==94
    OUT.mkdir(parents=True)
    prs.core_properties.title='场景注视映射标定｜精简版94秒'
    prs.save(OUT/NAME)
    manifest.update(planned_auto_duration_seconds=elapsed,slides=rows,variant='short_single_round',source_file=original.name)
    (OUT/'target_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    with (OUT/'target_manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with zipfile.ZipFile(OUT/NAME) as z:
        ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
        props=E.fromstring(z.read('ppt/presProps.xml'))
        assert props.find('p:showPr',ns).get('useTimings')=='1'
    check=Presentation(OUT/NAME)
    roles={}
    for slide,row in zip(check.slides,rows):
        assert slide.notes_slide.notes_text_frame.text
        for shape in slide.shapes:
            assert shape.left>=0 and shape.top>=0
            assert shape.left+shape.width<=check.slide_width+2 and shape.top+shape.height<=check.slide_height+2
        if row['kind']=='target':
            dot=next(s for s in slide.shapes if s.name=='fixation_center')
            assert abs((dot.left+dot.width/2)/check.slide_width-row['x_norm'])<1e-5
            assert abs((dot.top+dot.height/2)/check.slide_height-row['y_norm'])<1e-5
            roles[row['role']]=roles.get(row['role'],0)+1
        tr=slide._element.find(qn('p:transition'))
        if row['duration_s']!='':assert int(tr.get('advTm'))==row['duration_s']*1000
    assert roles['fit']==9 and roles['validation_unseen']==4 and roles['demo_not_fit']==4
    assert hashlib.sha256(original.read_bytes()).hexdigest()==source_hash
    (OUT/'validation.json').write_text(json.dumps({'slides':31,'automatic_seconds':94,'roles':roles,'coordinates_and_timing':'passed','original_preserved':True},indent=2),encoding='utf8')
    print(OUT/NAME);print('31 slides; 94 seconds; geometry/timing/notes/original preservation checks passed')

if __name__=='__main__':main()
