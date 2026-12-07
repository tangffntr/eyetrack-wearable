"""Build a self-contained, timed calibration deck and a coordinate/timing manifest."""
from pathlib import Path
import csv
import json

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'calibration' / 'mapping_calibration_20261205'
BG, INK, WHITE, MUTED = '808080', '101010', 'FFFFFF', 'E8E8E8'
FONT = 'Microsoft YaHei'
W, H = 13.333333, 7.5
P = {str(i+1):(x,y) for i,(x,y) in enumerate((
    (.15,.15),(.5,.15),(.85,.15),(.15,.5),(.5,.5),(.85,.5),(.15,.85),(.5,.85),(.85,.85)))}
V = {'V1':(.325,.325),'V2':(.675,.325),'V3':(.675,.675),'V4':(.325,.675),'V5':(.5,.5)}
rows=[]
elapsed=0.0
prs=Presentation()
prs.slide_width=Inches(W);prs.slide_height=Inches(H)
prs.core_properties.title='场景注视映射标定｜录制引导与目标序列'
prs.core_properties.subject='固定平面、同次佩戴的标定、独立验证与演示录制'
prs.core_properties.author='穿戴式眼动项目'


def text(slide,s,x,y,w,h,size=24,color=WHITE,bold=False,align=PP_ALIGN.LEFT):
    box=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=box.text_frame;tf.clear();tf.word_wrap=True
    tf.margin_left=tf.margin_right=0;tf.margin_top=tf.margin_bottom=0
    tf.vertical_anchor=MSO_ANCHOR.MIDDLE
    for i,line in enumerate(s.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment=align;p.space_after=Pt(10 if size>=20 else 0)
        r=p.add_run();r.text=line;r.font.name=FONT;r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=RGBColor.from_string(color)
    return box


def shape(slide,kind,x,y,w,h,fill,line=None,name=None):
    obj=slide.shapes.add_shape(kind,Inches(x),Inches(y),Inches(w),Inches(h))
    obj.fill.solid();obj.fill.fore_color.rgb=RGBColor.from_string(fill)
    if line:
        obj.line.color.rgb=RGBColor.from_string(line);obj.line.width=Pt(1)
    else:obj.line.fill.background()
    if name:obj.name=name
    return obj


def slide_base(phase,seconds=None,notes='',kind='instruction'):
    global elapsed
    slide=prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid();slide.background.fill.fore_color.rgb=RGBColor.from_string(BG)
    transition=OxmlElement('p:transition');transition.set('advClick','1' if seconds is None else '0')
    if seconds is not None:transition.set('advTm',str(round(seconds*1000)))
    slide._element.append(transition)
    idx=len(prs.slides)
    slide.notes_slide.notes_text_frame.text=notes or phase
    row={'slide':idx,'kind':kind,'phase':phase,'target_id':'','x_norm':'','y_norm':'','duration_s':seconds if seconds is not None else '',
         'planned_start_s':round(elapsed,3) if seconds is not None else '',
         'planned_end_s':round(elapsed+seconds,3) if seconds is not None else '',
         'role':'','notes':notes}
    if seconds is not None:elapsed+=seconds
    rows.append(row)
    return slide,row


def guide(title,lead,items,step,notes):
    slide,row=slide_base('准备说明',notes=notes)
    text(slide,step,.65,.45,12,.42,16,MUTED)
    text(slide,title,.65,1.05,12,1.,36,bold=True)
    text(slide,lead,.65,2.15,11.9,.8,25)
    for i,(a,b) in enumerate(items):
        y=3.3+i*.82
        text(slide,a,.7,y,2.1,.55,24,bold=True)
        text(slide,b,3.,y,9.5,.65,22)
    text(slide,'说明页手动翻页  →  正式序列开始后自动换页',.65,6.85,12,.3,14,MUTED)


def corner_marks(slide):
    d=.085
    for x,y,name in [(.03*W,.055*H,'TL'),(.97*W,.055*H,'TR'),(.03*W,.945*H,'BL'),(.97*W,.945*H,'BR')]:
        shape(slide,MSO_SHAPE.RECTANGLE,x-d,y-d,2*d,2*d,WHITE,name='corner_'+name)
        shape(slide,MSO_SHAPE.RECTANGLE,x-d/2,y-d/2,d,d,INK)


def target(phase,identifier,xy,seconds,role):
    x,y=xy
    slide,row=slide_base(phase,seconds,notes=f'佩戴者：只看圆环中心小点，头部基本不动，正常眨眼。目标{identifier}保持{seconds}秒。操作者：不要翻页，不要触碰眼镜。后处理：目标位置为幻灯片全画布归一化坐标({x:.3f},{y:.3f})，需从场景视频恢复实际像素，不直接当场景像素。',kind='target')
    corner_marks(slide)
    diameter=.18
    shape(slide,MSO_SHAPE.OVAL,x*W-diameter/2,y*H-diameter/2,diameter,diameter,INK,name='fixation_outer')
    shape(slide,MSO_SHAPE.OVAL,x*W-.105/2,y*H-.105/2,.105,.105,WHITE,name='fixation_inner')
    shape(slide,MSO_SHAPE.OVAL,x*W-.037/2,y*H-.037/2,.037,.037,INK,name='fixation_center')
    code=f'{phase}  |  {identifier}  |  S{len(prs.slides):02d}'
    text(slide,code,.5,7.04,12.3,.25,12,MUTED,align=PP_ALIGN.CENTER)
    row.update(target_id=identifier,x_norm=x,y_norm=y,role=role)


def stage(title,message,seconds,phase):
    slide,row=slide_base(phase,seconds,notes=f'完整引导语：{message} 本页{seconds}秒后自动继续。只在阶段说明页阅读；目标出现后停止阅读其他文字。')
    text(slide,phase,.7,.7,12,.55,20,MUTED)
    text(slide,title,.7,2.,12,1.,38,bold=True,align=PP_ALIGN.CENTER)
    text(slide,message,1.,3.35,11.3,1.6,27,align=PP_ALIGN.CENTER)
    text(slide,f'{seconds} 秒后自动继续',.7,6.4,12,.4,17,MUTED,align=PP_ALIGN.CENTER)


def build():
    if OUT.exists():raise FileExistsError(f'Output exists: {OUT}')
    OUT.mkdir(parents=True)
    guide('场景注视映射标定','固定屏幕 · 同次佩戴 · 双路连续录制',[
        ('先看说明','前6页手动阅读；第7页是录制开始入口'),
        ('正式阶段','按一次右方向键开始，之后约3分22秒自动播放'),
        ('参与分工','佩戴者看目标；操作者控制手机录制与检查文件')
    ],'使用说明  1 / 6','操作者：先完整读完准备说明，不要一打开就让佩戴者开始标定。此文件为纯文本引导及定时幻灯片，不含语音。建议另一人协助；独自操作时，先熟悉规则、启动手机录制，再从开始入口进入自动序列。')
    guide('先固定眼镜，再确定观看距离','建议眼睛距屏幕80–100厘米，保持舒适坐姿。',[
        ('场地','稳定室内光线，避免强逆光与屏幕严重反光'),
        ('取景','场景相机拍全四角标记；屏幕区域尽量大而清晰'),
        ('眼图','中心和上下左右注视时，瞳孔都应留在画面内')
    ],'录制准备  2 / 6','完整引导语：请坐稳，背部有支撑，屏幕中心接近自然平视高度。测量眼睛到屏幕中心距离并记录。先短录约10秒回看，确认眼图可见、场景能拍全屏幕以及目标，不要只确认一个摄像头正常。')
    guide('保持显示与采集设置一致','使用PowerPoint或WPS全屏放映，不在编辑窗口播放。',[
        ('显示','优先16:9；不要拉伸画面；拍到四角定位标记'),
        ('采集','眼路和场景路同时录制；保留原始索引与时间戳'),
        ('计时','启用“使用计时／如果存在排练时间”；不加切换动画')
    ],'设置检查  3 / 6','完整引导语：全屏播放，推荐16:9显示器；其他比例若留黑边也可，但不要拉伸，需让场景相机拍到完整目标画布。幻灯片已设定自动换页，PowerPoint“幻灯片放映—设置放映方式”应使用存在的计时。WPS名称可能不同，需先试播确认4秒换点。系统通知关闭，鼠标移到画布外。显示亮度不在正式录制中调整。')
    guide('目标出现后，只看中心小黑点','转眼跟随目标，头部基本不动；正常眨眼即可。',[
        ('每个目标','标定和验证各停留4秒，不追读角落阶段编号'),
        ('姿势','不推镜框、不调整相机、不摘戴；不要跟点转头'),
        ('自然注视','不用瞪眼、不憋眨眼；看错后继续，不强行补猜')
    ],'佩戴者引导  4 / 6','请向佩戴者读：接下来圆环会出现在屏幕不同位置。每次只看圆环中央的小黑点，看到哪里就自然转眼过去，并保持到下一次切换。头部尽量保持原位，可以自然眨眼。不要看底部编号，不用快速甩眼，也不用刻意睁大眼睛。')
    guide('一次连续录完：标定、验证、演示与复测','正式自动序列约202秒；请预留3–4分钟录制。',[
        ('拟合数据','两轮九点标定，每轮36秒'),
        ('检验数据','五点独立验证20秒；结束再复测20秒'),
        ('展示数据','八个位置各停留5秒，观察固定平面上的叠加效果')
    ],'流程说明  5 / 6','完整引导语：验证与结束复测不参与拟合。V1至V4位置没有用于标定，V5中心是重复性检查。演示段是独立显示用途，也不作拟合。阶段说明页可阅读，目标页只看中心。理论时间从自动序列首个倒计时页算，不是从手机按录制算；实际标签必须以场景视频中的页面为准。')
    guide('碰到眼镜或一路中断，需要重新开始','普通眨眼、短时漏检不要求整段重录。',[
        ('重新录制','镜架／相机被碰、摘戴、明显追点转头或一路中断'),
        ('记录异常','看错点或走神：记阶段与目标，先继续完成本轮'),
        ('保留文件','两路MJPEG、两份frames.csv、alignment与diagnostics')
    ],'异常与文件  6 / 6','操作者：若只是正常眨眼继续；若看错一个目标，记下阶段目标编号，后续按需补录。如果镜架位置改变，不能把之前标定默认用于之后片段，需重新完整录制。记录匿名佩戴ID、观看距离、显示器尺寸、是否调整设备及异常。不要只保存转码视频。')
    slide,row=slide_base('等待开始',notes='操作者完整口令：请确认两路录制都已启动，现在起不要触碰眼镜。手机录制可以早于幻灯片。将鼠标移出画布，按一次右方向键开始，后续自动播放。佩戴者：准备好后正常坐稳，等待目标出现。此页手动停留，不计入202秒自动序列。')
    text(slide,'现在启动手机双路录制',.8,1.25,11.8,1.1,42,bold=True,align=PP_ALIGN.CENTER)
    text(slide,'确认两路正在录制后\n按一次 → 键，开始自动序列',1.,3.,11.3,1.5,30,align=PP_ALIGN.CENTER)
    text(slide,'之后不要手动翻页，不要触碰眼镜',.8,5.55,11.8,.7,24,align=PP_ALIGN.CENTER)
    for count in (3,2,1):
        slide,row=slide_base('开始倒计时',1,notes=f'倒计时{count}，坐稳，不要读编号。')
        text(slide,str(count),3.,1.65,7.3,3.,100,bold=True,align=PP_ALIGN.CENTER)
        text(slide,'坐稳，等待中心目标',1.,5.35,11.3,.7,28,align=PP_ALIGN.CENTER)
    target('A 准备','CENTER',(.5,.5),10,'prepare_not_fit')
    stage('第一轮标定即将开始','每次只看目标中心。\n头部基本不动，可以自然眨眼。',6,'B 第一轮标定')
    for k in ['5','1','3','7','9','2','8','4','6']:target('B 标定一','C'+k,P[k],4,'fit')
    stage('第二轮标定即将开始','保持原来的姿势。\n继续看每个目标中心，不调整眼镜。',5,'C 第二轮标定')
    for k in ['5','6','4','8','2','9','7','3','1']:target('C 标定二','C'+k,P[k],4,'fit')
    stage('现在检查新位置','这一段用于独立验证。\n仍然只看目标中心，保持姿势。',6,'D 独立验证')
    for k,xy in V.items():target('D 验证',k,xy,4,'validation_unseen' if k!='V5' else 'validation_repeated_center')
    stage('开始固定平面演示','继续跟随目标，不转头。\n每个位置停留5秒。',6,'E 演示')
    for i,xy in enumerate([(.25,.5),(.5,.25),(.75,.5),(.5,.75),(.35,.4),(.65,.6),(.65,.4),(.35,.6)],1):target('E 演示','D'+str(i),xy,5,'demo_not_fit')
    stage('最后再检查一次','不要调整眼镜。\n完成这五个目标后再停止录制。',6,'F 结束复测')
    for k,xy in V.items():target('F 复测',k,xy,4,'postcheck_not_fit')
    stage('目标序列已完成','保持坐稳，等待本页结束。\n看到下一页后，再停止手机录制。',8,'结束缓冲')
    slide,row=slide_base('录制结束',notes='操作者：现在可以停止手机录制。确认两路文件与时间戳都已生成。记录观看距离、异常、是否碰过设备。保存完整原始目录和本套幻灯片manifest，别只传MP4。请不要声称已经完成精度验证：后续仍需拟合并在独立目标上检验。')
    text(slide,'现在可以停止手机录制',.8,1.35,11.8,1.,40,bold=True,align=PP_ALIGN.CENTER)
    text(slide,'检查两路文件均已保存\n保留完整原始录制目录与本套目标清单',1.,3.,11.3,1.5,29,align=PP_ALIGN.CENTER)
    text(slide,'请记录：观看距离、是否碰过设备、看错的阶段／目标',.8,5.5,11.8,.8,22,align=PP_ALIGN.CENTER)
    show=OxmlElement('p:showPr');show.set('useTimings','1');show.set('showAnimation','0');show.append(OxmlElement('p:present'))
    path=OUT/'场景注视映射标定_含录制引导.pptx'
    prs.save(path)
    import zipfile
    from lxml import etree
    with zipfile.ZipFile(path) as archive:
        files={name:archive.read(name) for name in archive.namelist()}
    props=etree.fromstring(files['ppt/presProps.xml'])
    for old in props.findall(qn('p:showPr')):
        props.remove(old)
    props.insert(0,show)
    files['ppt/presProps.xml']=etree.tostring(props,xml_declaration=True,encoding='UTF-8',standalone=True)
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,value in files.items():archive.writestr(name,value)
    with (OUT/'target_manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    payload={'canvas_inches':[W,H],'font':FONT,'background_hex':BG,'target_diameter_norm_width':.18/W,
             'coordinate_definition':'full slide canvas normalized x right, y down; NOT world-camera pixels',
             'planned_auto_duration_seconds':elapsed,'timing_note':'nominal relative times from first countdown; actual display and camera timing must be recovered from scene video',
             'training_roles':['fit'],'validation_excluded_from_fit':True,'slides':rows}
    (OUT/'target_manifest.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    print(path);print('slides',len(prs.slides),'automatic seconds',elapsed)

if __name__=='__main__':build()
