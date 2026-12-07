"""Build a duplex A5 mapping target card, print at 100% / actual size."""
from pathlib import Path
import csv
import json
from xml.sax.saxutils import escape

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A5
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor, white, black
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'calibration/mapping_card_A5_20261205_v6'
PDF=OUT/'穿戴式眼动_手持映射标定卡_A5双面.pdf'
# Palette generated with the PDF skill's palette.generate command.
ACCENT=HexColor('#4f25cc'); TEXT=HexColor('#201f1d'); MUTED=HexColor('#68635d'); SURFACE=HexColor('#f3f2f1')
PAGE=A5; W,H=PAGE
FONT='C:/Windows/Fonts/msyh.ttc';
pdfmetrics.registerFont(TTFont('MicrosoftYaHei',FONT,subfontIndex=0))

# The nine fitted points are arranged inside the inner 70% area; V1–V4 are
# independent interstitial validation positions. All coordinates are normalized
# within the printed target field (not scene-camera pixels).
FIT={1:(.15,.15),2:(.5,.15),3:(.85,.15),4:(.15,.5),5:(.5,.5),6:(.85,.5),7:(.15,.85),8:(.5,.85),9:(.85,.85)}
VAL={'V1':(.325,.325),'V2':(.675,.325),'V3':(.675,.675),'V4':(.325,.675),'V5':(.5,.5)}
# an ArUco dictionary tag IDs 0-3 can be tracked if later desired
TAG_IDS=(0,1,2,3)

def cmyk(c):
    return c

def txt(c,s,x,y,size=10,color=TEXT,bold=False):
    c.setFillColor(color);c.setFont('MicrosoftYaHei',size);c.drawString(x,y,s)

def center(c,s,x,y,size=10,color=TEXT,bold=False):
    c.setFillColor(color);c.setFont('MicrosoftYaHei',size);c.drawCentredString(x,y,s)

def fiducial(c,cx,cy,arm=3.8*mm):
    c.setStrokeColor(black);c.setLineWidth(.45)
    c.line(cx-arm,cy,cx+arm,cy);c.line(cx,cy-arm,cx,cy+arm)
    r=1.1*mm;c.setFillColor(black);c.circle(cx,cy,r,fill=1,stroke=0)
    c.setFillColor(white);c.circle(cx,cy,r*.48,fill=1,stroke=0)

def corner_tags(c,field):
    # high-contrast concentric square fiducials (not ArUco-coded)
    x,y,w,h=field;size=7.0*mm
    for (cx,cy,label) in [(x,y,'A'),(x+w,y,'B'),(x,y+h,'C'),(x+w,y+h,'D')]:
        c.setFillColor(black);c.rect(cx-size/2,cy-size/2,size,size,fill=1,stroke=0)
        c.setFillColor(white);c.rect(cx-size*.34,cy-size*.34,size*.68,size*.68,fill=1,stroke=0)
        c.setFillColor(black);c.rect(cx-size*.16,cy-size*.16,size*.32,size*.32,fill=1,stroke=0)
        center(c,label,cx,cy+8.2*mm,7,TEXT,True)

def card_header(c,side,title,subtitle):
    c.setFillColor(SURFACE);c.rect(0,0,W,H,fill=1,stroke=0)
    c.setFillColor(ACCENT);c.roundRect(9*mm,H-18*mm,12*mm,8*mm,2*mm,fill=1,stroke=0)
    center(c,side,15*mm,H-15.2*mm,9,white,True)
    txt(c,title,25*mm,H-15.5*mm,17,TEXT,True)
    txt(c,subtitle,25*mm,H-22*mm,8.5,MUTED)

def crosshair(c,x,y,r=2.5*mm):
    c.setStrokeColor(ACCENT);c.setLineWidth(.8)
    c.circle(x,y,r*.55,fill=0,stroke=1)
    c.line(x-r,y,x-r*.7,y);c.line(x+r*.7,y,x+r,y)
    c.line(x,y-r,x,y-r*.7);c.line(x,y+r*.7,x,y+r)
    c.setFillColor(TEXT);c.circle(x,y,.28*mm,fill=1,stroke=0)

def front(c):
    card_header(c,'正面','九点拟合 + 四点验证','打印尺寸 148.5 × 210 mm ｜ 目标点中心为记录位置')
    # A 112 x 112 mm target field leaves a clear legend and print margin on A5 portrait.
    fw,fh=112*mm,112*mm;fx=(W-fw)/2;fy=42*mm
    field=(fx,fy,fw,fh);corner_tags(c,field)
    c.setStrokeColor(HexColor('#b9b3ab'));c.setLineWidth(.5);c.rect(fx,fy,fw,fh,stroke=1,fill=0)
    for n,(u,v) in FIT.items():
        x=fx+u*fw;y=fy+(1-v)*fh;fiducial(c,x,y)
        center(c,str(n),x,y+4.1*mm,6.5,TEXT,True)
    for tag,(u,v) in VAL.items():
        x=fx+u*fw;y=fy+(1-v)*fh
        c.saveState();c.setDash(1.1,1.1);c.setStrokeColor(MUTED);c.setLineWidth(.55);c.circle(x,y,2.1*mm,fill=0,stroke=1);c.restoreState()
        center(c,tag,x,y-1.1*mm,4.5,MUTED,True)
    center(c,'闭合十字／数字 = 拟合点 1–9　　虚线圆 = 独立验证点 V1–V5',W/2,19*mm,8,TEXT,True)
    center(c,'角落方标用于定位卡面。标定时每次只指示一个目标中心。',W/2,12*mm,7.2,MUTED)
    return field

def back(c,field):
    card_header(c,'背面','手持卡片 · 逐点注视引导','建议 A5 哑光硬卡 ｜ 同一次佩戴 ｜ 原始双路连续录制')
    x0=12*mm;y0=H-34*mm
    blocks=[
      ('01  固定条件','卡夹在支架，约50–70厘米正对相机。不要移动卡、头或眼镜；不可手持移动。'),
      ('02  对齐取景','四角方标全入场景画面；点位清楚，瞳孔不出框。短录后锁紧。'),
      ('03  九点拟合','助手按5→1→3→7→9→2→8→4→6指黑十字中心，每点4秒；杆移开后注视。'),
      ('04  独立验证','助手依次指V1→V2→V3→V4→V5，每点3秒。V1–V4不拟合，V5查重复性。'),
      ('05  复测复用','卡固定时演示15–20秒，结束看中心4秒。摘戴、调相机、移卡或换距离后重标。'),
    ]
    # Five compact instructions in a single portrait column; the target map sits below.
    y=y0
    for title,body in blocks:
        txt(c,title,x0,y,10,ACCENT,True);y-=4.5*mm
        lines=[];line='';limit=48
        for ch in body:
            line+=ch
            if len(line)>=limit:
                lines.append(line);line=''
        if line:lines.append(line)
        for line in lines:
            txt(c,line,x0,y,7.2,TEXT);y-=3.7*mm
        y-=1.2*mm
    mw,mh=52*mm,44*mm;mx=W-mw-11*mm;my=21*mm
    c.setStrokeColor(MUTED);c.setLineWidth(.5);c.rect(mx,my,mw,mh,fill=0,stroke=1)
    for n,(u,v) in FIT.items():crosshair(c,mx+u*mw,my+(1-v)*mh,1.25*mm)
    for tag,(u,v) in VAL.items():
        c.setStrokeColor(MUTED);c.circle(mx+u*mw,my+(1-v)*mh,.85*mm,fill=0,stroke=1)
    txt(c,'目标编号朝上，A 面朝相机',mx,my-4.5*mm,6.8,MUTED)
    # footer recording cue
    c.setFillColor(ACCENT);c.roundRect(11*mm,8*mm,126*mm,12*mm,2*mm,fill=1,stroke=0)
    txt(c,'录制口令：开始录制 → 九点 → V点 → 结束复测',16*mm,12.5*mm,8.0,white,True)
    return

def main():
    if OUT.exists() and any(OUT.iterdir()):raise FileExistsError(f'Output directory is not empty: {OUT}')
    OUT.mkdir(parents=True,exist_ok=True)
    canvas_=canvas.Canvas(str(PDF),pagesize=PAGE,pageCompression=1)
    canvas_.setTitle('穿戴式眼动手持映射标定卡｜A5双面')
    canvas_.setAuthor('穿戴式眼动项目')
    field=front(canvas_);canvas_.showPage();back(canvas_,field);canvas_.showPage();canvas_.save()
    manifest={'paper':'A5 portrait, 148.5 x 210 mm, duplex long-edge flip','field_size_mm':[112,112],
      'target_coordinates_normalized_to_field':{'fit':FIT,'validation':VAL},
      'operator_sequence_fit':[5,1,3,7,9,2,8,4,6],'operator_sequence_validation':['V1','V2','V3','V4','V5'],
      'operator_method':'A helper uses a thin pointer to indicate each dot center; after moving the pointer away, the wearer fixates the center for the dwell interval. Pointer movement and the printed target remain visible in the scene video.' ,
      'center_distance_fit_mm':{'horizontal':28,'vertical':42},
      'targets_fit_seconds':4,'targets_validation_seconds':3,
      'recommendation':'Clamp/prop card in fixed plane. If hand-held motion is unavoidable, track four corner fiducials in the scene and use frame-specific homography before pairing gaze. This demo does not yet implement that tracking.',
      'warning':'This card supports 2D fixed-card-plane mapping. It does not give gaze to arbitrary scene depths and is not a self-tracking solution while the card moves.'}
    (OUT/'card_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(PDF)

if __name__=='__main__':main()
