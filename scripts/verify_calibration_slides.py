"""Check target coordinates, notes, layout and automatic advance instructions."""
from pathlib import Path
import json
import zipfile
from lxml import etree as E
from pptx import Presentation

root=Path(__file__).resolve().parents[1]
folder=root/'calibration/mapping_calibration_20261205'
path=folder/'场景注视映射标定_含录制引导.pptx'
manifest=json.loads((folder/'target_manifest.json').read_text(encoding='utf8'))
prs=Presentation(path)
ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
assert len(prs.slides)==54==len(manifest['slides'])
assert manifest['planned_auto_duration_seconds']==202
roles={}
warnings=[]
with zipfile.ZipFile(path) as archive:
    props=E.fromstring(archive.read('ppt/presProps.xml'))
    assert props.find('p:showPr',ns).get('useTimings')=='1'
    for idx,(slide,row) in enumerate(zip(prs.slides,manifest['slides']),1):
        x=E.fromstring(archive.read(f'ppt/slides/slide{idx}.xml'))
        trans=x.find('p:transition',ns)
        assert trans is not None
        if row['duration_s']=='':assert trans.get('advClick')=='1' and trans.get('advTm') is None
        else:assert int(trans.get('advTm'))==row['duration_s']*1000 and trans.get('advClick')=='0'
        assert slide.notes_slide.notes_text_frame.text.strip()
        for obj in slide.shapes:
            assert obj.left>=0 and obj.top>=0 and obj.left+obj.width<=prs.slide_width+2 and obj.top+obj.height<=prs.slide_height+2,(idx,obj.name)
        if row['kind']=='target':
            targets=[s for s in slide.shapes if s.name=='fixation_center']
            assert len(targets)==1
            target=targets[0]
            assert abs((target.left+target.width/2)/prs.slide_width-row['x_norm'])<1e-5
            assert abs((target.top+target.height/2)/prs.slide_height-row['y_norm'])<1e-5
            roles[row['role']]=roles.get(row['role'],0)+1
        # A conservative CJK text budget check; multiline boxes have generous margins.
        texts=[s for s in slide.shapes if s.has_text_frame and s.text.strip()]
        for obj in texts:
            for para in obj.text_frame.paragraphs:
                size=max((r.font.size.pt for r in para.runs if r.font.size),default=24)
                width_pts=obj.width/12700
                for line in para.text.split('\n'):
                    units=sum(1 if ord(c)>255 else .55 for c in line)
                    if units*size>width_pts*1.06:warnings.append({'slide':idx,'text':line,'estimated_width_ratio':units*size/width_pts})
            for other in texts:
                if obj.shape_id>=other.shape_id:continue
                overlap_w=min(obj.left+obj.width,other.left+other.width)-max(obj.left,other.left)
                overlap_h=min(obj.top+obj.height,other.top+other.height)-max(obj.top,other.top)
                assert overlap_w<=0 or overlap_h<=0,(idx,obj.text,other.text)
assert roles['fit']==18 and roles['validation_unseen']==4 and roles['postcheck_not_fit']==5
result={'slides':len(prs.slides),'automatic_seconds':202,'target_roles':roles,'geometry_timing_notes_checks':'passed','text_width_warnings':warnings}
(folder/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(result,ensure_ascii=False,indent=2))
