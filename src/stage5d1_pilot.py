"""Isolated Stage 5D font Pilot adapter; never mutates the production renderer."""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import types

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from src import render_clean as base
from src.stage5d1_fonts import FONT_ROOT,REGISTER
from src.stage5d1_selection import ROOT,MANIFEST,PANEL,FONT_ORDER,read_csv,stable_write

OUT=ROOT/'data/synthetic/stage5d1-font-pilot-v1'
EVIDENCE=ROOT/'artifacts/stage5d1'

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def encode_json(obj):return (json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()

def specifications():
    register=json.loads(REGISTER.read_text(encoding='utf-8'))
    specs=dict(base.FONT_SPECS);directories={f:base.default_font_directory() for f in specs}
    for row in register['fonts']:
        fid=row['font_id'];entry=row['files'][row['filename']]
        specs[fid]=base.FontSpec(fid,row['filename'],entry['sha256'],entry['url'],row['license_file'],row['family'],tuple((a['name'] or a['tag'],row['settings'][a['tag']]) for a in row['axes']))
        directories[fid]=FONT_ROOT/fid
        for name,record in row['files'].items():
            if digest(directories[fid]/name)!=record['sha256']:raise ValueError('Font/license file integrity failure')
    for fid,spec in specs.items():
        if digest(directories[fid]/spec.filename)!=spec.sha256:raise ValueError('Audited font changed')
        if not (directories[fid]/spec.license_file).exists():raise ValueError('Missing font notice')
    return specs,directories

def render(row,font_id):
    specs,dirs=specifications()
    # A function-local namespace changes only the diagnostic registry/metadata.
    # Raster helpers and geometry constants remain the immutable production code.
    scope=dict(base.render_clean.__globals__)
    scope.update(FONT_SPECS=specs,MANIFEST_SHA256=digest(MANIFEST),RENDERER_NAME='stage5d-clean-diagnostic-adapter',RENDERER_VERSION='stage5d1-font-pilot-v1',CONFIG_VERSION='stage5d1-clean-v1')
    function=types.FunctionType(base.render_clean.__code__,scope,'diagnostic_render')
    function.__kwdefaults__=dict(base.render_clean.__kwdefaults__)
    image,annotation=function(puzzle_id=row['puzzle_id'],puzzle=row['puzzle'],split='train',font_id=font_id,font_directory=dirs[font_id])
    annotation['split']='development'
    annotation['diagnostic']={'schema_name':'stage5d-diagnostic-image','schema_version':1,'dataset_role':'synthetic-development-font-qa','source_split_semantics':'New content, not a member of frozen Train/Validation/Test','base_renderer_source_sha256':digest(Path(base.__file__)),'adapter_source_sha256':digest(Path(__file__)),'source_csv_sha256':'5a77d5392c19c783db68961e000c17fda246f1e362655dc9675f3e7cd4f57bd6','font_register_sha256':digest(REGISTER),'selection_manifest_sha256':digest(MANIFEST),'easyocr_panel_sha256':digest(PANEL)}
    font,_=base._font_for_render(specs[font_id],dirs[font_id])
    mask=Image.fromarray(base._render_digit_mask(row['puzzle'],font),mode='L').resize((512,512),Image.Resampling.LANCZOS)
    return image,annotation,np.asarray(mask)

def verify(path,annpath,row,mask):
    ann=json.loads(annpath.read_text(encoding='utf-8'))
    assert ann['puzzle_id']==row['puzzle_id'] and ann['puzzle']==row['puzzle'] and ann['split']=='development'
    assert ann['variant_id']=='v00_clean' and digest(path)==ann['image']['sha256']
    assert ann['renderer']['crop_policy']['version']=='inner-cell-crop-v2' and ann['renderer']['crop_policy']['inset_px']==4
    assert ann['renderer']['crop_policy']['base_crop_dimensions_px']==[42,42]
    assert ann['geometry']['corner_order']==['TL','TR','BR','BL']
    assert ann['geometry']['board_quad_final_px']==[[31.,31.],[481.,31.],[481.,481.],[31.,481.]]
    grid=ann['geometry']['grid_intersections_final_px'];assert len(grid)==10 and all(len(r)==10 for r in grid)
    for rr in range(10):
        for cc in range(10):assert grid[rr][cc]==[31.+50*cc,31.+50*rr]
    assert ann['geometry']['source_to_final_edge_matrix']==np.eye(3).tolist()
    assert len(ann['geometry']['cells'])==81 and 'solution' not in ann
    with Image.open(path) as image:
        assert image.format=='PNG' and image.mode=='RGB' and image.size==(512,512)
        pixels=np.asarray(image.convert('L'))
    stats={'blank_cells':0,'digit_cells':0,'blank_flagged':0,'blank_min':255,'digit_support_pixels':0,'digit_support_lost':0,'digit_core_lost':0,'minimum_crop_clearance_px':999}
    for i,cell in enumerate(ann['geometry']['cells']):
        rr,cc=divmod(i,9);x0,y0=31+50*cc,31+50*rr;x1,y1=x0+50,y0+50
        assert (cell['row'],cell['column'])==(rr+1,cc+1)
        assert cell['label']==int(row['puzzle'][i]) and cell['is_blank']==(row['puzzle'][i]=='0')
        assert cell['cell_center_final_px']==[x0+25.,y0+25.]
        assert cell['cell_quad_final_px']==[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]
        quad=[[x0+4,y0+4],[x1-4,y0+4],[x1-4,y1-4],[x0+4,y1-4]]
        assert cell['inner_crop_quad_final_px']==quad
        assert cell['inner_crop_bounds_final_px']=={'x_min_inclusive':x0+4,'y_min_inclusive':y0+4,'x_max_exclusive':x1-4,'y_max_exclusive':y1-4}
        crop=pixels[y0+4:y1-4,x0+4:x1-4];assert crop.shape==(42,42)
        support=mask[y0:y1,x0:x1]>0;core=mask[y0:y1,x0:x1]>=128
        keep=np.zeros((50,50),bool);keep[4:46,4:46]=True
        lost=int((support&~keep).sum());core_lost=int((core&~keep).sum())
        stats['digit_support_pixels']+=int(support.sum());stats['digit_support_lost']+=lost;stats['digit_core_lost']+=core_lost
        if cell['is_blank']:
            stats['blank_cells']+=1;stats['blank_min']=min(stats['blank_min'],int(crop.min()))
            stats['blank_flagged']+=int((np.median(crop)-crop.astype(float)).max()>=20)
            assert not support.any() and cell['digit_ink_bbox_final_px'] is None
        else:
            stats['digit_cells']+=1;yy,xx=np.nonzero(support);assert len(xx)>0
            bbox=(x0+int(xx.min()),y0+int(yy.min()),x0+int(xx.max())+1,y0+int(yy.max())+1)
            expected={'x_min_inclusive':bbox[0],'y_min_inclusive':bbox[1],'x_max_exclusive':bbox[2],'y_max_exclusive':bbox[3],'semantics':'half_open_pixel_edge_bounds'}
            assert cell['digit_ink_bbox_final_px']==expected
            clearance=min(bbox[0]-(x0+4),bbox[1]-(y0+4),x1-4-bbox[2],y1-4-bbox[3])
            stats['minimum_crop_clearance_px']=min(stats['minimum_crop_clearance_px'],clearance)
            assert lost==core_lost==0 and clearance>=0
    return stats

def contact_sheets(rows):
    sheet=Image.new('RGB',(6*234,6*252+40),'white');draw=ImageDraw.Draw(sheet)
    for c,fid in enumerate(FONT_ORDER):draw.text((c*234+4,5),fid,fill='black')
    for r,row in enumerate(rows):
        for c,fid in enumerate(FONT_ORDER):
            p=OUT/'images'/f"{row['puzzle_id']}__{fid}.png"
            with Image.open(p) as image:sheet.paste(image.resize((224,224),Image.Resampling.LANCZOS),(c*234,r*252+35))
            draw.text((c*234+4,r*252+22),row['puzzle_id'][:12],fill='black')
    sheet.save(EVIDENCE/'pilot-contact-sheet.png')
    specs,dirs=specifications();glyphs=Image.new('RGB',(940,6*132),'white');d=ImageDraw.Draw(glyphs)
    for k,fid in enumerate(FONT_ORDER):
        for j,size in enumerate((24,28,32)):
            font=ImageFont.truetype(str(dirs[fid]/specs[fid].filename),size)
            if specs[fid].axes:font.set_variation_by_axes([v for _,v in specs[fid].axes])
            y=k*132+j*40
            d.text((4,y+10),f'{fid} {size}px',fill='black')
            for col,ch in enumerate('123456789'):d.text((190+col*48,y+4),ch,font=font,fill='black')
            d.text((650,y+4),'17 38 56 9',font=font,fill='black')
    glyphs.save(EVIDENCE/'glyph-contact-sheet.png')
    cells=Image.new('RGB',(10*130+175,6*155),'white');d=ImageDraw.Draw(cells);sources=[]
    for k,fid in enumerate(FONT_ORDER):
        d.text((4,k*155+55),fid,fill='black')
        for col,ch in enumerate('0123456789'):
            row=next(r for r in rows if ch in r['puzzle']);i=row['puzzle'].index(ch);rr,cc=divmod(i,9)
            with Image.open(OUT/'images'/f"{row['puzzle_id']}__{fid}.png") as image:
                crop=image.crop((31+cc*50+4,31+rr*50+4,31+cc*50+46,31+rr*50+46))
            cells.paste(crop.resize((126,126),Image.Resampling.NEAREST),(175+col*130,k*155+20))
            d.text((175+col*130,k*155+4),f'label {ch}',fill='black')
            sources.append({'font_id':fid,'label':int(ch),'puzzle_id':row['puzzle_id'],'cell_index':i})
    cells.save(EVIDENCE/'cell-contact-sheet.png')
    stable_write(EVIDENCE/'cell-contact-sheet-sources.json',encode_json(sources))

def run():
    rows=sorted([r for r in read_csv(MANIFEST) if r['font_pilot']=='1'],key=lambda r:(r['clue_tercile'],r['selection_sha256'],r['puzzle_id']))
    if len(rows)!=6 or any(r['role']!='synthetic-development' for r in rows):raise ValueError('Pilot membership')
    frozen_registry=dict(base.FONT_SPECS);source_hash=digest(Path(base.__file__));start=time.perf_counter();results=[]
    for row in rows:
        for fid in FONT_ORDER:
            image,annotation,mask=render(row,fid)
            stem=f"{row['puzzle_id']}__{fid}";ip=OUT/'images'/f'{stem}.png';ap=OUT/'annotations'/f'{stem}.json'
            annotation['image_path']=f'images/{stem}.png'
            stable_write(ip,base._encode_png(image));stable_write(ap,encode_json(annotation))
            stats=verify(ip,ap,row,mask)
            # Reproduce bytes and sidecar in memory without touching original outputs.
            second,again,_=render(row,fid);again['image_path']=annotation['image_path']
            assert base._encode_png(second)==ip.read_bytes() and encode_json(again)==ap.read_bytes()
            results.append({'puzzle_id':row['puzzle_id'],'font_id':fid,'image_sha256':digest(ip),'annotation_sha256':digest(ap),**stats})
    assert dict(base.FONT_SPECS)==frozen_registry and digest(Path(base.__file__))==source_hash
    assert len(list((OUT/'images').glob('*.png')))==len(list((OUT/'annotations').glob('*.json')))==36
    EVIDENCE.mkdir(parents=True,exist_ok=True);contact_sheets(rows)
    report={'status':'AUTOMATIC_QA_PASS_VISUAL_REVIEW_PENDING','images':36,'annotations':36,'puzzles':6,'font_count':6,'crop_policy':'inner-cell-crop-v2','inset':4,'size':[42,42],'runtime_seconds':time.perf_counter()-start,'selection_sha256':digest(MANIFEST),'font_register_sha256':digest(REGISTER),'easyocr_panel_sha256':digest(PANEL),'base_renderer_source_sha256':source_hash,'reproduction':'All 36 PNGs and sidecars re-rendered identically in memory','outputs_bytes':sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),'images_qa':results,'visual_review':'Pending human owner review; software contact-sheet inspection is recorded separately, not implied by automated checks.'}
    (EVIDENCE/'pilot-qa.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='images_qa'},indent=2))

if __name__=='__main__':run()
