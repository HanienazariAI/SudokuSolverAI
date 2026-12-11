"""Isolated deterministic diagnostic data generation; no classifier execution."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import PIL
from PIL import Image,ImageDraw

from src import render_clean as base
from src import stage5d1_pilot as pilot
from src.stage5d1_selection import ROOT,MANIFEST,PANEL,FONT_ORDER,SEED,canonical,read_csv,rank,stable_write
from src.recognition_crops import rectify_gray42,rectification_matrix
from src.geometry import transform_edge_points
from src.render_augmentations import _sRGB_to_linear,_linear_to_sRGB,_gaussian_blur,_jpeg_roundtrip

OUT=ROOT/'data/synthetic/stage5d2-diagnostic-v1'
BENCH=ROOT/'data/synthetic/stage5d2-benchmark-v4'
PLAN=ROOT/'metadata/manifests/stage5d2-cases.jsonl'
VERSION='stage5d2-diagnostics-v1'
BOARD=np.array([[31.,31.],[481.,31.],[481.,481.],[31.,481.]])
EXPECTED_SELECTION='767db0e80b9edb683eea9775a23a6d4012b4c7ad7fd8a714284810a4da239f2a'
EXPECTED_PANEL='fdc6e303e9717c06ce0e55f5f48e819ef96888eee0026ca780d7115de325ba4e'

def h(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def json_bytes(x):return pilot.encode_json(x)
def write(path,payload):
    if path.exists():
        if path.read_bytes()!=payload:raise ValueError(f'Existing output differs: {path.name}; do not silently overwrite')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial');temporary.write_bytes(payload);temporary.replace(path)
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def cid(pid,font,condition):
    return hashlib.sha256(canonical({'schema_name':'stage5d-coverage-case','schema_version':1,'namespace':'stage5d-case-v1','seed':SEED,'puzzle_id':pid,'font_id':font,'condition_id':condition})).hexdigest()

def draw(pid,family,parameter):
    record={'schema_name':'stage5d-diagnostic-parameter','schema_version':1,'namespace':'stage5d2-parameter-v1','master_seed':SEED,'puzzle_id':pid,'family':family,'parameter_id':parameter,'selection_manifest_sha256':EXPECTED_SELECTION}
    digest=hashlib.sha256(canonical(record)).digest();seed=int.from_bytes(digest[:8],'big')
    return float(np.random.Generator(np.random.PCG64(seed)).random()),f'{seed:016x}'

def build_plan():
    if h(MANIFEST)!=EXPECTED_SELECTION or h(PANEL)!=EXPECTED_PANEL:raise ValueError('Approved selection/panel changed')
    rows=[r for r in read_csv(MANIFEST) if r['role']=='synthetic-development']
    if len(rows)!=60:raise ValueError('Expected 60 content groups')
    stress=sorted([r for r in rows if r['stress_panel']=='1'],key=lambda r:(rank(r['puzzle_id'],'stage5d2-translation-direction-v1'),r['puzzle_id']))
    direction_index={r['puzzle_id']:i%4 for i,r in enumerate(stress)}
    cases=[]
    for row in rows:
        pid=row['puzzle_id']
        for font in FONT_ORDER:
            cases.append({'case_id':cid(pid,font,'clean'),'puzzle_id':pid,'font_id':font,'condition_id':'clean','family':'clean','severity':'baseline','master_seed':SEED,'parameters':{},'seeds_u64_hex':{}})
            if row['stress_panel']!='1' or font not in FONT_ORDER[:3]:continue
            for family in ('crop-translation','board-corner','blur','shadow','contrast','jpeg'):
                for level,severity in enumerate(('low','medium')):
                    p={};seeds={}
                    if family=='crop-translation':
                        radius=(1,2)[level];unit=((1,0),(0,1),(-1,0),(0,-1))[direction_index[pid]]
                        p={'displacement_px':radius,'delta_xy':[radius*unit[0],radius*unit[1]],'direction_ranking_sha256':rank(pid,'stage5d2-translation-direction-v1')}
                    elif family=='board-corner':
                        radius=(2,4)[level];vectors=[]
                        for corner in range(4):
                            u,s=draw(pid,family,f'corner-{corner}-direction');seeds[f'corner-{corner}']=s
                            vectors.append([radius*math.cos(2*math.pi*u),radius*math.sin(2*math.pi*u)])
                        p={'corner_displacement_px':radius,'corner_vectors_xy':vectors}
                    elif family=='blur':p={'sigma_px':(.5,1.)[level]}
                    elif family=='contrast':p={'contrast':(.85,.65)[level],'pivot_linear':.5}
                    elif family=='jpeg':p={'quality':(90,70)[level],'subsampling':0,'roundtrips':1}
                    elif family=='shadow':
                        u,s=draw(pid,family,'orientation');seeds['orientation']=s
                        p={'alpha':(.15,.35)[level],'theta_radians':2*math.pi*u,'transition_width_px':.15*512,'center_edge_xy':[256,256]}
                    condition=f'{family}-{severity}'
                    cases.append({'case_id':cid(pid,font,condition),'puzzle_id':pid,'font_id':font,'condition_id':condition,'family':family,'severity':severity,'master_seed':SEED,'parameters':p,'seeds_u64_hex':seeds})
    cases.sort(key=lambda c:c['case_id'])
    if len(cases)!=684 or len({c['case_id'] for c in cases})!=684:raise ValueError('Core case count')
    panel=read_csv(PANEL);available={c['case_id'] for c in cases}
    if sum(r['case_id'] in available for r in panel)!=234:raise ValueError('Fixed panel synthetic membership')
    return cases

def encode_array(array):
    stream=io.BytesIO();np.save(stream,array,allow_pickle=False);return stream.getvalue()

def photo_transform(rgb,case):
    p=case['parameters'];family=case['family'];meta={}
    if family=='jpeg':
        result,codec=_jpeg_roundtrip(rgb,p['quality']);meta={'jpeg_codec_version':codec,'subsampling':0,'roundtrips':1}
    else:
        linear=_sRGB_to_linear(rgb)
        if family=='blur':linear,meta=_gaussian_blur(linear,p['sigma_px'])
        elif family=='contrast':linear=p['contrast']*(linear-.5)+.5
        elif family=='shadow':
            yy,xx=np.indices((512,512),dtype=np.float32);theta=p['theta_radians']
            distance=(xx+.5-256)*math.cos(theta)+(yy+.5-256)*math.sin(theta)
            field=(1+np.tanh(distance/p['transition_width_px']))/2
            linear=linear*(1-p['alpha']*field[...,None])
            meta={'shadow_field_min':float(field.min()),'shadow_field_max':float(field.max()),'formula':'I*(1-alpha*(1+tanh(d/(0.15*W)))/2); d uses pixel centers'}
        else:raise ValueError('Unknown quality family')
        if not np.isfinite(linear).all():raise ValueError('Nonfinite photo output')
        meta['linear_out_of_range_fraction']=float(((linear<0)|(linear>1)).mean())
        result=_linear_to_sRGB(linear)
    return result,meta

def estimated_geometry(case):
    p=case['parameters']
    if case['family']=='crop-translation':estimated=BOARD+np.asarray(p['delta_xy'])
    elif case['family']=='board-corner':estimated=BOARD+np.asarray(p['corner_vectors_xy'])
    else:raise ValueError('Not geometry')
    forward=cv2.getPerspectiveTransform(estimated.astype(np.float32),BOARD.astype(np.float32)).astype(np.float64)
    if not np.isfinite(forward).all() or abs(np.linalg.det(forward))<1e-10:raise ValueError('Invalid estimated homography')
    inverse=np.linalg.inv(forward)
    if not np.allclose(transform_edge_points(forward,estimated),BOARD,atol=1e-4,rtol=0):raise ValueError('Corner mapping inconsistency')
    return estimated,forward,inverse

def crop_quads(annotation,inverse=None):
    quads=[np.asarray(c['inner_crop_quad_final_px'],dtype=float) for c in annotation['geometry']['cells']]
    return [transform_edge_points(inverse,q) for q in quads] if inverse is not None else quads

def inside_quad(quad,x,y):
    q=np.asarray(quad);cross=[]
    for a,b in zip(q,np.roll(q,-1,axis=0)):cross.append((b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0]))
    return np.logical_and.reduce([v>0 if i in (1,2) else v>=0 for i,v in enumerate(cross)])

def measure(gray,annotation,digit_mask,grid_mask,quads):
    crops=[];cells=[]
    for i,(cell,q) in enumerate(zip(annotation['geometry']['cells'],quads)):
        q=np.asarray(q,dtype=float);rectification_matrix(q)
        if np.any(q<0) or np.any(q>512):raise ValueError(f'Crop outside image at {i}')
        crop=rectify_gray42(gray,q);crops.append(crop)
        row,col=divmod(i,9);x0,y0=31+50*col,31+50*row
        yy,xx=np.indices((50,50),dtype=float);keep=inside_quad(q,xx+x0+.5,yy+y0+.5)
        support=digit_mask[y0:y0+50,x0:x0+50]>0;core=digit_mask[y0:y0+50,x0:x0+50]>=128
        xlo=max(0,int(np.floor(q[:,0].min())));xhi=min(512,int(np.ceil(q[:,0].max())))
        ylo=max(0,int(np.floor(q[:,1].min())));yhi=min(512,int(np.ceil(q[:,1].max())))
        gy,gx=np.indices((yhi-ylo,xhi-xlo),dtype=float);window=inside_quad(q,gx+xlo+.5,gy+ylo+.5)
        intrusion=int(((grid_mask[ylo:yhi,xlo:xhi]>0)&window).sum())
        grid_core=int(((grid_mask[ylo:yhi,xlo:xhi]>=128)&window).sum())
        median=float(np.median(crop));drop=median-crop.astype(float);affected=drop>=20
        cells.append({'cell_index':i,'row':row+1,'column':col+1,'label':cell['label'],'is_blank':cell['is_blank'],'location':'outer' if row in (0,8) or col in (0,8) else 'interior','requested_crop_quad_source_px':q.tolist(),'digit_support_total':int(support.sum()),'digit_support_lost':int((support&~keep).sum()),'digit_core_lost':int((core&~keep).sum()),'reference_grid_support_in_window':intrusion,'reference_grid_core_in_window':grid_core,'affected_pixels':int(affected.sum()),'affected_fraction':float(affected.mean()),'drop_from_median_max':float(drop.max()),'minimum':int(crop.min()),'median':median,'flagged':bool(affected.any())})
    return np.stack(crops),cells

def summarize(cells):
    blanks=[c for c in cells if c['is_blank']]
    return {'cells':len(cells),'blank_cells':len(blanks),'blank_flagged':sum(c['flagged'] for c in blanks),'digit_support_lost':sum(c['digit_support_lost'] for c in cells),'digit_core_lost':sum(c['digit_core_lost'] for c in cells),'blank_reference_grid_support':sum(c['reference_grid_support_in_window'] for c in blanks),'blank_reference_grid_core':sum(c['reference_grid_core_in_window'] for c in blanks),'blank_affected_pixels':sum(c['affected_pixels'] for c in blanks),'blank_affected_pixel_fraction':sum(c['affected_pixels'] for c in blanks)/(len(blanks)*42*42) if blanks else 0,'blank_max_drop':max((c['drop_from_median_max'] for c in blanks),default=0)}

def sources():return {r['puzzle_id']:r for r in read_csv(MANIFEST) if r['role']=='synthetic-development'}

def base_record(case,image,annotation,mask,root,reuse=False):
    key=case['case_id'];ip=root/'images'/f'{key}.png';ap=root/'annotations'/f'{key}.json';mp=root/'masks'/f'{key}.png'
    image_bytes=base._encode_png(image);mask_bytes=base._encode_png(Image.fromarray(mask,mode='L'))
    annotation=deepcopy(annotation);annotation.update(image_id=key,image_path=f'images/{key}.png',variant_id='v00_clean' if case['family']=='clean' else case['condition_id'])
    annotation['image']['sha256']=hashlib.sha256(image_bytes).hexdigest()
    annotation['stage5d2']={'version':VERSION,'case':case,'reused_approved_pilot_pixels':reuse,'prephotometric_digit_mask_path':f'masks/{key}.png' if case['family']=='clean' else None,'ink_bbox_semantics':'Clean source digit geometry before any diagnostic photometric effect'}
    write(ip,image_bytes);write(ap,json_bytes(annotation))
    if case['family']=='clean':write(mp,mask_bytes)
    record={**case,'image_path':ip.relative_to(root).as_posix(),'annotation_path':ap.relative_to(root).as_posix(),'image_sha256':h(ip),'annotation_sha256':h(ap),'reused_approved_pilot_pixels':reuse}
    if case['family']=='clean':record.update(mask_path=mp.relative_to(root).as_posix(),mask_sha256=h(mp))
    return record

def clean_case(case,row,root):
    stem=f"{row['puzzle_id']}__{case['font_id']}";oldip=pilot.OUT/'images'/f'{stem}.png';oldap=pilot.OUT/'annotations'/f'{stem}.json'
    reuse=oldip.exists() and row['font_pilot']=='1'
    if reuse:
        a=read(oldap)
        with Image.open(oldip) as im:image=im.copy()
        if h(oldip)!=a['image']['sha256']:raise ValueError('Approved Pilot hash mismatch')
        specs,dirs=pilot.specifications();font,_=base._font_for_render(specs[case['font_id']],dirs[case['font_id']])
        mask=np.asarray(Image.fromarray(base._render_digit_mask(row['puzzle'],font),mode='L').resize((512,512),Image.Resampling.LANCZOS))
    else:image,a,mask=pilot.render(row,case['font_id'])
    return base_record(case,image,a,mask,root,reuse)

def load_source(record,root):
    a=read(root/record['annotation_path'])
    with Image.open(root/record['image_path']) as im:rgb=np.asarray(im).copy()
    with Image.open(root/record['mask_path']) as im:mask=np.asarray(im).copy()
    return rgb,a,mask

def generate(cases,root):
    cv2.setNumThreads(1);rows=sources();records=[];timings=defaultdict(list);clean={}
    identity={'version':VERSION,'generator_source_sha256':h(Path(__file__)),'plan_sha256':h(PLAN),'selection_sha256':h(MANIFEST),'panel_sha256':h(PANEL),'font_register_sha256':h(pilot.REGISTER),'case_count':len(cases),'pillow':PIL.__version__,'numpy':np.__version__,'opencv':cv2.__version__}
    write(root/'run-identity.json',json_bytes(identity))
    grid=np.asarray(Image.fromarray(255-base._draw_grid()[:,:,0],mode='L').resize((512,512),Image.Resampling.LANCZOS))
    write(root/'grid-reference-mask.png',base._encode_png(Image.fromarray(grid,mode='L')))
    for case in [c for c in cases if c['family']=='clean']:
        t=time.perf_counter();r=clean_case(case,rows[case['puzzle_id']],root);records.append(r);clean[(r['puzzle_id'],r['font_id'])]=r;timings['clean_reuse' if r['reused_approved_pilot_pixels'] else 'clean_new'].append(time.perf_counter()-t)
        if len(records)%36==0:print(f'clean {len(records)}/{sum(c["family"]=="clean" for c in cases)}',flush=True)
    cache={}
    for case in [c for c in cases if c['family']!='clean']:
        t=time.perf_counter();pair=(case['puzzle_id'],case['font_id']);source=clean[pair]
        if pair not in cache:cache[pair]=load_source(source,root)
        rgb,a,mask=cache[pair]
        if case['family'] in ('crop-translation','board-corner'):
            estimated,forward,inverse=estimated_geometry(case);quads=crop_quads(a,inverse)
            try:
                crops,stats=measure(np.asarray(Image.fromarray(rgb).convert('L')),a,mask,grid,quads);error=None
            except ValueError as ex:crops=None;stats=[];error=str(ex)
            obj={'schema_name':'stage5d-extraction-case','schema_version':1,'case':case,'puzzle':a['puzzle'],'split':'development','source_image_unchanged':True,'source_image_path':source['image_path'],'source_image_sha256':source['image_sha256'],'source_annotation_path':source['annotation_path'],'source_annotation_sha256':source['annotation_sha256'],'crop_policy':'inner-cell-crop-v2','crop_size':[42,42],'reference_geometry':a['geometry'],'estimated_board_corners_source_px':estimated.tolist(),'source_to_estimated_canonical_edge_matrix':forward.tolist(),'estimated_canonical_to_source_edge_matrix':inverse.tolist(),'estimated_grid_intersections_source_px':transform_edge_points(inverse,np.asarray(a['geometry']['grid_intersections_final_px']).reshape(-1,2)).reshape(10,10,2).tolist(),'requested_crop_quads_source_px':[q.tolist() for q in quads],'intended_perturbation_failure':error,'qa_cells':stats}
            ap=root/'annotations'/f"{case['case_id']}.json";write(ap,json_bytes(obj));record={**case,'annotation_path':ap.relative_to(root).as_posix(),'annotation_sha256':h(ap),'source_case_id':source['case_id'],'intentional_geometry_diagnostic':True,'extraction_failure':error}
            if crops is not None:
                cp=root/'crops'/f"{case['case_id']}.npy";write(cp,encode_array(crops));record.update(crops_path=cp.relative_to(root).as_posix(),crops_sha256=h(cp))
        else:
            output,actual=photo_transform(rgb,case);derived=deepcopy(a);derived['photometric_operation']={'family':case['family'],'parameters':case['parameters'],'actual':actual,'other_effects':'identity','geometry_unchanged':True,'source_case_id':source['case_id'],'source_image_sha256':source['image_sha256']}
            record=base_record(case,Image.fromarray(output,mode='RGB'),derived,mask,root)
            record['source_case_id']=source['case_id']
        records.append(record);timings[case['family']].append(time.perf_counter()-t)
    records.sort(key=lambda r:r['case_id']);write(root/'dataset-manifest.jsonl',b''.join(json_bytes(r) for r in records))
    write(root/'run-configuration.json',json_bytes({'schema_version':1,'version':VERSION,'selection_sha256':EXPECTED_SELECTION,'ocr_panel_sha256':EXPECTED_PANEL,'font_register_sha256':h(pilot.REGISTER),'generator_source_sha256':h(Path(__file__)),'base_renderer_source_sha256':h(Path(base.__file__)),'production_augmentation_source_sha256':h(ROOT/'src/render_augmentations.py'),'parameter_plan_sha256':h(PLAN),'case_count':len(cases),'master_seed':SEED,'pillow':PIL.__version__,'numpy':np.__version__,'opencv':cv2.__version__,'role':'development','real_photos_generated':0}))
    return records,dict(timings)

def validate(root,make_sheets=True):
    start=time.perf_counter();records=[json.loads(line) for line in (root/'dataset-manifest.jsonl').read_text().splitlines()];lookup={r['case_id']:r for r in records};rows=sources();qa=[]
    if len(lookup)!=len(records):raise ValueError('Duplicate cases')
    planned={c['case_id']:c for c in build_plan()}
    config=read(root/'run-configuration.json')
    if config['selection_sha256']!=h(MANIFEST) or config['ocr_panel_sha256']!=h(PANEL):raise ValueError('Source pins changed')
    with Image.open(root/'grid-reference-mask.png') as im:grid=np.asarray(im).copy()
    cache={};replays=Counter();clean_replayed=set();qa_timing=defaultdict(list)
    for r in records:
        case_started=time.perf_counter()
        case=planned[r['case_id']]
        for k in case:
            if case[k]!=r[k]:raise ValueError(f'Parameter mismatch: {r["case_id"]}/{k}')
        ap=root/r['annotation_path'];a=read(ap)
        if h(ap)!=r['annotation_sha256']:raise ValueError('Annotation hash')
        if a['puzzle']!=rows[r['puzzle_id']]['puzzle'] or a['split']!='development':raise ValueError('Labels/role')
        if 'solution' in a:raise ValueError('Solution in annotation')
        family=r['family']
        if family=='clean':
            rgb,ann,mask=load_source(r,root)
            if h(root/r['mask_path'])!=r['mask_sha256']:raise ValueError('Digit mask hash')
            pilot.verify(root/r['image_path'],ap,rows[r['puzzle_id']],mask)
            if r['font_id'] not in clean_replayed:
                replay,_,replay_mask=pilot.render(rows[r['puzzle_id']],r['font_id'])
                if base._encode_png(replay)!=(root/r['image_path']).read_bytes():raise ValueError('Clean pixel replay')
                np.testing.assert_array_equal(mask,replay_mask);clean_replayed.add(r['font_id'])
            crops,stats=measure(np.asarray(Image.fromarray(rgb).convert('L')),ann,mask,grid,crop_quads(ann))
        else:
            source=lookup[r['source_case_id']]
            if source['case_id'] not in cache:cache[source['case_id']]=load_source(source,root)
            rgb,ann,mask=cache[source['case_id']]
            if family in ('crop-translation','board-corner'):
                estimated,fwd,inv=estimated_geometry(case)
                np.testing.assert_allclose(a['source_to_estimated_canonical_edge_matrix'],fwd,atol=1e-12,rtol=0)
                np.testing.assert_allclose(a['estimated_board_corners_source_px'],estimated,atol=1e-12,rtol=0)
                qs=crop_quads(ann,inv);np.testing.assert_allclose(a['requested_crop_quads_source_px'],qs,atol=1e-12,rtol=0)
                try:crops,stats=measure(np.asarray(Image.fromarray(rgb).convert('L')),ann,mask,grid,qs);error=None
                except ValueError as ex:stats=[];error=str(ex)
                if error!=r['extraction_failure']:raise ValueError('Geometry failure mismatch')
                if error is None:
                    if h(root/r['crops_path'])!=r['crops_sha256']:raise ValueError('Crop hash')
                    np.testing.assert_array_equal(crops,np.load(root/r['crops_path'],allow_pickle=False))
                    if stats!=a['qa_cells']:raise ValueError('Geometry QA mismatch')
            else:
                with Image.open(root/r['image_path']) as im:
                    if im.mode!='RGB' or im.size!=(512,512) or im.format!='PNG':raise ValueError('Image format')
                    actual=np.asarray(im).copy()
                expected,metadata=photo_transform(rgb,case);np.testing.assert_array_equal(actual,expected);replays[family]+=1
                if a['geometry']!=ann['geometry']:raise ValueError('Photometric geometry changed')
                if metadata!=a['photometric_operation']['actual']:raise ValueError('Operation details')
                crops,stats=measure(np.asarray(Image.fromarray(actual).convert('L')),ann,mask,grid,crop_quads(ann))
        if 'image_path' in r:
            if h(root/r['image_path'])!=r['image_sha256'] or a['image']['sha256']!=r['image_sha256']:raise ValueError('Image hash')
            if a['renderer']['font']['font_id']!=r['font_id']:raise ValueError('Font identity')
            if a['renderer']['crop_policy']['version']!='inner-cell-crop-v2':raise ValueError('Crop policy')
        if family not in ('crop-translation','board-corner') and any(c['digit_core_lost'] or c['digit_support_lost'] for c in stats):raise ValueError('Unintended source renderer clipping')
        qa.append({'case_id':r['case_id'],'puzzle_id':r['puzzle_id'],'font_id':r['font_id'],'family':family,'severity':r['severity'],'extraction_failure':r.get('extraction_failure'),'retention_semantics':'Source digit-mask geometric inclusion, not post-blur/JPEG identifiability','blank_metric_semantics':'Median-minus-20 diagnostic may include illumination/codec effects, not all flags prove grid leakage','summary':summarize(stats),'cells':stats})
        qa_timing[family].append(time.perf_counter()-case_started)
    counts=Counter(r['family'] for r in records)
    if config['case_count']==684 and counts!=Counter({'clean':360,'crop-translation':54,'board-corner':54,'blur':54,'shadow':54,'contrast':54,'jpeg':54}):raise ValueError('Incomplete core')
    panel=read_csv(PANEL);missing=[c for c in panel if c['case_id'] not in lookup]
    if config['case_count']==684 and (len(missing)!=18 or any(c['role']!='real-development-pilot' for c in missing)):raise ValueError('Fixed-panel coverage')
    groups=[]
    for key in sorted({(r['family'],r['severity'],r['font_id']) for r in qa}):
        group=[r for r in qa if (r['family'],r['severity'],r['font_id'])==key];cells=[c for r in group for c in r['cells']]
        groups.append({'family':key[0],'severity':key[1],'font_id':key[2],'cases':len(group),**summarize(cells)})
    report={'status':'AUTOMATIC_QA_PASS_OWNER_VISUAL_REVIEW_PENDING','cases':len(records),'unique_puzzles':len({r['puzzle_id'] for r in records}),'families':dict(counts),'scene_pngs':sum('image_path' in r for r in records),'geometric_crop_sets':sum('crops_path' in r for r in records),'pilot_reused_count':sum(r.get('reused_approved_pilot_pixels',False) for r in records),'generation_errors':0,'intentional_extraction_failures':sum(bool(r['extraction_failure']) for r in qa),'geometry_support_lost':sum(r['summary']['digit_support_lost'] for r in qa if r['family'] in ('crop-translation','board-corner')),'geometry_core_lost':sum(r['summary']['digit_core_lost'] for r in qa if r['family'] in ('crop-translation','board-corner')),'photometric_exact_replays':dict(replays),'manifest_sha256':h(root/'dataset-manifest.jsonl'),'plan_sha256':h(PLAN),'fixed_panel_synthetic_available':sum(c['case_id'] in lookup for c in panel),'fixed_panel_real_pending':18,'groups':groups,'qa_seconds':time.perf_counter()-start,'all_cells_file':'qa/cell-evidence.jsonl'}
    report['qa_timings_seconds']=dict(qa_timing);report['clean_font_exact_spot_replays']=len(clean_replayed)
    (root/'qa').mkdir(exist_ok=True);(root/'qa/cell-evidence.jsonl').write_bytes(b''.join(json_bytes(r) for r in qa));(root/'qa/report.json').write_bytes(json_bytes(report))
    if make_sheets:contact_sheets(root,records,qa)
    return report

def contact_sheets(root,records,qa):
    lookup={r['case_id']:r for r in records};qmap={r['case_id']:r for r in qa};rows=sources()
    for family,severity in sorted({(r['family'],r['severity']) for r in records if r['family']!='clean'}):
        group=[r for r in records if r['family']==family and r['severity']==severity];chosen=[]
        for bucket in ('0','1','2'):
            eligible=[r for r in group if rows[r['puzzle_id']]['clue_tercile']==bucket]
            if not eligible:continue
            pid=min(r['puzzle_id'] for r in eligible)
            chosen.extend(sorted([r for r in eligible if r['puzzle_id']==pid],key=lambda r:r['font_id']))
        sheet=Image.new('RGB',(730,max(1,len(chosen))*155+35),'white');d=ImageDraw.Draw(sheet);d.text((3,5),f'{family} {severity}: baseline blank | diagnostic blank | baseline digit | diagnostic digit',fill='black')
        for j,r in enumerate(chosen):
            source=lookup[r['source_case_id']];rgb,a,mask=load_source(source,root);gray=np.asarray(Image.fromarray(rgb).convert('L'));base_crops=np.stack([rectify_gray42(gray,q) for q in crop_quads(a)])
            stats=qmap[r['case_id']]['cells']
            if not stats:continue
            if 'crops_path' in r:actual=np.load(root/r['crops_path'],allow_pickle=False)
            else:
                with Image.open(root/r['image_path']) as im:g=np.asarray(im.convert('L'))
                actual=np.stack([rectify_gray42(g,q) for q in crop_quads(a)])
            blank=max((c for c in stats if c['is_blank']),key=lambda c:(c['affected_pixels'],c['reference_grid_support_in_window'],-c['cell_index']))['cell_index']
            digit=max((c for c in stats if not c['is_blank']),key=lambda c:(c['digit_support_lost'],float(np.abs(actual[c['cell_index']].astype(float)-base_crops[c['cell_index']]).mean()),-c['cell_index']))['cell_index']
            d.text((4,j*155+40),r['font_id'],fill='black');d.text((4,j*155+55),r['puzzle_id'][:12],fill='black');d.text((4,j*155+70),f'cells {blank},{digit}',fill='black')
            for k,array in enumerate((base_crops[blank],actual[blank],base_crops[digit],actual[digit])):sheet.paste(Image.fromarray(array).resize((126,126),Image.Resampling.NEAREST),(195+k*132,j*155+30))
        sheet.save(root/'qa'/f'{family}-{severity}-crops.png')
    # Whole-board overview complements the crop sheets for readability review.
    scene=[r for r in records if r['family'] in ('blur','shadow','contrast','jpeg')]
    if scene:
        target=min((r['puzzle_id'],r['font_id']) for r in scene)
        sheet=Image.new('RGB',(4*240,2*280),'white');d=ImageDraw.Draw(sheet)
        for i,(family,severity) in enumerate((f,s) for f in ('blur','shadow','contrast','jpeg') for s in ('low','medium')):
            r=next(x for x in scene if (x['family'],x['severity'])==(family,severity) and (x['puzzle_id'],x['font_id'])==target);x=(i//2)*240;y=(i%2)*280
            with Image.open(root/r['image_path']) as im:sheet.paste(im.resize((232,232),Image.Resampling.LANCZOS),(x,y+40))
            d.text((x+4,y+4),f'{family} {severity}',fill='black')
            d.text((x+4,y+18),f'{r["font_id"]} {r["puzzle_id"][:12]}',fill='black')
        sheet.save(root/'qa/quality-overview.png')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('plan','benchmark','generate','validate'));args=parser.parse_args()
    cases=build_plan();write(PLAN,b''.join(json_bytes(c) for c in cases))
    if args.action=='plan':print('684 immutable planned cases; 234 fixed OCR synthetic IDs + 18 pending real photos.');return
    root=BENCH if args.action=='benchmark' else OUT
    if args.action=='validate':print(json.dumps(validate(root),indent=2));return
    if args.action=='benchmark':
        rows=list(sources().values());p=next(r for r in rows if r['font_pilot']=='1');n=next(r for r in rows if r['font_pilot']=='0')
        cases=[c for c in cases if (c['family']=='clean' and c['puzzle_id'] in (p['puzzle_id'],n['puzzle_id'])) or (c['family']!='clean' and c['puzzle_id']==p['puzzle_id'])]
    started=time.perf_counter();records,timing=generate(cases,root);report=validate(root)
    resource={'wall_seconds':time.perf_counter()-started,'case_timings_seconds':timing,'scope':'benchmark' if args.action=='benchmark' else 'full_synthetic_core','scene_pair_bytes':sum(p.stat().st_size for p in root.rglob('*') if p.is_file())}
    (root/'qa/execution.json').write_bytes(json_bytes(resource))
    summary={k:v for k,v in report.items() if k not in ('groups','qa_timings_seconds')};summary.update({k:v for k,v in resource.items() if k!='case_timings_seconds'})
    if args.action=='benchmark':
        weights={'clean_new':324,'clean_reuse':36,**{f:54 for f in ('crop-translation','board-corner','blur','shadow','contrast','jpeg')}}
        gen_est=sum(float(np.mean(v))*weights[k] for k,v in timing.items())
        qa_est=sum(float(np.mean(v))*(360 if k=='clean' else 54) for k,v in report['qa_timings_seconds'].items())
        summary['estimated_core_generation_plus_qa_seconds']=gen_est+qa_est
        summary['estimate_note']='Extrapolation, excludes final serialization/sheets and startup; inspect before authorizing full local execution.'
        (root/'qa/benchmark-estimate.json').write_bytes(json_bytes(summary))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
