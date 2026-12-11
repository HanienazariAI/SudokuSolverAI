"""Versioned production Group Fusion; original frozen runtime remains untouched."""
from pathlib import Path
from io import BytesIO
import time
import numpy as np
from PIL import Image
from src import recognition_runtime as old,recovery_fusion as fusion,versioned_json as j
from src import grid_detection as grid

e=old.e;c=old.c;png=old.png
VERSION='recognition-group-ink-ocr-v1'
FREEZE=e.ROOT/'metadata/manifests'/f'{VERSION}.json'
POLICY=dict(old.POLICY,architecture=VERSION,fusion=fusion.CONFIG,
    review='group components + unresolved OCR + remaining baseline conflicts; all81 confirmation',
    adaptive_preprocessing=False,gaussian=False,geometry_fallback=False)
SOURCES=['src/group_recognition_runtime.py','src/recovery_fusion.py','src/recognition_selection.py','src/stage7_api.py']

def freeze_architecture():
    baseline=old.verify_freeze();root=e.ROOT/'artifacts/recognition-recovery-candidate-v1'
    evidence=[root/'group-completion.json',root/'group-screen/report.json',root/'group-protected/report.json']
    completion=j.read(evidence[0]);assert completion['cases']==1904
    for rel,h in completion['case_files'].items():
        if e.digest(root/rel)!=h:raise ValueError('Protected Group record changed')
    for p in evidence[1:]:
        for value in j.read(p).values():
            if isinstance(value,dict) and not value['pass']:raise ValueError('Group preservation gate failed')
    rec={'schema_name':'sudoku-recognition-architecture','schema_version':1,'architecture_version':VERSION,
      'approval':'owner authorized Group-only production integration;2026-12-11',
      'policy':POLICY,'models':baseline['models'],'versions':baseline['versions'],
      'baseline_manifest_sha256':e.digest(old.FREEZE),'sources':{p:e.digest(e.ROOT/p) for p in SOURCES},
      'evidence':{str(p.relative_to(e.ROOT)):e.digest(p) for p in evidence},
      'performance_development_only':{'real_exact':[14,18],'real_errors':6,'validation_exact':[1200,1200],
        'diagnostic_exact':[657,684],'diagnostic_errors':73,'monitor_errors':[55,31],'monitor_exact':[0,2]},
      'limits':['no independent new-photo evaluation yet','real development only6puzzles',
        'official Stage8 belongs to recognition-ink-ocr-v1 only','all81cells require user confirmation',
        'no flag absence or solvability certifies OCR','periodic display texture remains difficult']}
    return j.write(FREEZE,rec)

def verify_freeze():
    baseline=old.verify_freeze();rec=j.read(FREEZE)
    if rec['policy']!=POLICY or rec['baseline_manifest_sha256']!=e.digest(old.FREEZE):raise ValueError('Group policy/baseline changed')
    if rec['models']!=baseline['models'] or rec['versions']!=baseline['versions']:raise ValueError('Group model/dependency mismatch')
    for p,h in {**rec['sources'],**rec['evidence']}.items():
        if e.digest(e.ROOT/p)!=h:raise ValueError('Group pinned source/evidence changed:'+p)
    return rec

def timed_board(raw,model,ocr):
    from src.benchmark_recognition import hog_features
    start=time.perf_counter();times={}
    t=time.perf_counter();b=e.transform(raw,'B');times['preprocessing']=time.perf_counter()-t
    t=time.perf_counter();h=hog_features(b);times['hog']=time.perf_counter()-t
    t=time.perf_counter();scores=model.decision_function(h);times['svm']=time.perf_counter()-t
    base={'predictions':scores.argmax(1).tolist(),'scores':{'values':scores.tolist()}}
    t=time.perf_counter();features=[e.ink(im) for im in b];routes=c.route(base,features);times['routing_and_pixel']=time.perf_counter()-t
    t=time.perf_counter();cells={i:c.parse(ocr(raw[i])) for i,rs in enumerate(routes) if rs};times['selective_easyocr']=time.perf_counter()-t
    t=time.perf_counter();policy=fusion.group_fuse(base,features,{'predictions':[cells[i]['prediction'] if i in cells else None for i in range(81)]});times['fusion']=time.perf_counter()-t
    times['total_warm']=time.perf_counter()-start
    return {'policy':policy,'base_predictions':base['predictions'],'svm_scores':scores.tolist(),'ocr_cells':cells,'routes':routes,'times_seconds':times}

class Pipeline(old.Pipeline):
    def __init__(self,models=None,verify=True,detector=None,extractor=None):
        self.record=verify_freeze() if verify else {'architecture_version':VERSION,'models':{},'versions':{}}
        self.model_hash=e.digest(FREEZE) if verify else 'test'
        self.models=models;self.detector=detector or grid.detect_grid;self.extractor=extractor or grid.extract_cells

    def recognize(self,data):
        start=time.perf_counter();timings={}
        with Image.open(BytesIO(data)) as im:
            if im.format not in ('JPEG','PNG','WEBP'):raise ValueError('unsupported_image_format')
            if im.width*im.height>25_000_000:raise ValueError('decoded_pixel_limit')
            if getattr(im,'n_frames',1)!=1:raise ValueError('animated_images_unsupported')
        t=time.perf_counter();rgb,metadata=grid.decode_image(data);timings['decode']=time.perf_counter()-t
        t=time.perf_counter();detection=self.detector(rgb);timings['detect']=time.perf_counter()-t
        response={'schema_name':'sudoku-recognition-response','schema_version':1,'status':detection['status'],
           'image':metadata,'detection':detection,'raw_grid':None,'baseline_grid':None,'cells':[],
           'review':{'required':True,'scope':'all81'},'provenance':{'architecture':self.record['architecture_version'],
            'freeze_sha256':self.model_hash,'models':self.record['models'],'versions':self.record.get('versions',{}),'hash_format':j.FORMAT},'timings_seconds':timings}
        assets={'display.png':png(rgb)}
        if detection['status']!='detected':return response,assets
        t=time.perf_counter();raw,geometry=self.extractor(rgb,np.array(detection['board_corners_edge_xy']));timings['extract']=time.perf_counter()-t
        e.pixels_ok(raw);t=time.perf_counter();self.load_models();timings['model_access_or_cold_load']=time.perf_counter()-t
        # The accepted candidate's timed live path is the deployed recognition path.
        result=timed_board(raw,*self.models)
        timings.update(result['times_seconds']);timings['request_compute_total']=time.perf_counter()-start
        policy=result['policy'];base=result['base_predictions'];s=np.array(result['svm_scores']);ordered=np.sort(s,axis=1)
        margins=ordered[:,-1]-ordered[:,-2];rank=sorted(range(81),key=lambda i:(margins[i],i))
        cells=[]
        membership={i:nodes for nodes in policy['components'] if len(nodes)>1 for i in nodes}
        for i,g in enumerate(geometry['cells']):
            name=f'cell-{i:02}.png';assets[name]=png(raw[i]);ocr=result['ocr_cells'].get(i)
            cells.append(dict(g,prediction=policy['predictions'][i],baseline_prediction=base[i],
                 value_state='uncertain' if policy['abstain'][i] else ('predicted_blank' if policy['predictions'][i]==0 else 'predicted_digit'),
                 review_required=policy['abstain'][i],review_group_indices=membership.get(i,[]),routing=result['routes'][i],decision=policy['decisions'][i],
                 scores={'kind':'uncalibrated_class_margin','classes':list(range(10)),'values':s[i].tolist()},
                 margin=float(margins[i]),margin_rank=rank.index(i)+1,ocr=ocr,crop_asset=name))
        response.update(status='review_required',raw_grid=np.array(policy['predictions']).reshape(9,9).tolist(),
            baseline_grid=np.array(base).reshape(9,9).tolist(),cells=cells,extraction=geometry,
            review={'required':True,'scope':'all81','flagged_indices':[i for i,v in enumerate(policy['abstain']) if v]},
            fusion_groups=policy['components'],automatic_edits=[d for d in policy['decisions'] if d['old']!=d['new']])
        return response,assets
