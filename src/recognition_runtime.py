"""Frozen accepted ink-ocr adapter. Image input only; never reference labels/solver."""
from dataclasses import asdict
from io import BytesIO
import importlib.metadata
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from src import ink_ocr_candidate as c
from src import grid_detection as grid
from src import versioned_json as j
e=c.e
FREEZE=e.ROOT/'metadata/manifests/recognition-ink-ocr-v1.json'
SOURCES=['src/recognition_runtime.py','src/versioned_json.py','src/grid_detection.py',
         'src/recognition_crops.py','src/geometry.py','src/diagnostic_preprocessing.py',
         'src/benchmark_recognition.py','src/ink_ocr_candidate.py','src/ocr_improvement_experiments.py',
         'src/stage5d_evaluation.py']
POLICY={'architecture':'recognition-ink-ocr-v1','crop_policy':'inner-cell-crop-v2','crop_inset_px':4,
        'gray_shape':[42,42],'svm':'svm-256-C1','svm_arm':'B','ocr_arm':'raw_A',
        'blank':e.CONFIG['blank'],'routing':['blank_with_ink','low_margin_rank','sudoku_conflict'],
        'low_margin_nonblank_per_board':5,'margin_tie':'row-major','centering':False,
        'replacement':'only_blank_with_ink_and_valid_single_digit','new_conflict':'reject',
        'review':'original_ink_ocr_unresolved_evidence_plus_remaining_conflicts',
        'user_confirmation':'all81_required_before_solving','score_calibration':False,
        'easyocr':e.CONFIG['easyocr'],'threads':2,'detector_version':grid.VERSION,'detector_config':asdict(grid.GridConfig())}

def freeze_architecture():
    plan=e.read(c.OUT/'candidate.json');j.verify(plan)
    if e.digest(c.OUT/'candidate.json')!='d4779cc214c9f79bf347b53f248334e397d8050af3954d7a16e3a7c82ddc767f':raise ValueError('Accepted candidate changed')
    checks=[j.verify(j.read(p)) for p in (c.OUT/'timing/cases').glob('*.json')]
    if len(checks)!=54:raise ValueError('Timing evidence incomplete')
    audit=e.read(e.ROOT/'artifacts/ink-ocr-final-review-20261208/audit.json')
    if not all(v['lost_boards']==0 and v['new_errors']==0 for v in audit['protected'].values()):raise ValueError('Protection evidence')
    evidence=['artifacts/ink-ocr-candidate-v1/candidate.json','artifacts/ink-ocr-candidate-v1/protected/completion.json',
       'artifacts/ink-ocr-candidate-v1/protected/report.json','artifacts/ink-ocr-candidate-v1/timing/completion.json',
       'artifacts/ink-ocr-candidate-v1/timing/report.json','artifacts/ink-ocr-final-review-20261208/audit.json',
       'docs/ink-ocr-final-protection-and-timing-review.md']
    record={'schema_name':'sudoku-recognition-architecture','schema_version':1,'architecture_version':POLICY['architecture'],
        'approval':'owner accepted recognition with mandatory full-board user confirmation;2026-12-08',
        'policy':POLICY,'models':plan['models'],'versions':plan['versions'],
        'sources':{p:e.digest(e.ROOT/p) for p in SOURCES},'evidence':{p:e.digest(e.ROOT/p) for p in evidence},
        'scientific_limits':['development_only_not_final_Test','real18photos_only6independent_puzzles',
           'real14_of18_exact_6errors','synthetic73errors_2individually_unflagged_but_boards_flagged',
           'cell_flags_do_not_certify_other_cells','grid_curvature_and_border_contamination_remain'],
        'performance':{'real_exact':[14,18],'real_errors':6,'validation_exact':[1200,1200],
             'synthetic_exact':[657,684],'synthetic_errors':73,'warm_median_ms':133.4483500031638,'warm_p95_ms':248.87038999440797},
        'legacy_hash_compatibility':dict(zip(('v2','legacy','timing'),(j.FORMAT,'legacy-v1','legacy-timing-integer-keys-v1')))}
    result=j.write(FREEZE,record);verify_freeze();return result

def verify_freeze():
    record=j.read(FREEZE)
    if record['policy']!=POLICY:raise ValueError('Frozen policy changed')
    for p,h in record['sources'].items():
        if e.digest(e.ROOT/p)!=h:raise ValueError('Frozen source changed: '+p)
    for name,version in record['versions'].items():
        # PyTorch's macOS wheel uses the same release number without the CPU-build suffix.
        if sys.platform == 'darwin' and name == 'torch':
            version = version.removesuffix('+cpu')
        if importlib.metadata.version(name)!=version:raise ValueError('Frozen dependency changed: '+name)
    for key,p in [('svm_sha256','artifacts/stage5c/svm-C1.0.joblib'),('ocr_sha256','artifacts/stage5b/easyocr-weights/english_g2.pth')]:
        if e.digest(e.ROOT/p)!=record['models'][key]:raise ValueError('Frozen model changed')
    return record

def png(im):
    stream=BytesIO();Image.fromarray(im).save(stream,format='PNG');return stream.getvalue()

class Pipeline:
    def __init__(self,models=None,verify=True,detector=None,extractor=None):
        self.record=verify_freeze() if verify else {'architecture_version':'test','models':{},'policy':POLICY}
        self.model_hash=e.digest(FREEZE) if verify else 'test'
        self.models=models;self.detector=detector or grid.detect_grid;self.extractor=extractor or grid.extract_cells
    def load_models(self):
        if self.models is None:
            import joblib
            svm=joblib.load(e.ROOT/'artifacts/stage5c/svm-C1.0.joblib');ocr=e.predictor('easyocr-auto')
            if svm.classes_.tolist()!=list(range(10)):raise ValueError('SVM class order')
            self.models=(svm,ocr)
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
        result=c.timed_board(raw,*self.models)
        timings.update(result['times_seconds']);timings['request_compute_total']=time.perf_counter()-start
        policy=result['policy'];base=result['base_predictions'];s=np.array(result['svm_scores']);ordered=np.sort(s,axis=1)
        margins=ordered[:,-1]-ordered[:,-2];rank=sorted(range(81),key=lambda i:(margins[i],i))
        cells=[]
        for i,g in enumerate(geometry['cells']):
            name=f'cell-{i:02}.png';assets[name]=png(raw[i]);ocr=result['ocr_cells'].get(i)
            cells.append(dict(g,prediction=policy['predictions'][i],baseline_prediction=base[i],
                 value_state='uncertain' if policy['abstain'][i] else ('predicted_blank' if policy['predictions'][i]==0 else 'predicted_digit'),
                 review_required=policy['abstain'][i],routing=result['routes'][i],decision=policy['decisions'][i],
                 scores={'kind':'uncalibrated_class_margin','classes':list(range(10)),'values':s[i].tolist()},
                 margin=float(margins[i]),margin_rank=rank.index(i)+1,ocr=ocr,crop_asset=name))
        response.update(status='review_required',raw_grid=np.array(policy['predictions']).reshape(9,9).tolist(),
            baseline_grid=np.array(base).reshape(9,9).tolist(),cells=cells,extraction=geometry,
            review={'required':True,'scope':'all81','flagged_indices':[i for i,v in enumerate(policy['abstain']) if v]},
            automatic_edits=[d for d in policy['decisions'] if d['old']!=d['new']])
        return response,assets

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');a=p.parse_args()
    if a.freeze:print('FROZEN',freeze_architecture()['architecture_version'],e.digest(FREEZE))
    else:print('VERIFIED',verify_freeze()['architecture_version'])
