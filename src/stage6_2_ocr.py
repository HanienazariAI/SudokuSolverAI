"""Paired saved automatic/manual geometry experiment. No detector or training."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

from src import stage5d_evaluation as io
from src.diagnostic_preprocessing import CONFIG, transform
from src.preprocessing_experiment import digest, pinned_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/stage6-2-ocr-v1'
GRID=ROOT/'artifacts/stage6-1-development-v1'
VERSION='automatic-manual-geometry-svm-v1'
MANUAL_COMPLETIONS={'A':'3a7a09d42a7ebb8743b7e7c240cb9f227b3af5b47d875e76685d859ceda31982',
                    'B':'23a0f617d4a872022e24d1eccc1ce96f74e5323869eeb2826c71fc61f25f371f'}
SOURCE_FILES=('src/stage6_2_ocr.py','src/stage5d_evaluation.py',
              'src/preprocessing_experiment.py','src/diagnostic_preprocessing.py',
              'src/benchmark_recognition.py','src/recognition_crops.py','src/geometry.py')


def source_pins():return {p:digest(ROOT/p) for p in SOURCE_FILES}


def byte_hash(x):return hashlib.sha256(x.tobytes()).hexdigest()


def check_scores(predictions,scores):
    p=np.asarray(predictions);s=np.asarray(scores.get('values',[]))
    if (p.shape!=(81,) or not np.issubdtype(p.dtype,np.integer) or
        (p<0).any() or (p>9).any() or s.shape!=(81,10) or
        not np.isfinite(s).all() or scores.get('classes')!=list(range(10)) or
        scores.get('kind')!='uncalibrated_class_margin' or not np.array_equal(p,s.argmax(1))):
        raise ValueError('invalid SVM predictions/margins/class order')


def manual_record(info,labels):
    path=ROOT/info['path'];io.check(path,info['sha256']);r=io.read(path)
    body={k:v for k,v in r.items() if k!='payload_sha256'}
    if io.payload_hash(body)!=r.get('payload_sha256') or r['labels']!=labels:
        raise ValueError('manual baseline payload/label mismatch')
    check_scores(r['predictions'],r['scores'])
    return r


def automatic_inputs(row,arm):
    path=ROOT/row['automatic_path'];io.check(path,row['automatic_file_sha256'])
    x=np.load(path,allow_pickle=False)
    if x.shape!=(81,42,42) or x.dtype!=np.uint8 or byte_hash(x)!=row['automatic_bytes_sha256']:
        raise ValueError('automatic crop shape/type/bytes changed')
    z=transform(x,arm)
    if byte_hash(z)!=row['transformed_sha256'][arm]:raise ValueError('preprocessing bytes changed')
    return z


def prepare():
    """Input checks + hashes + transforms only. Never load a predictor."""
    frozen=io.verify_freeze();identity=io.read(GRID/'identity.json');summary=io.read(GRID/'summary.json')
    if (summary['images']!=18 or summary['identity']!=identity or
        summary['statuses']!={'detected':18} or summary['recognition_executed']):
        raise ValueError('Stage 6.1 inventory/status changed; explicit review required')
    for path,checksum in identity['source_hashes'].items():io.check(ROOT/path,checksum)
    model_path=ROOT/'artifacts/stage5c'/io.MODELS['svm'][0];io.check(model_path,io.MODELS['svm'][1])
    manual_dirs={'A':io.OUT/'svm','B':ROOT/'artifacts/stage5d-preprocessing-v1/svm-B'}
    for arm,folder in manual_dirs.items():io.check(folder/'completion.json',MANUAL_COMPLETIONS[arm])
    completions={arm:io.read(folder/'completion.json') for arm,folder in manual_dirs.items()}
    inputs={str(io.FREEZE.relative_to(ROOT)):digest(io.FREEZE),
            str(model_path.relative_to(ROOT)):io.MODELS['svm'][1]}
    for p in (GRID/'identity.json',GRID/'summary.json',*(f/'completion.json' for f in manual_dirs.values())):
        inputs[str(p.relative_to(ROOT))]=digest(p)
    rows=[]
    for ap in sorted((io.REAL/'annotations').glob('*.json')):
        ref=io.read(ap);slot=ref['slot'];evaluation=io.read(GRID/slot/'evaluation.json')
        result=io.read(GRID/slot/'result.json')
        if evaluation!=next(r for r in summary['records'] if r['slot']==slot):raise ValueError('summary mismatch')
        if evaluation['reference_sha256']!=digest(ap) or evaluation['identity']!=identity:
            raise ValueError('reference or detector identity mismatch')
        for name,checksum in evaluation['artifact_hashes'].items():
            p=GRID/slot/name;io.check(p,checksum);inputs[str(p.relative_to(ROOT))]=checksum
        for p in (ap,GRID/slot/'evaluation.json'):
            inputs[str(p.relative_to(ROOT))]=digest(p)
        if (result['detection']['image_sha256']!=ref['original_sha256'] or result['recognition_executed'] or
            result['geometry']['crop_policy']!='inner-cell-crop-v2' or result['geometry']['inset_px']!=4):
            raise ValueError('source/crop policy mismatch')
        original=ROOT/ref['original_path'];io.check(original,ref['original_sha256'])
        inputs[str(original.relative_to(ROOT))]=ref['original_sha256']
        cid=ref['fixed_panel_case_id'];labels=list(map(int,ref['puzzle_transcribed']))
        row={'slot':slot,'case_id':cid,'puzzle_id':ref['puzzle_id'],
             'condition':slot.split('_',1)[1],'labels':labels,'reference_sha256':digest(ap),
             'automatic_path':str((GRID/slot/'crops.npy').relative_to(ROOT)),
             'automatic_file_sha256':digest(GRID/slot/'crops.npy'),'manual':{}}
        x=np.load(ROOT/row['automatic_path'],allow_pickle=False)
        if x.shape!=(81,42,42) or x.dtype!=np.uint8:raise ValueError('crop shape/type')
        row['automatic_bytes_sha256']=byte_hash(x)
        row['transformed_sha256']={arm:byte_hash(transform(x,arm)) for arm in ('A','B')}
        manual=np.stack([np.array(Image.open(ROOT/c['crop_path'])) for c in ref['cells']])
        if manual.shape!=(81,42,42) or manual.dtype!=np.uint8:raise ValueError('manual crop shape/type')
        for arm,folder in manual_dirs.items():
            path=folder/(cid+'.json');checksum=completions[arm]['case_hashes'][cid]
            info={'path':str(path.relative_to(ROOT)),'sha256':checksum};r=manual_record(info,labels)
            if (r['case_id']!=cid or r['annotation_sha256']!=digest(ap) or
                r['metadata']['puzzle_id']!=ref['puzzle_id'] or r['identity']['model']!='svm'):
                raise ValueError('manual source identity changed')
            if arm=='B' and (r['identity']['arm']!='B' or
                r['source_crop_sha256']!=byte_hash(manual) or
                r['transformed_crop_sha256']!=byte_hash(transform(manual,'B'))):
                raise ValueError('manual B pipeline/source mismatch')
            row['manual'][arm]=info;inputs[info['path']]=checksum
        rows.append(row)
    if len(rows)!=18 or len({r['slot'] for r in rows})!=18 or len({r['puzzle_id'] for r in rows})!=6:
        raise ValueError('expected eighteen photos / six puzzle groups')
    versions={n:importlib.metadata.version(n) for n in ('numpy','pillow','torch','scikit-learn','scikit-image','opencv-python-headless')}
    plan={'schema_name':'stage6-2-paired-geometry','schema_version':1,'version':VERSION,
          'model_sha256':io.MODELS['svm'][1],'detector_identity':identity,'source_pins':source_pins(),
          'input_pins':inputs,'versions':versions,'threads':2,'arms':['A','B'],
          'preprocessing':CONFIG,'rows':rows,'scope':'real development only; six independent puzzle groups',
          'comparison':'within each arm ONLY extraction geometry differs; manual predictions never rerun'}
    OUT.mkdir(parents=True,exist_ok=True);pinned_json(OUT/'plan.json',plan)
    pinned_json(OUT/'preparation.json',{'status':'READY_NO_MODEL_INFERENCE','plan_sha256':digest(OUT/'plan.json'),
                'photos':18,'crops_per_arm':1458,'new_predictions_both_arms':2916,'model_loaded':False,
                'frozen_reference_files_checked':len(frozen['files_sha256'])})
    print('PREPARATION PASS: 18 photos, 1458 crops/arm, A and B ready; no model loaded.')


def verify_plan():
    plan=io.read(OUT/'plan.json');prep=io.read(OUT/'preparation.json')
    io.check(OUT/'plan.json',prep['plan_sha256'])
    if plan['version']!=VERSION or plan['source_pins']!=source_pins() or plan['preprocessing']!=CONFIG:
        raise ValueError('prepared code or preprocessing changed')
    for package,version in plan['versions'].items():
        if importlib.metadata.version(package)!=version:raise ValueError('dependency version changed')
    for path,checksum in plan['detector_identity']['source_hashes'].items():io.check(ROOT/path,checksum)
    io.verify_freeze()
    for path,checksum in plan['input_pins'].items():io.check(ROOT/path,checksum)
    return plan,prep['plan_sha256']


def verify_record(record,identity,row,arm):
    body={k:v for k,v in record.items() if k!='payload_sha256'}
    if io.payload_hash(body)!=record.get('payload_sha256') or record['identity']!=identity:
        raise ValueError('corrupt/incompatible resumed record')
    required={'slot':row['slot'],'case_id':row['case_id'],'puzzle_id':row['puzzle_id'],
              'labels':row['labels'],'automatic_file_sha256':row['automatic_file_sha256'],
              'transformed_crop_sha256':row['transformed_sha256'][arm],
              'manual_prediction_sha256':row['manual'][arm]['sha256']}
    if any(record.get(k)!=v for k,v in required.items()):raise ValueError('resumed source/label mismatch')
    check_scores(record['predictions'],record['scores'])
    for key in ('input_preprocessing_seconds','recognition_seconds'):
        if not np.isfinite(record[key]) or record[key]<0:raise ValueError('invalid timing')
    return record


def execute_arm(plan,plan_hash,arm,factory=None):
    """Owner-only inference path. Tests inject a fake factory, never a trained model."""
    if arm not in ('A','B'):raise ValueError('only approved A/B arms')
    rows=plan['rows'];folder=OUT/('svm-'+arm);folder.mkdir(parents=True,exist_ok=True)
    identity={'version':VERSION,'plan_sha256':plan_hash,'arm':arm,'model_sha256':plan['model_sha256'],
              'versions':plan['versions'],'threads':plan['threads']}
    pinned_json(folder/'identity.json',identity)
    expected={r['slot'] for r in rows}
    extra={p.stem for p in folder.glob('R*.json')}-expected
    if extra:raise ValueError('unexpected saved photo')
    # Validate every existing record before loading a model; never overwrite corruption.
    for row in rows:
        automatic_inputs(row,arm);manual_record(row['manual'][arm],row['labels'])
        p=folder/(row['slot']+'.json')
        if p.exists():verify_record(io.read(p),identity,row,arm)
    pending=[r for r in rows if not (folder/(r['slot']+'.json')).exists()]
    predict=(factory or (lambda:io.make_predictor('svm')))() if pending else None
    for i,row in enumerate(pending):
        t=time.perf_counter();x=automatic_inputs(row,arm);pre=time.perf_counter()-t
        t=time.perf_counter();pred,scores=predict(x);recognition=time.perf_counter()-t
        check_scores(pred,scores)
        record={'identity':identity,'slot':row['slot'],'case_id':row['case_id'],'puzzle_id':row['puzzle_id'],
                'condition':row['condition'],'labels':row['labels'],'predictions':pred,'scores':scores,
                'automatic_file_sha256':row['automatic_file_sha256'],
                'transformed_crop_sha256':row['transformed_sha256'][arm],
                'manual_prediction_sha256':row['manual'][arm]['sha256'],
                'input_preprocessing_seconds':pre,'recognition_seconds':recognition,
                'geometry_source':'saved automatic Stage 6.1 crops; no detector execution'}
        record['payload_sha256']=io.payload_hash(record);io.atomic(folder/(row['slot']+'.json'),record)
        print(f'svm-{arm}: new {i+1}/{len(pending)}; total {len(rows)-len(pending)+i+1}/{len(rows)}',flush=True)
    results=[verify_record(io.read(folder/(r['slot']+'.json')),identity,r,arm) for r in rows]
    old=[manual_record(r['manual'][arm],r['labels']) for r in rows]
    y=np.array([r['labels'] for r in results]);p=np.array([r['predictions'] for r in results]);q=np.array([r['predictions'] for r in old])
    changed=[];by_photo=[]
    for j,row in enumerate(rows):
        for k in np.flatnonzero(p[j]!=q[j]):
            changed.append({'slot':row['slot'],'puzzle_id':row['puzzle_id'],'row':int(k//9+1),'column':int(k%9+1),
                            'true':int(y[j,k]),'manual':int(q[j,k]),'automatic':int(p[j,k])})
        by_photo.append({'slot':row['slot'],'puzzle_id':row['puzzle_id'],'condition':row['condition'],
                         'automatic':io.metric(y[j],p[j]),'manual':io.metric(y[j],q[j]),
                         'corrected_cells':int(((p[j]==y[j])&(q[j]!=y[j])).sum()),
                         'new_errors':int(((p[j]!=y[j])&(q[j]==y[j])).sum())})
    pinned_json(folder/'changed-cells.json',changed)
    groups={}
    for field in ('puzzle_id','condition'):
        for value in sorted({r[field] for r in rows}):
            indices=[i for i,r in enumerate(rows) if r[field]==value]
            groups[field+'/'+value]={'automatic':io.metric(y[indices],p[indices]),
                                     'manual':io.metric(y[indices],q[indices])}
    pinned_json(folder/'completion.json',{'status':'COMPLETE','identity':identity,'photos':len(rows),'predictions':int(y.size),
       'automatic_metrics':io.metric(y,p),'manual_metrics_reused':io.metric(y,q),'per_photo':by_photo,
       'grouped_metrics':groups,
       'case_hashes':{r['slot']:digest(folder/(r['slot']+'.json')) for r in rows},
       'changed_cells_sha256':digest(folder/'changed-cells.json'),'new_model_inference_scope':'automatic geometry only'})
    print('COMPLETE stage6-2 svm',arm,len(rows),flush=True)


def run(arm):
    import psutil
    from threadpoolctl import threadpool_limits
    OUT.mkdir(parents=True,exist_ok=True);process=psutil.Process();cpu=process.cpu_times()
    start=time.perf_counter();stop=threading.Event();samples=[]
    def sample():
        while not stop.is_set():samples.append(process.memory_info().rss);stop.wait(.1)
    worker=threading.Thread(target=sample,daemon=True);worker.start();status='FAILED';error=None
    try:
        plan,checksum=verify_plan();preflight=time.perf_counter()-start
        with threadpool_limits(limits=2):execute_arm(plan,checksum,arm)
        status='COMPLETE'
    except BaseException as exc:error=type(exc).__name__+': '+str(exc);raise
    finally:
        stop.set();worker.join();after=process.cpu_times()
        io.atomic(OUT/f'resources-{arm}-{time.time_ns()}.json',{'status':status,'error':error,'arm':arm,
                  'wall_seconds':time.perf_counter()-start,'preflight_seconds':locals().get('preflight'),
                  'cpu_seconds':after.user+after.system-cpu.user-cpu.system,
                  'sampled_peak_process_rss_bytes':max(samples,default=process.memory_info().rss),
                  'sampling_seconds':.1,'scope':'whole invocation after imports; current process only'})


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('prepare');p=sub.add_parser('run');p.add_argument('--arm',choices=['A','B'],required=True)
    p.add_argument('--authorized-local-run',action='store_true');args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:
        if not args.authorized_local_run:parser.error('explicit owner local execution flag required')
        run(args.arm)


if __name__=='__main__':main()
