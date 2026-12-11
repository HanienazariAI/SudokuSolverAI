"""Isolated B/C diagnostic evaluation; A is immutable saved evidence, never rerun."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import threading
import time

import numpy as np

from src import stage5d_evaluation as baseline
from src.diagnostic_preprocessing import CONFIG, describe, transform

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/stage5d-preprocessing-v1'
MODELS = ('svm', 'cnn001', 'cnn002')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def sources():
    return {rel:digest(ROOT/rel) for rel in ('src/preprocessing_experiment.py',
            'src/diagnostic_preprocessing.py','src/stage5d_evaluation.py',
            'src/recognition_crops.py','src/benchmark_recognition.py','src/geometry.py')}


def baseline_records(model, rows):
    folder = baseline.OUT/model
    complete = baseline.read(folder/'completion.json')
    if complete['status'] != 'COMPLETE' or set(complete['case_hashes']) != {r['case_id'] for r in rows}:
        raise ValueError('incomplete baseline A')
    baseline.check(ROOT/'artifacts/stage5c'/baseline.MODELS[model][0],baseline.MODELS[model][1])
    records = {}
    for r in rows:
        path = folder/(r['case_id']+'.json');baseline.check(path,complete['case_hashes'][r['case_id']])
        record = baseline.read(path);checksum = record.pop('payload_sha256')
        if baseline.payload_hash(record) != checksum or record['annotation_sha256'] != r['annotation_sha256']:
            raise ValueError('baseline record mismatch')
        records[r['case_id']] = record
    return complete,records


def verify_inputs(rows):
    """Hash immutable source files even for resumed cases whose predictions are skipped."""
    checked=set()
    for row in rows:
        if row['domain']=='real':
            continue  # inventory() already verified every frozen real original/crop.
        annotation=baseline.read(Path(row['annotation_absolute']))
        pairs=[]
        if 'crops_path' in row:
            pairs.append((baseline.DATA/row['crops_path'],row['crops_sha256']))
            for prefix in ('source_image','source_annotation'):
                pairs.append((baseline.DATA/annotation[prefix+'_path'],annotation[prefix+'_sha256']))
        else:
            pairs.append((baseline.DATA/row['image_path'],row['image_sha256']))
        for path,checksum in pairs:
            if str(path) not in checked:
                if digest(path)!=checksum:raise ValueError('input bytes changed: '+str(path))
                checked.add(str(path))


def pinned_json(path, value):
    if path.exists():
        if baseline.read(path) != value:
            raise ValueError('existing immutable plan/identity differs: '+str(path))
    else:
        baseline.atomic(path,value)


def prepare():
    rows = baseline.inventory();verify_inputs(rows);pins={}
    for model in MODELS:
        baseline_records(model, rows)
        pins[model] = digest(baseline.OUT/model/'completion.json')
    plan={'schema_version':1,'config':CONFIG,'cases':[r['case_id'] for r in rows],
          'baseline_completions':pins,'source_hashes':sources(),'dataset_pins':baseline.PINS,
          'model_pins':json.loads(json.dumps(baseline.MODELS)),
          'models':list(MODELS),'arms_to_run':['B','C'],'A':'reuse saved predictions only',
          'threads':2,'training':False,'test_access':False}
    OUT.mkdir(parents=True,exist_ok=True);pinned_json(OUT/'plan.json',plan)
    # Six frozen boards, extraction and transforms ONLY; no predictor/model loaded.
    cases=[next(r for r in rows if r['family']==family) for family in
           ('clean','shadow','board-corner','crop-translation','contrast','real-photo')]
    timings=[]
    for r in cases:
        t=time.perf_counter();x,_=baseline.load_case(r);extract=time.perf_counter()-t
        for arm in ('B','C'):
            t=time.perf_counter();z=transform(x,arm);elapsed=time.perf_counter()-t
            timings.append({'case_id':r['case_id'],'arm':arm,'extract_seconds':extract,
                            'transform_seconds':elapsed,'shape':list(z.shape)})
    baseline.atomic(OUT/'preparation.json',{'status':'READY_NO_NEW_INFERENCE','plan_sha256':digest(OUT/'plan.json'),
                     'cases':702,'new_evaluations':4212,'benchmark':timings})
    print(json.dumps(baseline.read(OUT/'preparation.json'),indent=2))


def verify_saved(record, identity, row, original):
    checksum=record.get('payload_sha256');body={k:v for k,v in record.items() if k!='payload_sha256'}
    if baseline.payload_hash(body)!=checksum or body['identity']!=identity:
        raise ValueError('corrupt or incompatible resumed record')
    if (body['case_id']!=row['case_id'] or body['annotation_sha256']!=row['annotation_sha256']
        or body['labels']!=original['labels'] or len(body['predictions'])!=81):
        raise ValueError('resumed case/source mismatch')
    return body


def run(model, arm):
    import psutil
    from threadpoolctl import threadpool_limits
    if model not in MODELS or arm not in ('B','C'):
        raise ValueError('only the three fixed models and NEW arms B/C may execute; never rerun A')
    run_started=time.perf_counter();process=psutil.Process();cpu0=process.cpu_times()
    plan=baseline.read(OUT/'plan.json');prep=baseline.read(OUT/'preparation.json')
    if digest(OUT/'plan.json')!=prep['plan_sha256'] or sources()!=plan['source_hashes']:
        raise ValueError('prepared source/plan changed')
    if digest(baseline.OUT/model/'completion.json')!=plan['baseline_completions'][model]:
        raise ValueError('baseline changed')
    rows=baseline.inventory();verify_inputs(rows);_,originals=baseline_records(model,rows)
    if [r['case_id'] for r in rows]!=plan['cases']:
        raise ValueError('case membership changed')
    versions={n:importlib.metadata.version(n) for n in ('numpy','pillow','torch','scikit-learn','scikit-image','opencv-python-headless')}
    identity={'plan_sha256':prep['plan_sha256'],'model':model,'arm':arm,'versions':versions,'threads':2}
    folder=OUT/f'{model}-{arm}';folder.mkdir(exist_ok=True);pinned_json(folder/'identity.json',identity)
    expected={r['case_id'] for r in rows}
    extra={p.stem for p in folder.glob('*.json') if len(p.stem)==64}-expected
    if extra:
        raise ValueError('unexpected saved cases')
    pending=[]
    for row in rows:
        path=folder/(row['case_id']+'.json')
        if path.exists():
            verify_saved(baseline.read(path),identity,row,originals[row['case_id']])
        else:
            pending.append(row)
    start=time.perf_counter();stop=threading.Event();samples=[];completed_new=0
    def sample():
        while not stop.is_set():
            samples.append(process.memory_info().rss);stop.wait(.1)
    worker=threading.Thread(target=sample,daemon=True);worker.start();error=None;status='FAILED'
    try:
        with threadpool_limits(limits=2):
            predict=baseline.make_predictor(model) if pending else None
            for index,row in enumerate(pending):
                t=time.perf_counter();x,y=baseline.load_case(row);extraction=time.perf_counter()-t
                if y.tolist()!=originals[row['case_id']]['labels']:
                    raise ValueError('source labels changed')
                t=time.perf_counter();z=transform(x,arm);preprocessing=time.perf_counter()-t
                t=time.perf_counter();prediction,scores=predict(z);recognition=time.perf_counter()-t
                r={'identity':identity,'case_id':row['case_id'],'annotation_sha256':row['annotation_sha256'],
                   'metadata':originals[row['case_id']]['metadata'],'labels':y.tolist(),
                   'predictions':prediction,'scores':scores,'parameters':row['parameters'],
                   'source_crop_sha256':hashlib.sha256(x.tobytes()).hexdigest(),
                   'transformed_crop_sha256':hashlib.sha256(z.tobytes()).hexdigest(),
                   'extraction_seconds':extraction,'preprocessing_seconds':preprocessing,
                   'recognition_seconds':recognition,'baseline_A_file_sha256':
                       digest(baseline.OUT/model/(row['case_id']+'.json'))}
                r['payload_sha256']=baseline.payload_hash(r);baseline.atomic(folder/(row['case_id']+'.json'),r)
                completed_new+=1
                if (index+1)%12==0 or index+1==len(pending):
                    print(f'{model}-{arm}: new {index+1}/{len(pending)}; total {len(rows)-len(pending)+index+1}/702',flush=True)
        records=[verify_saved(baseline.read(folder/(r['case_id']+'.json')),identity,r,originals[r['case_id']]) for r in rows]
        metrics={}
        for domain in ('synthetic','real'):
            group=[r for r in records if r['metadata']['domain']==domain]
            metrics[domain]=baseline.metric([r['labels'] for r in group],[r['predictions'] for r in group])
        baseline.atomic(folder/'completion.json',{'status':'COMPLETE','identity':identity,'cases':len(rows),
                        'predictions':81*len(rows),'metrics':metrics,
                        'case_hashes':{r['case_id']:digest(folder/(r['case_id']+'.json')) for r in rows}})
        status='COMPLETE';print('COMPLETE',model,arm,len(rows),flush=True)
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc);raise
    finally:
        stop.set();worker.join();cpu1=process.cpu_times()
        baseline.atomic(folder/f'resources-session-{time.time_ns()}.json',
                        {'status':status,'error':error,'wall_seconds':time.perf_counter()-run_started,
                         'preflight_seconds':start-run_started,
                         'cpu_seconds':cpu1.user+cpu1.system-cpu0.user-cpu0.system,
                         'sampled_peak_process_rss_bytes':max(samples,default=process.memory_info().rss),
                         'sampling_seconds':.1,'rss_sampling_scope':'after immutable preflight; current process',
                         'scheduled_new_cases_this_invocation':len(pending),'completed_new_cases_this_invocation':completed_new})


def train_statistics():
    """72 existing Train puzzles, proportional clue strata within 24/font; no inference."""
    import csv
    folder=ROOT/'artifacts/stage5c'
    boards=baseline.read(folder/'train-boards.json')
    if any(r['split']!='train' for r in boards):
        raise ValueError('Train-only statistics')
    for suffix in ('x','y'):
        marker=baseline.read(folder/'cache-train.json')
        if digest(folder/f'train-{suffix}.npy')!=marker['hashes'][f'train-{suffix}.npy']:
            raise ValueError('Train cache corruption')
    with (ROOT/'metadata/manifests/stage5c-comparison-puzzles.csv').open(encoding='utf-8-sig',newline='') as stream:
        clue={r['puzzle_id']:int(r['clue_count']) for r in csv.DictReader(stream) if r['split']=='train'}
    selected=[];counts={}
    for font in sorted({r['font_id'] for r in boards}):
        ids=sorted({r['puzzle_id'] for r in boards if r['font_id']==font});groups={k:[p for p in ids if clue[p]==k] for k in sorted({clue[p] for p in ids})}
        quota={k:24*len(v)//len(ids) for k,v in groups.items()}
        for k in sorted(groups,key=lambda k:(-(24*len(groups[k])%len(ids)),k))[:24-sum(quota.values())]:quota[k]+=1
        for k,values in groups.items():
            ranked=sorted(values,key=lambda p:(hashlib.sha256(('train-description-v1|'+p).encode()).hexdigest(),p))
            selected.extend(ranked[:quota[k]])
        counts[font]={str(k):quota[k] for k in groups}
    indexes=[i for i,r in enumerate(boards) if r['puzzle_id'] in selected]
    if len(selected)!=72 or len(set(selected))!=72 or len(indexes)!=432:
        raise ValueError('descriptive selection cardinality')
    x=np.load(folder/'train-x.npy',mmap_mode='r')[indexes].reshape(-1,42,42)
    y=np.load(folder/'train-y.npy',mmap_mode='r')[indexes].reshape(-1)
    result={'scope':'descriptive Train sample, not full Train population or generalization test',
            'puzzles':72,'boards':432,'crops':len(x),'font_clue_quotas':counts,'selected_puzzle_ids':sorted(selected),
            'blank':describe(x[y==0]),'digit':describe(x[y>0])}
    OUT.mkdir(parents=True,exist_ok=True);baseline.atomic(OUT/'train-description.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='selected_puzzle_ids'},indent=2))


def summarize():
    """Saved-output-only paired analysis. No predictor loading or threshold fitting."""
    rows=baseline.inventory();plan=baseline.read(OUT/'plan.json');prep=baseline.read(OUT/'preparation.json')
    if digest(OUT/'plan.json')!=prep['plan_sha256']:raise ValueError('plan hash mismatch')
    reports={}
    for model in MODELS:
        if digest(baseline.OUT/model/'completion.json')!=plan['baseline_completions'][model]:
            raise ValueError('baseline A changed')
        _,originals=baseline_records(model,rows)
        for arm in ('B','C'):
            folder=OUT/f'{model}-{arm}';complete=baseline.read(folder/'completion.json')
            if complete['status']!='COMPLETE' or set(complete['case_hashes'])!=set(originals):
                raise ValueError('incomplete new arm')
            records=[]
            for row in rows:
                path=folder/(row['case_id']+'.json');baseline.check(path,complete['case_hashes'][row['case_id']])
                records.append(verify_saved(baseline.read(path),complete['identity'],row,originals[row['case_id']]))
            groups={}
            for domain in ('synthetic','real'):
                group=[r for r in records if r['metadata']['domain']==domain]
                for field in (None,'font_id','family','severity','condition_id','puzzle_id'):
                    values=[None] if field is None else sorted({r['metadata'][field] for r in group})
                    for value in values:
                        subset=[r for r in group if field is None or r['metadata'][field]==value]
                        key=domain+('/all' if field is None else '/'+field+'/'+value)
                        y=np.array([r['labels'] for r in subset]);pred=np.array([r['predictions'] for r in subset])
                        old=np.array([originals[r['case_id']]['predictions'] for r in subset])
                        metrics=baseline.metric(y,pred);metrics['baseline_A']=baseline.metric(y,old)
                        a=(y==old).all(1);b=(y==pred).all(1)
                        metrics.update(newly_exact_boards=int((b&~a).sum()),regressed_boards=int((a&~b).sum()))
                        metrics['puzzle_clusters']=len({r['metadata']['puzzle_id'] for r in subset})
                        metrics['preprocessing_median_p95_ms']=(np.quantile([r['preprocessing_seconds'] for r in subset],[.5,.95])*1000).tolist()
                        metrics['combined_median_p95_ms']=(np.quantile([r['extraction_seconds']+r['preprocessing_seconds']+r['recognition_seconds'] for r in subset],[.5,.95])*1000).tolist()
                        if field is None:
                            ids=sorted({r['metadata']['puzzle_id'] for r in subset});delta=b.astype(int)-a.astype(int)
                            sums=np.array([sum(delta[i] for i,r in enumerate(subset) if r['metadata']['puzzle_id']==pid) for pid in ids])
                            counts=np.array([sum(r['metadata']['puzzle_id']==pid for r in subset) for pid in ids])
                            rng=np.random.Generator(np.random.PCG64(20261125));draw=rng.integers(0,len(ids),(2000,len(ids)))
                            boot=sums[draw].sum(1)/counts[draw].sum(1)
                            metrics['new_minus_A_board_95_cluster_percentile']=np.quantile(boot,[.025,.975]).tolist()
                        groups[key]=metrics
            reports[f'{model}-{arm}']=groups
    baseline.atomic(OUT/'comparison.json',{'scope':'development only; no final generalization claim',
                    'paired_cluster_bootstrap':{'replicates':2000,'seed':20261125},'groups':reports})
    print('COMPLETE preprocessing comparison; six new arms, original A reused')


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('prepare');sub.add_parser('train-statistics');sub.add_parser('summarize')
    job=sub.add_parser('run');job.add_argument('--model',choices=MODELS,required=True)
    job.add_argument('--arm',choices=('B','C'),required=True);job.add_argument('--authorized-local-run',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='train-statistics':train_statistics()
    elif args.action=='summarize':summarize()
    elif not args.authorized_local_run:parser.error('owner local execution flag required')
    else:run(args.model,args.arm)


if __name__=='__main__':main()
