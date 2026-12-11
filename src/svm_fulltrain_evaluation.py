"""Owner-local paired all-Train/256-model evaluation; no training or Test route."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import threading
import time

import numpy as np
import psutil
from src import svm_fulltrain as full
from src import svm_memory_benchmark as safety
from src import stage5d_evaluation as io
from src import preprocessing_experiment as prep
from src import stage6_2_ocr as grid
from src.diagnostic_preprocessing import CONFIG,transform

ROOT=full.ROOT
OUT=ROOT/'artifacts/svm-fulltrain-evaluation-v1'
VERSION='fulltrain-vs256-paired-AB-v1'
COHORTS={'validation':1200,'synthetic-development':684,'real-reference':18,'real-automatic':18}
SOURCES=('src/svm_fulltrain_evaluation.py','src/stage5d_evaluation.py','src/stage6_2_ocr.py',
 'src/preprocessing_experiment.py','src/diagnostic_preprocessing.py','src/recognition_crops.py',
 'src/benchmark_recognition.py','src/geometry.py','src/svm_fulltrain.py','src/svm_memory_benchmark.py')
TIME_LIMIT=1800


def byte_hash(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def saved_payload(path,checksum=None):
    if checksum is not None and safety.digest(path)!=checksum:raise ValueError('saved file hash changed')
    record=safety.read(path);body={k:v for k,v in record.items() if k!='payload_sha256'}
    if io.payload_hash(body)!=record.get('payload_sha256'):raise ValueError('saved payload changed')
    grid.check_scores(record['predictions'],record['scores'])
    return record


def ref_info(folder,key,completion):
    path=folder/(key+'.json');h=completion['case_hashes'][key];saved_payload(path,h)
    return {'path':str(path.relative_to(ROOT)),'sha256':h}


def prepare():
    """Metadata, hashes and saved predictions only; never load/call a predictor."""
    plan=full.verify_plan();trained=safety.read(full.OUT/'fit-complete.json')
    if trained['status']!='TRAINING_COMPLETE_NOT_SELECTED' or not trained['converged']:raise ValueError('training review required')
    model=full.OUT/'model/svm-C1.0-fulltrain.joblib'
    if safety.digest(model)!=trained['model_sha256']:raise ValueError('new model changed')
    paths=[model,full.OUT/'fit-complete.json',full.OUT/'plan.json',full.OUT/'csr-complete.json']
    baseline=full.BASE
    for stem in ('x','y'):
        path=baseline/f'validation-{stem}.npy'
        if safety.digest(path)!=safety.read(baseline/'cache-validation.json')['hashes'][path.name]:raise ValueError('validation cache')
        paths.append(path)
    if safety.digest(baseline/'validation-hog.npy')!=safety.read(baseline/'hog-validation.json')['sha256']:
        raise ValueError('validation HOG')
    for name in ('validation-hog.npy','validation-boards.json','cache-validation.json','hog-validation.json',
                 'svm-C1.0.joblib','svm-C1.0.json','svm-C1.0.predictions.npy'):
        paths.append(baseline/name)
    if safety.digest(baseline/'svm-C1.0.joblib')!=io.MODELS['svm'][1]:raise ValueError('old model changed')
    old=np.load(baseline/'svm-C1.0.predictions.npy',mmap_mode='r').reshape(-1)
    if byte_hash(old)!=safety.read(baseline/'svm-C1.0.json')['prediction_sha256']:raise ValueError('old Validation A payload')
    vx=np.load(baseline/'validation-x.npy',mmap_mode='r');vy=np.load(baseline/'validation-y.npy',mmap_mode='r')
    vh=np.load(baseline/'validation-hog.npy',mmap_mode='r')
    boards=safety.read(baseline/'validation-boards.json')
    if vx.shape!=(1200,81,42,42) or vx.dtype!=np.uint8 or vy.shape!=(1200,81) or old.shape!=(97200,) or vh.shape!=(97200,900):
        raise ValueError('Validation shape')
    source={r['puzzle_id']:r for r in full.crops.read_csv(ROOT/'metadata/manifests/sudoku-2000-selection.csv') if r['split']=='validation'}
    with (full.crops.DATASET/'dataset-manifest.jsonl').open() as stream:
        expected=sorted((r for r in map(json.loads,stream) if r['split']=='validation'),key=lambda r:(r['puzzle_id'],full.crops.VARIANTS.index(r['variant_id'])))
    if boards!=expected or len(source)!=200:raise ValueError('Validation board provenance/order')
    rows=[]
    for i,r in enumerate(boards):
        labels=list(map(int,source[r['puzzle_id']]['puzzle']))
        if not np.array_equal(vy[i],labels):raise ValueError('Validation labels')
        rows.append({'cohort':'validation','case_id':r['puzzle_id']+'__'+r['variant_id'],
          'puzzle_id':r['puzzle_id'],'labels':labels,'metadata':{'font_id':r['font_id'],'family':r['variant_id'],
          'severity':'recorded-frozen-parameters','condition':r['variant_id'],'parameters':r['selected_parameters']},
          'source':{'kind':'validation-cache','board_index':i},'old':{'A':{'kind':'validation-A-array','board_index':i},'B':None}})
    inventory=io.inventory();prep.verify_inputs(inventory)
    folders={'A':io.OUT/'svm','B':prep.OUT/'svm-B'}
    completions={arm:safety.read(folder/'completion.json') for arm,folder in folders.items()}
    for arm,folder in folders.items():
        if completions[arm]['status']!='COMPLETE' or set(completions[arm]['case_hashes'])!={r['case_id'] for r in inventory}:
            raise ValueError('incomplete development baseline')
        paths.append(folder/'completion.json')
    for r in inventory:
        a=io.read(Path(r['annotation_absolute']));labels=list(map(int,a['puzzle_transcribed'] if r['domain']=='real' else a['puzzle']))
        refs={arm:ref_info(folder,r['case_id'],completions[arm]) for arm,folder in folders.items()}
        for arm,info in refs.items():
            previous=saved_payload(ROOT/info['path'],info['sha256'])
            if previous['labels']!=labels or previous['annotation_sha256']!=r['annotation_sha256']:
                raise ValueError('development reference labels/source')
            if previous['identity']['model']!='svm':raise ValueError('development baseline model')
            if arm=='B' and previous['identity']['arm']!='B':raise ValueError('baseline arm')
        rows.append({'cohort':'real-reference' if r['domain']=='real' else 'synthetic-development',
          'case_id':r['case_id'],'puzzle_id':r['puzzle_id'],'labels':labels,'metadata':{
          'font_id':r['font_id'],'family':r['family'],'severity':r['severity'],
          'condition':r.get('slot',r['condition_id']),'parameters':r['parameters']},'source':{'kind':'development','row':r},'old':refs})
    gp,_=grid.verify_plan()
    real_fonts={r['puzzle_id']:r['font_id'] for r in inventory if r['domain']=='real'}
    for path in (grid.OUT/'plan.json',grid.OUT/'preparation.json'):paths.append(path)
    target_failures={}
    auto_complete={arm:safety.read(grid.OUT/f'svm-{arm}/completion.json') for arm in ('A','B')}
    for arm in ('A','B'):
        paths.append(grid.OUT/f'svm-{arm}/completion.json');target_failures[arm]=[]
    for r in gp['rows']:
        refs={arm:ref_info(grid.OUT/f'svm-{arm}',r['slot'],auto_complete[arm]) for arm in ('A','B')}
        for arm,info in refs.items():
            previous=saved_payload(ROOT/info['path'],info['sha256'])
            if previous['labels']!=r['labels'] or previous['automatic_file_sha256']!=r['automatic_file_sha256'] or previous['identity']['arm']!=arm:
                raise ValueError('automatic baseline source/labels')
            if previous['identity']['model_sha256']!=io.MODELS['svm'][1]:raise ValueError('automatic baseline model')
            if previous['predictions']!=r['labels']:target_failures[arm].append(r['slot'])
        rows.append({'cohort':'real-automatic','case_id':r['slot'],'puzzle_id':r['puzzle_id'],
          'labels':r['labels'],'metadata':{'font_id':real_fonts[r['puzzle_id']],'family':'automatic-extraction',
          'severity':r['condition'],'condition':r['slot'],'parameters':{'detector_version':gp['version']}},
          'source':{'kind':'automatic','row':r},'old':refs})
    if Counter(r['cohort'] for r in rows)!=COHORTS or len({(r['cohort'],r['case_id']) for r in rows})!=1920:
        raise ValueError('evaluation cohort completeness/duplicates')
    paths.extend((io.FREEZE,io.DATA/'dataset-manifest.jsonl',io.PANEL,prep.OUT/'plan.json'))
    OUT.mkdir(parents=True,exist_ok=True)
    safety.pin(OUT/'cases.json',rows)
    identity={'version':VERSION,'case_file_sha256':safety.digest(OUT/'cases.json'),'new_model_sha256':trained['model_sha256'],
      'old_model_sha256':io.MODELS['svm'][1],'model_path':str(model.relative_to(ROOT)),
      'input_pins':{str(p.relative_to(ROOT)):safety.digest(p) for p in paths},
      'source_pins':{p:safety.digest(ROOT/p) for p in SOURCES},
      'versions':{p:importlib.metadata.version(p) for p in ('numpy','scipy','scikit-learn','scikit-image','Pillow','opencv-python-headless','joblib','psutil')},
      'preprocessing':CONFIG,'arms':['A','B'],'threads':2,'cohorts':COHORTS,'new_cases_per_arm':1920,
      'first_validation_B_baseline_cases':1200,'baseline_B_requires_explicit_flag':True,
      'bootstrap':{'replicates':2000,'validation_seed':20261124,'development_seed':20261125,'percentiles':[2.5,97.5]},
      'target_automatic_failures':target_failures,'timeout_seconds':TIME_LIMIT,'training':False,'test_access':False}
    safety.pin(OUT/'plan.json',identity)
    safety.pin(OUT/'preparation.json',{'status':'PREPARED_NO_INFERENCE','plan_sha256':safety.digest(OUT/'plan.json'),
      'cases_per_arm':1920,'new_predictions_per_arm':155520,'first_Validation_B_baseline_predictions':97200})
    print('PREPARED fulltrain evaluation A/B 1920 each; no inference. Validation-B old reference requires explicit first-run approval.')


def verify_plan():
    plan=safety.read(OUT/'plan.json')
    if (safety.digest(OUT/'plan.json')!=safety.read(OUT/'preparation.json')['plan_sha256'] or
        plan['version']!=VERSION or plan['preprocessing']!=CONFIG or plan['cohorts']!=COHORTS):raise ValueError('evaluation plan changed')
    for p,h in {**plan['source_pins'],**plan['input_pins']}.items():
        if safety.digest(ROOT/p)!=h:raise ValueError('input/source changed: '+p)
    for package,v in plan['versions'].items():
        if importlib.metadata.version(package)!=v:raise ValueError('version changed')
    if safety.digest(OUT/'cases.json')!=plan['case_file_sha256']:raise ValueError('cases changed')
    rows=safety.read(OUT/'cases.json')
    io.verify_freeze();prep.verify_inputs([r['source']['row'] for r in rows if r['source']['kind']=='development'])
    for r in rows:
        if r['source']['kind']=='development':
            source=r['source']['row']
            if safety.digest(Path(source['annotation_absolute']))!=source['annotation_sha256']:raise ValueError('annotation changed')
        if r['source']['kind']=='automatic':
            source=r['source']['row']
            if safety.digest(ROOT/source['automatic_path'])!=source['automatic_file_sha256']:raise ValueError('automatic crops changed')
        for info in r['old'].values():
            if info and 'path' in info:
                old=saved_payload(ROOT/info['path'],info['sha256'])
                if old['labels']!=r['labels']:raise ValueError('reference labels changed')
    return plan,rows


def load_pixels(row):
    source=row['source']
    if source['kind']=='validation-cache':
        x=np.load(full.BASE/'validation-x.npy',mmap_mode='r')[source['board_index']]
        return np.array(x,copy=True)
    if source['kind']=='automatic':
        path=ROOT/source['row']['automatic_path']
        if safety.digest(path)!=source['row']['automatic_file_sha256']:raise ValueError('automatic source changed')
        return np.load(path,allow_pickle=False)
    x,y=io.load_case(source['row'])
    if y.tolist()!=row['labels']:raise ValueError('development labels changed')
    return x


def old_record(row,arm,identity):
    ref=row['old'][arm]
    if ref is None:
        path=OUT/'baseline-validation-B'/(row['case_id']+'.json')
        if not path.exists():return None,None
        record=saved_payload(path)
        check_record(record,baseline_identity(identity),row)
        return record,safety.digest(path)
    if ref.get('kind')=='validation-A-array':
        p=np.load(full.BASE/'svm-C1.0.predictions.npy',mmap_mode='r').reshape(-1,81)[ref['board_index']]
        record={'labels':row['labels'],'predictions':p.tolist(),'scores':None}
        return record,io.payload_hash({'reference':'original Validation-A array','index':ref['board_index'],'predictions':record['predictions']})
    record=saved_payload(ROOT/ref['path'],ref['sha256'])
    return record,ref['sha256']


def baseline_identity(identity):
    return {**identity,'role':'first-validation-B-old-model','model_sha256':identity['old_model_sha256'],
      'model_path':str((full.BASE/'svm-C1.0.joblib').relative_to(ROOT))}


def check_record(record,identity,row,old_hash=None):
    body={k:v for k,v in record.items() if k!='payload_sha256'}
    if io.payload_hash(body)!=record.get('payload_sha256') or record['identity']!=identity:raise ValueError('resumed payload/identity')
    if (record['cohort'],record['case_id'],record['puzzle_id'],record['labels'])!=(row['cohort'],row['case_id'],row['puzzle_id'],row['labels']):
        raise ValueError('resumed membership/labels')
    if old_hash is not None and record['old_reference_sha256']!=old_hash:raise ValueError('reference changed')
    grid.check_scores(record['predictions'],record['scores'])
    for value in record['timing'].values():
        if not np.isfinite(value) or value<0:raise ValueError('invalid timing')
    return record


def infer(model,features):
    scores=np.asarray(model.decision_function(features))
    if not np.array_equal(model.classes_,np.arange(10)):raise ValueError('SVM class order')
    predictions=model.classes_[scores.argmax(1)].astype(int).tolist()
    output={'kind':'uncalibrated_class_margin','classes':model.classes_.tolist(),'values':scores.tolist()}
    grid.check_scores(predictions,output);return predictions,output


def default_factory(path):
    import joblib
    return joblib.load(path)


def evaluate_rows(rows,identity,allow_first_B=False,factory=default_factory,loader=load_pixels,feature_fn=None,gate=lambda:None):
    """Only new model is normally inferred. Tests inject fake models/features."""
    arm=identity['arm'];folder=OUT/arm;folder.mkdir(parents=True,exist_ok=True)
    missing_new=[];missing_old=[]
    expected={f"{r['cohort']}/{r['case_id']}.json" for r in rows}
    if {str(p.relative_to(folder)).replace('\\','/') for p in folder.rglob('*.json')} - expected - {'completion.json','comparison.json'}:
        raise ValueError('unexpected saved case')
    finished=None
    if (folder/'completion.json').exists():
        finished=safety.read(folder/'completion.json')
        keys={f"{r['cohort']}/{r['case_id']}" for r in rows}
        if (finished['status']!='COMPLETE' or finished['identity']!=identity or finished['cases']!=len(rows) or
            finished['predictions']!=81*len(rows) or set(finished['case_hashes'])!=keys):
            raise ValueError('completed evaluation identity/inventory')
        for key,h in finished['case_hashes'].items():
            path=folder/(key+'.json')
            if not path.exists() or safety.digest(path)!=h:raise ValueError('completed prediction missing/corrupt')
    for row in rows:
        old,oldhash=old_record(row,arm,identity);path=folder/row['cohort']/(row['case_id']+'.json')
        if old is None:
            if not (arm=='B' and row['cohort']=='validation'):raise ValueError('missing approved reference')
            missing_old.append(row)
        if path.exists():
            if old is None:raise ValueError('saved new record lost its reference')
            check_record(safety.read(path),identity,row,oldhash)
        else:missing_new.append(row)
    if missing_old and not allow_first_B:raise ValueError('Validation-B old baseline absent; --allow-first-validation-B requires owner approval')
    if finished is not None:
        if missing_new or missing_old:raise ValueError('completed reference missing')
        return {**finished,'new_cases_this_invocation':0,'old_Validation_B_first_cases_this_invocation':0}
    new_model=factory(ROOT/identity['model_path']) if missing_new else None
    old_model=factory(full.BASE/'svm-C1.0.joblib') if missing_old else None
    if feature_fn is None:
        from src.benchmark_recognition import hog_features
        feature_fn=hog_features
    pending={(r['cohort'],r['case_id']) for r in missing_new+missing_old};processed=0
    for row in rows:
        if (row['cohort'],row['case_id']) not in pending:continue
        gate();t=time.perf_counter();x=loader(row);extract=time.perf_counter()-t
        if x.shape!=(81,42,42) or x.dtype!=np.uint8:raise ValueError('input shape/type')
        t=time.perf_counter();z=transform(x,arm);preprocess=time.perf_counter()-t
        source_hash=byte_hash(x);transformed_hash=byte_hash(z)
        old,oldhash=old_record(row,arm,identity)
        if old is not None:
            for name,expected_hash in (('source_crop_sha256',source_hash),('transformed_crop_sha256',transformed_hash)):
                if name in old and old[name]!=expected_hash:raise ValueError('old/new pixel pipeline differs')
        if row['source']['kind']=='automatic' and transformed_hash!=row['source']['row']['transformed_sha256'][arm]:
            raise ValueError('automatic preprocessing bytes')
        t=time.perf_counter();reused=arm=='A' and row['source']['kind']=='validation-cache'
        if reused:
            i=row['source']['board_index'];h=np.load(full.BASE/'validation-hog.npy',mmap_mode='r')[i*81:(i+1)*81]
        else:h=feature_fn(z)
        hog_seconds=time.perf_counter()-t
        if h.shape!=(81,900) or h.dtype!=np.float32 or not np.isfinite(h).all():raise ValueError('feature shape/type')
        common={'cohort':row['cohort'],'case_id':row['case_id'],'puzzle_id':row['puzzle_id'],
          'metadata':row['metadata'],'labels':row['labels'],'source_crop_sha256':source_hash,
          'transformed_crop_sha256':transformed_hash,'features_sha256':byte_hash(h),
          'feature_cache_reused':reused}
        if old is None:
            t=time.perf_counter();p,score=infer(old_model,h);dt=time.perf_counter()-t
            old={**common,'identity':baseline_identity(identity),'predictions':p,'scores':score,
              'timing':{'extraction':extract,'transform':preprocess,'hog':hog_seconds,'decision':dt}}
            old['payload_sha256']=io.payload_hash(old)
            path=OUT/'baseline-validation-B'/(row['case_id']+'.json');safety.atomic(path,old);oldhash=safety.digest(path)
        path=folder/row['cohort']/(row['case_id']+'.json')
        if not path.exists():
            t=time.perf_counter();p,score=infer(new_model,h);dt=time.perf_counter()-t
            record={**common,'identity':identity,'predictions':p,'scores':score,'old_reference_sha256':oldhash,
              'timing':{'extraction':extract,'transform':preprocess,'hog':hog_seconds,'decision':dt}}
            record['payload_sha256']=io.payload_hash(record);check_record(record,identity,row,oldhash);safety.atomic(path,record)
        processed+=1
        if processed%24==0 or processed==len(pending):print(f'evaluation {arm} {processed}/{len(pending)} pending cases',flush=True)
        gate()
    completion={'status':'COMPLETE','identity':identity,'cases':len(rows),'predictions':len(rows)*81,
      'case_hashes':{f"{r['cohort']}/{r['case_id']}":safety.digest(folder/r['cohort']/(r['case_id']+'.json')) for r in rows},
      'old_Validation_B_first_cases_this_invocation':len(missing_old),'new_cases_this_invocation':len(missing_new)}
    safety.atomic(folder/'completion.json',completion)
    return completion


def metric(y,p):
    result=io.metric(y,p);y=np.asarray(y);p=np.asarray(p)
    result['digit_accuracy']=float((y[y>0]==p[y>0]).mean()) if (y>0).any() else None
    result['blank_accuracy']=float((y[y==0]==p[y==0]).mean()) if (y==0).any() else None
    return result


def paired(rows,new,old,seed):
    puzzles=sorted({r['puzzle_id'] for r in rows});stats=[]
    for pid in puzzles:
        ix=[i for i,r in enumerate(rows) if r['puzzle_id']==pid]
        n=new[ix];o=old[ix];y=np.array([rows[i]['labels'] for i in ix])
        stats.append([int((n==y).all(1).sum()-(o==y).all(1).sum()),len(ix),int((n==y).sum()-(o==y).sum()),y.size])
    values=np.array(stats);rng=np.random.default_rng(seed);draw=rng.integers(0,len(puzzles),(2000,len(puzzles)))
    summed=values[draw].sum(1)
    return {'puzzle_clusters':len(puzzles),'seed':seed,'bootstrap_replicates':2000,
      'board_delta':float(values[:,0].sum()/values[:,1].sum()),'cell_delta':float(values[:,2].sum()/values[:,3].sum()),
      'board_delta_CI95':np.percentile(summed[:,0]/summed[:,1],[2.5,97.5]).tolist(),
      'cell_delta_CI95':np.percentile(summed[:,2]/summed[:,3],[2.5,97.5]).tolist(),
      'note':'Exploratory development cluster bootstrap; six real puzzles give coarse uncertainty; ceiling/floor CIs can degenerate.'}


def summarize(rows,identity):
    folder=OUT/identity['arm'];output={};mistakes=[]
    for cohort in COHORTS:
        group=[r for r in rows if r['cohort']==cohort];new=[];old=[];records=[]
        for row in group:
            ref,h=old_record(row,identity['arm'],identity)
            r=check_record(safety.read(folder/cohort/(row['case_id']+'.json')),identity,row,h)
            new.append(r['predictions']);old.append(ref['predictions']);records.append(r)
        n=np.array(new);o=np.array(old);y=np.array([r['labels'] for r in group])
        report={'new':metric(y,n),'old':metric(y,o),'corrected_cells':int(((n==y)&(o!=y)).sum()),
          'regressed_cells':int(((n!=y)&(o==y)).sum()),'gained_boards':int(((n==y).all(1)&~(o==y).all(1)).sum()),
          'lost_boards':int((~(n==y).all(1)&(o==y).all(1)).sum()),'paired':paired(group,n,o,20261124 if cohort=='validation' else 20261125),
          'per_case':[],'groups':{}}
        for field in ('font_id','family','severity','condition'):
            for value in sorted({str(r['metadata'][field]) for r in group}):
                ix=[i for i,r in enumerate(group) if str(r['metadata'][field])==value]
                report['groups'][field+'/'+value]={'new':metric(y[ix],n[ix]),'old':metric(y[ix],o[ix])}
        for i,row in enumerate(group):
            report['per_case'].append({'case_id':row['case_id'],'puzzle_id':row['puzzle_id'],'old_errors':int((o[i]!=y[i]).sum()),'new_errors':int((n[i]!=y[i]).sum())})
            score=np.asarray(records[i]['scores']['values']);ordered=np.sort(score,axis=1)
            for k in np.flatnonzero((n[i]!=y[i])|(n[i]!=o[i])):
                mistakes.append({'cohort':cohort,'case_id':row['case_id'],'puzzle_id':row['puzzle_id'],
                  'row':int(k//9+1),'column':int(k%9+1),'true':int(y[i,k]),'old':int(o[i,k]),'new':int(n[i,k]),
                  'new_top_margin':float(ordered[k,-1]),'new_top_two_gap':float(ordered[k,-1]-ordered[k,-2]),
                  'score_note':'uncalibrated; not probability or calibrated confidence'})
        report['new_latency_seconds']={}
        for phase in ('extraction','transform','hog','decision'):
            values=[r['timing'][phase] for r in records]
            report['new_latency_seconds'][phase]={'median':float(np.median(values)),'P95':float(np.percentile(values,95)),
              'scope':'per81-cell board, cold/resumed/load effects possible; HOG cache reused for Validation-A'}
        total=[sum(r['timing'].values()) for r in records]
        report['new_latency_seconds']['pipeline']={'median':float(np.median(total)),'P95':float(np.percentile(total,95)),
          'scope':'extraction+transform+HOG+decision; excludes Detector and model load; disk cache affects timing'}
        output[cohort]=report
    safety.atomic(folder/'comparison.json',{'identity':identity,'cohorts':output,'final_model_selected':False,
      'latency_limit':'Historical old timings are not a controlled paired speed benchmark; no old accuracy rerun for timing.'})
    path=folder/'mistakes.jsonl';tmp=path.with_suffix('.partial')
    tmp.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in mistakes));tmp.replace(path)


def run(arm,allow_first_B=False):
    from threadpoolctl import threadpool_limits
    plan,rows=verify_plan();identity={'version':VERSION,'plan_sha256':safety.digest(OUT/'plan.json'),
      'arm':arm,'model_path':plan['model_path'],'model_sha256':plan['new_model_sha256'],
      'old_model_sha256':plan['old_model_sha256'],'threads':2}
    system=safety.system_sample();own=psutil.Process().memory_info()
    safe,cap=full.preflight(int(.75*full.G),system,max(own.rss,getattr(own,'private',own.rss)))
    runs=OUT/'resources'/arm;runs.mkdir(parents=True,exist_ok=True);target=runs/f'{len(list(runs.glob("*.json"))):04d}.json'
    if not safe:
        safety.atomic(target,{'status':'NOT_STARTED_SAFETY_GATE','system':system,'effective_cap_bytes':cap})
        raise RuntimeError('NOT_STARTED_SAFETY_GATE')
    clock=time.perf_counter();cpu=psutil.Process().cpu_times();samples=[];stop=threading.Event();failure=[]
    policy=safety.Safety(cap,2*full.G,TIME_LIMIT)
    def monitor():
        while not stop.is_set():
            elapsed=time.perf_counter()-clock;rss,private,missing=safety.process_sample(__import__('os').getpid());system=safety.system_sample()
            samples.append({'elapsed':elapsed,'rss':rss,'private':private,**system})
            reason='unreadable_memory' if missing else policy.reason(elapsed,rss,private,system)
            if reason:failure.append(reason);return
            stop.wait(.1)
    def gate():
        if failure:raise RuntimeError('Safety stop: '+failure[0])
    worker=threading.Thread(target=monitor,daemon=True);worker.start();status='FAILED';error=None
    try:
        with threadpool_limits(limits=2):evaluate_rows(rows,identity,allow_first_B,gate=gate)
        gate();summarize(rows,identity);status='COMPLETE'
    except BaseException as exc:error=type(exc).__name__+': '+str(exc);raise
    finally:
        stop.set();worker.join();now=psutil.Process().cpu_times()
        safety.atomic(target,{'status':status,'error':error,'identity':identity,'wall_seconds':time.perf_counter()-clock,
          'cpu_seconds':now.user+now.system-cpu.user-cpu.system,'samples':samples,
          'peak_RSS_bytes':max((s['rss'] for s in samples),default=0),'peak_Private_bytes':max((s['private'] for s in samples),default=0),
          'effective_cap_bytes':cap,'safety_reason':failure[0] if failure else None})
    print('COMPLETE fulltrain-evaluation',arm,1920,flush=True)


def latency(factory=default_factory,loader=load_pixels,feature_fn=None):
    """Fixed 18-photo paired timing ONLY, not another accuracy evaluation."""
    from threadpoolctl import threadpool_limits
    plan,rows=verify_plan();group=[r for r in rows if r['cohort']=='real-automatic']
    if len(group)!=18:raise ValueError('fixed timing panel requires18 automatic photos')
    identity={'plan_sha256':safety.digest(OUT/'plan.json'),'cases':[r['case_id'] for r in group],
      'new_model_sha256':plan['new_model_sha256'],'old_model_sha256':plan['old_model_sha256'],
      'threads':2,'warmup_boards_per_model_arm':2,'timed_boards_per_model_arm':18}
    path=OUT/'paired-latency.json'
    if path.exists():
        value=safety.read(path)
        if value['identity']!=identity or io.payload_hash({k:v for k,v in value.items() if k!='payload_sha256'})!=value['payload_sha256']:
            raise ValueError('completed latency changed')
        print('VERIFIED REUSED paired-latency');return value
    system=safety.system_sample();own=psutil.Process().memory_info()
    ok,cap=full.preflight(int(.75*full.G),system,max(own.rss,getattr(own,'private',own.rss)))
    if not ok:raise RuntimeError('NOT_STARTED_SAFETY_GATE')
    policy=safety.Safety(cap,2*full.G,240);clock=time.perf_counter();memory=[]
    def gate():
        rss,private,missing=safety.process_sample(__import__('os').getpid());sample=safety.system_sample()
        memory.append({'rss':rss,'private':private,**sample})
        reason='unreadable_memory' if missing else policy.reason(time.perf_counter()-clock,rss,private,sample)
        if reason:raise RuntimeError('latency safety: '+reason)
    if feature_fn is None:
        from src.benchmark_recognition import hog_features
        feature_fn=hog_features
    models={'old':factory(full.BASE/'svm-C1.0.joblib'),'new':factory(ROOT/plan['model_path'])}
    results={}
    with threadpool_limits(limits=2):
        for arm in ('A','B'):
            for row in group[:2]:
                gate();h=feature_fn(transform(loader(row),arm))
                for model in models.values():infer(model,h)
            common=[];decision={'old':[],'new':[]}
            for i,row in enumerate(group):
                gate();t=time.perf_counter();x=loader(row);extraction=time.perf_counter()-t
                t=time.perf_counter();z=transform(x,arm);preprocess=time.perf_counter()-t
                t=time.perf_counter();h=feature_fn(z);hog=time.perf_counter()-t
                common.append({'case_id':row['case_id'],'extraction':extraction,'transform':preprocess,'hog':hog})
                for name in (('old','new') if i%2==0 else ('new','old')):
                    t=time.perf_counter();infer(models[name],h);decision[name].append(time.perf_counter()-t)
                gate()
            results[arm]={'common_preprocessing':common,'raw_decision_seconds':decision,'models':{}}
            for name in models:
                pipeline=np.array(decision[name])+np.array([r['extraction']+r['transform']+r['hog'] for r in common])
                results[arm]['models'][name]={'decision_median':float(np.median(decision[name])),
                  'decision_P95':float(np.percentile(decision[name],95)),
                  'pipeline_median':float(np.median(pipeline)),'pipeline_P95':float(np.percentile(pipeline,95))}
    value={'identity':identity,'arms':results,'memory_snapshots':memory,'wall_seconds':time.perf_counter()-clock,
      'scope':'same18 auto-development crops; two warmups/model/arm, alternating old/new order, common HOG once; no Detector;80 board forwards total; P95 descriptive, no accuracy/model selection',
      'memory_note':'phase snapshots only; not exhaustive peak; use full-arm resource samples for peak memory'}
    value['payload_sha256']=io.payload_hash(value);safety.atomic(path,value)
    print('COMPLETE fulltrain paired-latency 18',flush=True);return value


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('prepare');r=sub.add_parser('run');r.add_argument('--arm',choices=('A','B'),required=True)
    r.add_argument('--authorized-local-run',action='store_true');r.add_argument('--allow-first-validation-B',action='store_true')
    timed=sub.add_parser('latency');timed.add_argument('--authorized-local-run',action='store_true')
    a=p.parse_args()
    if a.action=='prepare':prepare()
    else:
        if not a.authorized_local_run:p.error('explicit owner-local approval required')
        if a.action=='latency':latency()
        else:
            if a.arm=='A' and a.allow_first_validation_B:p.error('first Validation-B flag applies only to B')
            run(a.arm,a.allow_first_validation_B)


if __name__=='__main__':main()
