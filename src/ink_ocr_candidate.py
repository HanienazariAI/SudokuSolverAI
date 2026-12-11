"""Frozen no-centering ink-ocr candidate; owner-local protection and warm timing.

Preparation reads saved results only. No Test route, training, or detector execution.
"""
from __future__ import annotations
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from src import ocr_improvement_experiments as e

OUT=e.ROOT/'artifacts/ink-ocr-candidate-v1'
VERSION='ink-ocr-no-centering-v1'
CONFIG={'version':VERSION,'candidate_not_final':True,'routing':['blank_with_ink','low_margin_rank','sudoku_conflict'],
        'centering':False,'original_rules':e.CONFIG,'timing':{'warmup_boards':1,'repeats':3,'threads':2},
        'cache_contract':'raw_A_gray42_bytes+old_plan+ocr_model+versions+ocr_config',
        'preserve_all_previously_correct_development_cases':True}

def route(base,features):
    return e.routing(base,{'predictions':base['predictions']},features)

def fuse(base,features,ocr):
    return e.fuse(base,{'predictions':base['predictions']},ocr,features,'ink-ocr')

def saved_blank(row):
    scope='real' if row['cohort']=='real' else 'protected'
    result=e.load_result('blank-audit',scope,row)
    if result['labels']!=row['labels'] or len(result['features'])!=81:raise ValueError('Blank evidence mismatch')
    return result

def prepare():
    old=e.checked_plan('protected'); real=[r for r in old['rows'] if r['cohort']=='real']
    equivalence=[];queries=reviews=errors=exact=0
    for r in real:
        base=e.baseline(r);features=saved_blank(r)['features'];ocr=e.load_result('easyocr-auto','real',r)
        previous=e.load_result('cascade-offline','real',r)['policies']['ink-ocr']
        now=fuse(base,features,ocr);routes=route(base,features)
        if now!=previous or routes!=e.routing(base,e.load_result('center-b','real',r),features):
            raise ValueError('NO_CENTER_EQUIVALENCE_FAIL '+r['key'])
        queries+=sum(bool(x) for x in routes);reviews+=sum(now['abstain'])
        errors+=sum(a!=b for a,b in zip(now['predictions'],r['labels']));exact+=now['predictions']==r['labels']
        equivalence.append({'key':r['key'],'all_predictions_routes_decisions_and_review_equal':True})
    if (queries,reviews,errors,exact)!=(113,25,6,14):raise ValueError('Real screen totals changed')
    rows=[];pins={};counts=Counter();routes_by_group=Counter()
    for r in real:
        for experiment in ('easyocr-auto','center-b','cascade-offline'):
            p=e.job_folder(experiment,'real')/'cases'/(r['key']+'.json')
            pins[str(p.relative_to(e.ROOT))]=e.digest(p)
    for name in ('report.json','completion.json'):
        p=e.job_folder('cascade-offline','real')/name
        pins[str(p.relative_to(e.ROOT))]=e.digest(p)
    for r in old['rows']:
        b=e.baseline(r);blank=saved_blank(r);rr=route(b,blank['features'])
        bp=e.job_folder('blank-audit','real' if r['cohort']=='real' else 'protected')/'cases'/(r['key']+'.json')
        pins[str(bp.relative_to(e.ROOT))]=e.digest(bp)
        rows.append({'key':r['key'],'routes':rr,'blank_path':str(bp.relative_to(e.ROOT)),
                     'raw_sha256':blank['raw_input_sha256'],'B_sha256':blank['B_input_sha256']})
        counts[r['cohort']]+=1;routes_by_group[r['cohort']]+=sum(bool(x) for x in rr)
    # Only the independently audited automatic/raw-A OCR cache has the exact contract.
    cache={}
    for r in real:
        rec=e.load_result('easyocr-auto','real',r)
        for i in range(81):
            p=e.job_folder('easyocr-auto','real')/'cells'/r['key']/('%02d.json'%i)
            cell=e.payload(p)
            if cell['payload_sha256']!=rec['cell_payloads'][i] or not cell['requested']:raise ValueError('OCR cache parent mismatch')
            if cell['identity_hash']!=rec['identity_hash'] or cell['index']!=i:raise ValueError('OCR cache identity')
            cache.setdefault(cell['input_sha256'],{'path':str(p.relative_to(e.ROOT)),'sha256':e.digest(p)})
    if counts!=Counter({'real':18,'validation':1200,'synthetic-development':684}):raise ValueError('Cohorts changed')
    pins['src/ink_ocr_candidate.py']=e.digest(Path(__file__))
    plan={'version':VERSION,'config':CONFIG,'old_plan_sha256':e.digest(e.OUT/'plan.json'),
          'models':old['models'],'versions':old['versions'],'pins':pins,'rows':rows,'cache':cache,
          'equivalence':{'status':'EXACT_EQUIVALENCE_PASS','cells':1458,'exact_boards':exact,'errors':errors,
                         'review_cells':reviews,'queries':queries,'cases':equivalence},
          'case_counts':dict(counts),'queries_by_cohort':dict(routes_by_group),
          'reuse_note':'Query count exact; new recognizer calls at most query count. Exact byte-key reuse determined on loading each source crop.',
          'scope':'candidate for protective evaluation, NOT final architecture'}
    candidate=OUT/'candidate.json';sealed=e.seal(plan)
    if candidate.exists() and e.read(candidate)!=sealed:
        if (OUT/'protected').exists() or (OUT/'timing').exists():raise ValueError('Executed candidate is immutable')
        archive=OUT/'pre-execution-drafts'/(e.digest(candidate)+'.json')
        archive.parent.mkdir(parents=True,exist_ok=True)
        if archive.exists():raise ValueError('Draft already archived')
        candidate.rename(archive)  # preserve draft; never overwrite any executed identity
    e.atomic(candidate,sealed)
    print('FROZEN ink-ocr candidate ONLY',dict(routes_by_group),flush=True)
    return plan

def checked():
    old=e.checked_plan('protected');plan=e.payload(OUT/'candidate.json')
    if plan['config']!=CONFIG or plan['old_plan_sha256']!=e.digest(e.OUT/'plan.json'):raise ValueError('Candidate changed')
    for p,h in plan['pins'].items():
        if e.digest(e.path(p))!=h:raise ValueError('Candidate pin changed: '+p)
    return plan,{r['key']:r for r in old['rows']}

def cached(plan,im):
    ref=plan['cache'].get(e.bhash(im))
    if ref is None:return None
    p=e.path(ref['path'])
    if e.digest(p)!=ref['sha256']:raise ValueError('Cache changed')
    cell=e.payload(p)
    if cell['input_sha256']!=e.bhash(im) or not cell['requested']:raise ValueError('Cache key mismatch')
    return cell

def parse(output):
    label,reason=e.legacy.ocr_decision(output)
    raw=[{'text':str(v[1]),'score':float(v[2])} for v in output]
    if not all(np.isfinite(v['score']) for v in raw):raise ValueError('Nonfinite OCR score')
    return {'prediction':label,'reason':reason,'raw':raw}

def get_cell(im,dest,plan,predict):
    identity={'candidate_sha256':e.digest(OUT/'candidate.json'),'input_sha256':e.bhash(im)}
    if dest.exists():
        cell=e.payload(dest)
        if cell['identity']!=identity:raise ValueError('Cell resume mismatch')
        return cell,predict
    previous=cached(plan,im)
    if previous is not None:
        data={k:previous[k] for k in ('prediction','reason','raw')};source='verified_exact_cache';seconds=0.
    else:
        if predict is None:predict=e.predictor('easyocr-auto')
        t=time.perf_counter();data=parse(predict(im));seconds=time.perf_counter()-t;source='new_selective_inference'
    cell=e.seal(dict(identity=identity,**data,source=source,recognize_seconds=seconds))
    e.atomic(dest,cell);return cell,predict

def comparison(rows,results):
    report=e.summarize_records(rows,[{'labels':row['labels'],'policies':{'ink-ocr':r['policy']}} for row,r in zip(rows,results)],'cascade-offline',old_loader=e.baseline)
    y=np.array([r['labels'] for r in rows]);base=np.array([e.baseline(r)['predictions'] for r in rows])
    p=np.array([r['policy']['predictions'] for r in results]);review=np.array([r['policy']['abstain'] for r in results])
    def metrics(yy,pp):
        if not yy.size:return None
        from sklearn.metrics import f1_score,recall_score
        d=e.legacy.metric(yy,pp);d['macro_f1_fixed_10']=float(f1_score(yy.ravel(),pp.ravel(),labels=list(range(10)),average='macro',zero_division=0))
        supported=sorted(set(yy.ravel().tolist()))
        d['balanced_accuracy_supported']=float(recall_score(yy.ravel(),pp.ravel(),labels=supported,average='macro',zero_division=0))
        digits=yy>0;d['digit_accuracy']=float((pp[digits]==yy[digits]).mean()) if digits.any() else None
        return d
    report.update(baseline_metrics=metrics(y,base),candidate_metrics=metrics(y,p),
       review_error_cells=int(((p!=y)&review).sum()),unflagged_error_cells=int(((p!=y)&~review).sum()),
       extra_correct_cell_warnings=int(((p==y)&review).sum()),review_boards=int(review.any(1).sum()),
       unreviewed_boards=int((~review.any(1)).sum()),
       unreviewed_board_metrics=metrics(y[~review.any(1)],p[~review.any(1)]),
       unreviewed_cell_accuracy=float((p[~review]==y[~review]).mean()) if (~review).any() else None,
       unreviewed_cells=int((~review).sum()),
       new_blank_errors=int(((y==0)&(base==0)&(p!=0)).sum()),
       requested_ocr_cells=sum(r['query_count'] for r in results),
       new_recognizer_calls=sum(r['new_calls'] for r in results),cache_reuses=sum(r['cache_reuses'] for r in results))
    report['protective_pass']=bool(not ((base==y).all(1)&~(p==y).all(1)).any() and
        not ((base==y).all(1)[:,None]&(p!=y)).any() and (p!=y).sum()<=(base!=y).sum() and not report['new_blank_errors'])
    return report

def protect():
    plan,index=checked();folder=OUT/'protected';records=[];rows=[];predict=None
    for n,item in enumerate(plan['rows']):
        row=index[item['key']]
        if row['cohort']=='real':continue
        e.check_source_files(row);base=e.baseline(row);blank=e.payload(e.path(item['blank_path']))
        dest=folder/'cases'/(row['key']+'.json')
        if dest.exists():
            result=e.payload(dest)
            if result['candidate_sha256']!=e.digest(OUT/'candidate.json') or result['baseline_sha256']!=row['baseline']['sha256']:raise ValueError('Resume case changed')
            for rel,h in result['cell_files'].items():
                if e.digest(folder/rel)!=h:raise ValueError('Completed OCR cell changed')
        else:
            raw=e.load_raw(row)
            if e.bhash(raw)!=item['raw_sha256']:raise ValueError('Source bytes differ from blank evidence')
            if route(base,blank['features'])!=item['routes']:raise ValueError('Routing changed')
            predictions=[None]*81;files={};new=reused=0
            for i,rs in enumerate(item['routes']):
                if not rs:continue
                cp=folder/'cells'/row['key']/('%02d.json'%i)
                cell,predict=get_cell(raw[i],cp,plan,predict);predictions[i]=cell['prediction']
                files[str(cp.relative_to(folder))]=e.digest(cp)
                new+=cell['source']=='new_selective_inference';reused+=cell['source']=='verified_exact_cache'
            policy=fuse(base,blank['features'],{'predictions':predictions})
            result=e.seal({'candidate_sha256':e.digest(OUT/'candidate.json'),'key':row['key'],
                'baseline_sha256':row['baseline']['sha256'],'raw_sha256':e.bhash(raw),'policy':policy,
                'query_count':sum(bool(x) for x in item['routes']),'new_calls':new,'cache_reuses':reused,'cell_files':files})
            e.atomic(dest,result)
        records.append(result);rows.append(row)
        if len(rows)%24==0:print('protected',len(rows),'/1884',flush=True)
    if len(rows)!=1884:raise ValueError('Incomplete protection')
    reports={c:comparison([r for r in rows if r['cohort']==c],[z for r,z in zip(rows,records) if r['cohort']==c]) for c in ('validation','synthetic-development')}
    e.atomic(folder/'report.json',reports)
    e.atomic(folder/'completion.json',e.seal({'cases':1884,'cells':152604,'candidate_sha256':e.digest(OUT/'candidate.json'),
               'records':{r['key']:r['payload_sha256'] for r in records},'protective_pass':all(v['protective_pass'] for v in reports.values())}))
    print('COMPLETE ink-ocr protected 1884', 'PASS' if all(v['protective_pass'] for v in reports.values()) else 'REGRESSION_REVIEW_REQUIRED',flush=True)

def timed_board(raw,model,ocr):
    from src.benchmark_recognition import hog_features
    times={};start=time.perf_counter()
    t=time.perf_counter();b=e.transform(raw,'B');times['preprocessing']=time.perf_counter()-t
    t=time.perf_counter();h=hog_features(b);times['hog']=time.perf_counter()-t
    t=time.perf_counter();s=model.decision_function(h);base={'predictions':s.argmax(1).tolist(),'scores':{'values':s.tolist()}};times['svm']=time.perf_counter()-t
    t=time.perf_counter();features=[e.ink(im) for im in b];rr=route(base,features);times['routing_and_pixel']=time.perf_counter()-t
    t=time.perf_counter();cells={i:parse(ocr(raw[i])) for i,rs in enumerate(rr) if rs};times['selective_easyocr']=time.perf_counter()-t
    t=time.perf_counter();p=[cells[i]['prediction'] if i in cells else None for i in range(81)];policy=fuse(base,features,{'predictions':p});times['fusion']=time.perf_counter()-t
    times['total_warm']=time.perf_counter()-start
    return {'times_seconds':times,'policy':policy,'base_predictions':base['predictions'],'svm_scores':s.tolist(),
            'ocr_cells':cells,'routes':rr,'queries':len(cells),'raw_sha256':e.bhash(raw)}

def timing():
    import joblib
    plan,index=checked();folder=OUT/'timing';t=time.perf_counter()
    model=joblib.load(e.ROOT/'artifacts/stage5c/svm-C1.0.joblib');ocr=e.predictor('easyocr-auto')
    if model.classes_.tolist()!=list(range(10)):raise ValueError('Class order')
    cold=time.perf_counter()-t;items=[v for v in plan['rows'] if index[v['key']]['cohort']=='real']
    # One explicit warmup per worker process; never mislabeled a measured board.
    warm=time.perf_counter();timed_board(e.load_raw(index[items[0]['key']]),model,ocr);warm=time.perf_counter()-warm
    all_results=[]
    for repeat in range(3):
        for item in items:
            row=index[item['key']];dest=folder/'cases'/f'{repeat}__{row["key"]}.json'
            e.check_source_files(row)
            if dest.exists():
                rec=e.payload(dest)
                if rec['candidate_sha256']!=e.digest(OUT/'candidate.json') or rec['raw_sha256']!=item['raw_sha256']:raise ValueError('Timing resume identity')
            else:
                t=time.perf_counter();raw=e.load_raw(row);io=time.perf_counter()-t;rec=timed_board(raw,model,ocr)
                base=e.baseline(row);previous=e.load_result('cascade-offline','real',row)['policies']['ink-ocr']
                if rec['base_predictions']!=base['predictions'] or rec['policy']!=previous or rec['routes']!=item['routes']:raise ValueError('Live path disagrees with saved candidate')
                rec=e.seal(dict(rec,candidate_sha256=e.digest(OUT/'candidate.json'),repeat=repeat,key=row['key'],
                       input_loading_seconds=io,cold_model_loading_seconds=cold,warmup_seconds=warm))
                e.atomic(dest,rec)
            all_results.append(rec)
            print('timing',len(all_results),'/54',flush=True)
    fields=all_results[0]['times_seconds']
    summary={k:{'median':float(np.median([r['times_seconds'][k] for r in all_results])),
                 'p95_linear':float(np.quantile([r['times_seconds'][k] for r in all_results],.95))} for k in fields}
    e.atomic(folder/'report.json',{'cases':18,'repeats':3,'measurements':54,'warmup_boards_per_process':1,
          'summary_seconds':summary,'new_recognizer_calls_measured':sum(r['queries'] for r in all_results),
          'cold_and_warmup_recorded_per_measurement':True,'cache_used_for_timing':False,
          'excludes_detector_and_disk_io':True,'p95_limitation':'Repeated measurements of only18 development photos, not54 independent photos'})
    e.atomic(folder/'completion.json',e.seal({'measurements':54,'records':{f'{r["repeat"]}__{r["key"]}':r['payload_sha256'] for r in all_results}}))
    print('COMPLETE ink-ocr timing 18',flush=True)

def supervise(action):
    import psutil
    from src import svm_memory_benchmark as safety
    OUT.mkdir(parents=True,exist_ok=True);lock=e.OUT/'active-run.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    child=None;start=time.perf_counter();rss=private=0;minimum=None;maximum=0.;stop=None
    try:
        sample=safety.system_sample()
        if sample['available_bytes']<3*1024**3 or (sample['commit_ratio'] is not None and sample['commit_ratio']>=.85):raise RuntimeError('NOT_STARTED_SAFETY_GATE')
        gate=safety.Safety(min(2*1024**3,sample['available_bytes']-2*1024**3),2*1024**3,3600 if action=='protect' else 900)
        env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',INK_CANDIDATE_WORKER='1')
        child=subprocess.Popen([sys.executable,'-B','-u','-m','src.ink_ocr_candidate','_'+action],cwd=e.ROOT,env=env)
        while child.poll() is None:
            try:r,p,missing=safety.process_sample(child.pid)
            except psutil.NoSuchProcess:continue
            sample=safety.system_sample();rss=max(rss,r);private=max(private,p);minimum=sample['available_bytes'] if minimum is None else min(minimum,sample['available_bytes']);maximum=max(maximum,sample['commit_ratio'] or 0.)
            stop='memory_sampling_incomplete' if missing else gate.reason(time.perf_counter()-start,r,p,sample)
            if stop:safety.terminate_child(child);break
            time.sleep(.2)
        if child.wait() or stop:raise RuntimeError('Worker stopped '+str(stop or child.returncode))
    except BaseException as ex:
        stop=stop or repr(ex);raise
    finally:
        if child and child.poll() is None:safety.terminate_child(child)
        e.atomic(OUT/action/('session-'+str(time.time_ns())+'.json'),{'wall_seconds':time.perf_counter()-start,'peak_tree_RSS':rss,
            'peak_tree_private':private,'min_free_bytes':minimum,'max_commit_ratio':maximum,'stop_reason':stop,
            'return_code':None if child is None else child.returncode,'sample_interval':.2})
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','protect','timing','_protect','_timing']);p.add_argument('--authorized-local-run',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action.startswith('_'):
        if os.environ.get('INK_CANDIDATE_WORKER')!='1':raise ValueError('Use bounded supervisor')
        (protect if a.action=='_protect' else timing)()
    elif not a.authorized_local_run:p.error('--authorized-local-run required')
    else:supervise(a.action)

if __name__=='__main__':main()
