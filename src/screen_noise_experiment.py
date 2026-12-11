"""Independent, bounded screen-photo experiment. No production recognition changes.

prepare: saved-output metrics and filter previews only.
run: OWNER-LOCAL inference, explicit authorization flag, supervised resources.
"""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import cv2
from PIL import Image,ImageDraw
from src import versioned_json as j

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/screen-noise-v1'
CONFIG={'version':'screen-noise-v1','gaussian':{'kernel':[3,3],'sigmaX':.6,'sigmaY':.6,'border':'BORDER_REFLECT_101'},
 'median':{'kernel':3,'border':'OpenCV replicate'},'scope':'raw gray42 after fixed extraction; no resize/centering',
 'svm':'fixed256 C1; filtered then B','easyocr':'filtered raw before B; existing frozen parser/settings',
 'fusion':'unchanged no-centering ink-ocr','threads':2,'cap_bytes':2*1024**3,'reserve_bytes':2*1024**3,
 'preflight_free_bytes':3*1024**3,'commit_limit':.85,'timeout_seconds':900}
CASES={
 'monitor-01':{'token':'f92c5ca4e22b44bf8c26a5591ad9c537','rows':['308000090','600000500','040007000','051009000','000000000','409810006','010308000','006050000','500471003']},
 'monitor-02':{'token':'af5eb7fde2a54d7ba8a22b540bf7ef9b','rows':['100080009','050601020','000503000','096104830','300060005','015908460','000705000','080309070','500010003']}}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def metrics(labels,predictions,review=None):
    y=np.asarray(labels);p=np.asarray(predictions)
    if y.shape!=p.shape or y.ndim!=1 or not len(y) or not np.isin(y,range(10)).all() or not np.isin(p,range(-1,10)).all():raise ValueError('Invalid metrics input')
    recalls=[];f1=[];supported_f1=[]
    for k in range(10):
        tp=int(((y==k)&(p==k)).sum());fn=int(((y==k)&(p!=k)).sum());fp=int(((y!=k)&(p==k)).sum())
        f1.append(2*tp/(2*tp+fn+fp) if 2*tp+fn+fp else 0.)
        if (y==k).any():recalls.append(tp/(tp+fn));supported_f1.append(f1[-1])
    digit=y>0;blank=y==0;wrong=p!=y
    result={'cells':len(y),'cell_accuracy':float((~wrong).mean()),'digit_accuracy':float((p[digit]==y[digit]).mean()) if digit.any() else None,
      'blank_accuracy':float((p[blank]==0).mean()) if blank.any() else None,'macro_f1_fixed_10':float(np.mean(f1)),
      'macro_f1_supported':float(np.mean(supported_f1)),'balanced_accuracy_supported':float(np.mean(recalls)),
      'support':{str(k):int((y==k).sum()) for k in range(10)},'total_errors':int(wrong.sum()),
      'digit_to_blank':int((digit&(p==0)).sum()),'digit_to_wrong_digit':int((digit&(p>0)&wrong).sum()),
      'blank_to_digit':int((blank&(p>0)).sum()),'invalid_digit':int((digit&(p==-1)).sum()),'invalid_blank':int((blank&(p==-1)).sum()),
      'invalid_outputs':int((p==-1).sum()),'exact_board':bool((~wrong).all()) if len(y)==81 else None}
    if review is not None:
        r=np.asarray(review,dtype=bool)
        if r.shape!=y.shape:raise ValueError('Review shape mismatch')
        result.update(review_cells=int(r.sum()),flagged_errors=int((r&wrong).sum()),unflagged_errors=int((~r&wrong).sum()),correct_flagged=int((r&~wrong).sum()))
    return result

def filtered(raw,arm):
    if raw.dtype!=np.uint8 or raw.shape!=(81,42,42):raise ValueError('Expected81 gray42 crops')
    if arm=='gaussian':return np.stack([cv2.GaussianBlur(im,(3,3),.6,sigmaY=.6,borderType=cv2.BORDER_REFLECT_101) for im in raw])
    if arm=='median':return np.stack([cv2.medianBlur(im,3) for im in raw])
    raise ValueError('Unknown filter')

def source(case):return ROOT/'artifacts/stage7-runtime-v1'/CASES[case]['token']
def load_saved(case):
    folder=source(case);s=j.read(folder/'snapshot.json');r=s['response']
    if r['provenance']['freeze_sha256']!=sha(ROOT/'metadata/manifests/recognition-ink-ocr-v1.json'):raise ValueError('Saved architecture mismatch')
    for name,h in s['assets'].items():
        if sha(folder/'assets'/name)!=h:raise ValueError('Source asset changed')
    raw=np.stack([np.array(Image.open(folder/'assets'/f'cell-{i:02}.png')) for i in range(81)])
    labels=list(map(int,''.join(CASES[case]['rows'])))
    return r,raw,labels

def ordered_fusion(base,features,ocr,order):
    """Diagnostic replay only: frozen replacement rule with explicit iteration order."""
    from src.ink_ocr_candidate import route
    from src.ocr_improvement_experiments import conflicts
    rr=route(base,features);p=list(base['predictions']);review=[False]*81
    if sorted(order)!=list(range(81)):raise ValueError('Not a cell permutation')
    for i in order:
        old=p[i];v=ocr[i];valid=type(v) is int and 1<=v<=9
        if 'blank_with_ink' in rr[i] and valid:
            trial=p.copy();trial[i]=v
            if conflicts(trial)-conflicts(p):review[i]=True
            else:p=trial
        elif rr[i] and (not valid or v!=old):review[i]=True
    for pair in conflicts(p):review[pair[0]]=review[pair[1]]=True
    return {'predictions':p,'review':review}

def saved_report(case):
    from src.diagnostic_preprocessing import transform
    from src.ocr_improvement_experiments import ink
    from src.ink_ocr_candidate import fuse
    r,raw,y=load_saved(case);review=[c['review_required'] for c in r['cells']]
    base={'predictions':[c['baseline_prediction'] for c in r['cells']],'scores':{'values':[c['scores']['values'] for c in r['cells']]}}
    called=[i for i,c in enumerate(r['cells']) if c.get('ocr') is not None]
    ocr=[c['ocr']['prediction'] if c.get('ocr') is not None else None for c in r['cells']]
    features=[ink(im) for im in transform(raw,'B')]
    expected=fuse(base,features,{'predictions':ocr});assert expected['predictions']==np.array(r['raw_grid']).reshape(-1).tolist()
    forward=ordered_fusion(base,features,ocr,list(range(81)));assert forward['predictions']==expected['predictions'] and forward['review']==expected['abstain']
    reverse=ordered_fusion(base,features,ocr,list(reversed(range(81))))
    swap=list(range(81));swap[1],swap[28]=swap[28],swap[1];swapped=ordered_fusion(base,features,ocr,swap)
    return {'reference_approval':'owner confirmed both original-image transcriptions;2026-12-10',
      'svm':metrics(y,base['predictions'],review),'easyocr_called_only':metrics([y[i] for i in called],[ocr[i] for i in called]),
      'ink_ocr':metrics(y,expected['predictions'],review),'easyocr_calls':len(called),
      'order_diagnostic':{'reverse_changed_cells':[i for i in range(81) if reverse['predictions'][i]!=forward['predictions'][i]],
       'reverse':metrics(y,reverse['predictions'],reverse['review']),
       'swap_R1C2_R4C2_changed_cells':[i for i in range(81) if swapped['predictions'][i]!=forward['predictions'][i]],
       'swap_values':{'R1C2':swapped['predictions'][1],'R4C2':swapped['predictions'][28]},
       'scope':'saved-score counterfactual, not an accepted policy or new inference'}}

def prepare():
    from src.recognition_runtime import verify_freeze,FREEZE
    verify_freeze();cv2.setNumThreads(2)
    pins={'metadata/manifests/recognition-ink-ocr-v1.json':sha(FREEZE),'src/screen_noise_experiment.py':sha(__file__),
      'src/svm_memory_benchmark.py':sha(ROOT/'src/svm_memory_benchmark.py')}
    reports={};jobs=[]
    for case in CASES:
        reports[case]=saved_report(case);r,raw,y=load_saved(case)
        pins[str((source(case)/'snapshot.json').relative_to(ROOT))]=sha(source(case)/'snapshot.json')
        sheet=Image.new('RGB',(9*132,9*100+28),'white');d=ImageDraw.Draw(sheet)
        d.text((4,5),case+' | raw / Gaussian .6 / Median3 | preview only, no inference',fill='black')
        candidates={arm:filtered(raw,arm) for arm in ('gaussian','median')}
        for i in range(81):
            x=i%9*132;top=i//9*100+28
            for col,im in enumerate((raw[i],candidates['gaussian'][i],candidates['median'][i])):sheet.paste(Image.fromarray(im).convert('RGB'),(x+col*44,top))
            d.text((x,top+45),f'R{i//9+1}C{i%9+1} ref:{y[i]}',fill='black')
        OUT.mkdir(parents=True,exist_ok=True);sheet.save(OUT/(case+'-filter-preview.png'))
        for arm,crops in candidates.items():jobs.append({'case':case,'arm':arm,'raw_sha256':array_sha(raw),'filtered_sha256':array_sha(crops)})
    plan=j.write(OUT/'plan.json',{'config':CONFIG,'references':CASES,'pins':pins,'jobs':jobs,
      'gate':'diagnostic candidates only; owner authorization required for inference; Test excluded',
      'max_new_ocr_calls':324,'baseline_reused':True})
    j.write(OUT/'baseline-report.json',{'plan_sha256':sha(OUT/'plan.json'),'cases':reports,
       'macro_f1_definition':'fixed0..9, zero_division0; invalid -1 yields FN of truth, never an11th macro class',
       'balanced_definition':'mean recall over true supported classes only; not directly comparable between different called panels',
       'svm_review_definition':'review coverage uses frozen final ink-ocr flags, not independent SVM abstention',
       'png_owner_acceptance':'Owner confirms restarted-backend upload succeeded; no repeat needed; OCR accuracy not implied'})
    print('PREPARED screen-noise 4 jobs NO_INFERENCE')
    return plan

def checked():
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT).decode().strip()!='experiment/ocr-improvement':raise ValueError('Wrong branch')
    p=j.read(OUT/'plan.json')
    if p['config']!=CONFIG or p['references']!=CASES:raise ValueError('Experiment configuration changed')
    for name,h in p['pins'].items():
        if sha(ROOT/name)!=h:raise ValueError('Pinned source changed: '+name)
    from src.recognition_runtime import verify_freeze
    verify_freeze();return p

def checkpoint(path,identity,compute):
    if path.exists():
        r=j.read(path)
        if r['identity']!=identity:raise ValueError('Resume identity mismatch')
        return r,False
    return j.write(path,{'identity':identity,**compute()}),True

def execute_job(job,model,ocr_factory):
    from src.benchmark_recognition import hog_features
    from src.diagnostic_preprocessing import transform
    from src.ocr_improvement_experiments import ink
    from src.ink_ocr_candidate import route,fuse,parse
    case,arm=job['case'],job['arm'];folder=OUT/'runs'/case/arm;start=time.perf_counter()
    r,raw,y=load_saved(case);x=filtered(raw,arm)
    identity={'plan_sha256':sha(OUT/'plan.json'),**job}
    if array_sha(raw)!=job['raw_sha256'] or array_sha(x)!=job['filtered_sha256']:raise ValueError('Input pixels changed')
    if (folder/'result.json').exists():
        old=j.read(folder/'result.json')
        if old['identity']!=identity:raise ValueError('Completed job identity mismatch')
        for name,h in old['records'].items():
            if sha(folder/name)!=h:raise ValueError('Completed checkpoint changed')
            j.read(folder/name)
        return old
    b=transform(x,'B');features=[ink(im) for im in b]
    def base_compute():
        t=time.perf_counter();scores=model().decision_function(hog_features(b))
        return {'predictions':scores.argmax(1).tolist(),'scores':{'values':scores.tolist()},'seconds':time.perf_counter()-t,'B_sha256':array_sha(b)}
    base,new=checkpoint(folder/'base.json',identity,base_compute)
    if base['B_sha256']!=array_sha(b):raise ValueError('Cached SVM input mismatch')
    rr=route(base,features);pred=[None]*81;records={'base.json':sha(folder/'base.json')};new_calls=reused=0
    for i,rs in enumerate(rr):
        if not rs:continue
        cell_path=folder/'ocr'/f'cell-{i:02}.json';cell_id={'job':identity,'index':i,'input_sha256':array_sha(x[i])}
        def call():
            t=time.perf_counter();parsed=parse(ocr_factory()(x[i]));return {**parsed,'seconds':time.perf_counter()-t,'routes':rs}
        cell,made=checkpoint(cell_path,cell_id,call);pred[i]=cell['prediction'];new_calls+=int(made);reused+=int(not made)
        records[str(cell_path.relative_to(folder))]=sha(cell_path)
        print(f'OCR {case} {arm} cell{i+1}/81 new={made}',flush=True)
    policy=fuse(base,features,{'predictions':pred});flags=policy['abstain']
    old=[c['prediction'] for c in r['cells']];final=policy['predictions']
    return j.write(folder/'result.json',{'identity':identity,'labels':y,'base':base['predictions'],'scores':base['scores'],
      'policy':policy,'routes':rr,'ocr_predictions':pred,'pixel_features':features,'records':records,
      'query_count':sum(bool(v) for v in rr),'new_ocr_calls_this_attempt':new_calls,'reused_calls_this_attempt':reused,
      'metrics':metrics(y,final,flags),'baseline_metrics':metrics(y,old),
      'corrected_errors':[i for i in range(81) if old[i]!=y[i] and final[i]==y[i]],
      'new_errors':[i for i in range(81) if old[i]==y[i] and final[i]!=y[i]],
      'new_blank_errors':[i for i in range(81) if y[i]==0 and old[i]==0 and final[i]!=0],
      'wall_seconds_this_attempt':time.perf_counter()-start,'timing_scope':'includes resumed checkpoint reads; not paired latency'})

def worker():
    plan=checked();cv2.setNumThreads(2);svm=None;ocr=None
    def model():
        nonlocal svm
        if svm is None:
            import joblib
            svm=joblib.load(ROOT/'artifacts/stage5c/svm-C1.0.joblib')
            if svm.classes_.tolist()!=list(range(10)):raise ValueError('SVM class order')
        return svm
    def recognizer():
        nonlocal ocr
        if ocr is None:
            from src.ocr_improvement_experiments import predictor
            ocr=predictor('easyocr-auto')
        return ocr
    results=[]
    for job in plan['jobs']:
        result=execute_job(job,model,recognizer);results.append(result)
        print('DONE',job['case'],job['arm'],result['metrics']['total_errors'],flush=True)
    j.write(OUT/'completion.json',{'plan_sha256':sha(OUT/'plan.json'),'cases':4,
      'results':{f'{v["identity"]["case"]}/{v["identity"]["arm"]}':sha(OUT/'runs'/v['identity']['case']/v['identity']['arm']/'result.json') for v in results}})
    print('COMPLETE screen-noise 4',flush=True)

def run():
    from src import svm_memory_benchmark as safety
    checked();attempt=OUT/'resources'/str(time.time_ns());initial=safety.system_sample()
    effective=min(CONFIG['cap_bytes'],max(0,initial['available_bytes']-CONFIG['reserve_bytes']))
    if initial['available_bytes']<CONFIG['preflight_free_bytes'] or (initial['commit_ratio'] or 0)>=.85:
        j.write(attempt/'summary.json',{'status':'NOT_STARTED_SAFETY_GATE','initial':initial,'effective_cap_bytes':effective});return 2
    ctx=mp.get_context('spawn');process=ctx.Process(target=worker);process.start()
    gate=safety.Safety(effective,CONFIG['reserve_bytes'],CONFIG['timeout_seconds']);rows=[];reason=None;t=time.perf_counter()
    try:
        while process.is_alive():
            try:rss,private,missing=safety.process_sample(process.pid)
            except Exception:
                if not process.is_alive():break
                raise
            s=safety.system_sample();elapsed=time.perf_counter()-t
            rows.append({'elapsed':elapsed,'rss':rss,'private':private,'free':s['available_bytes'],'commit':s['commit_ratio']})
            reason='memory_sampling_incomplete' if missing else gate.reason(elapsed,rss,private,s)
            if reason:break
            process.join(.1)
    except KeyboardInterrupt:reason='owner_interrupted'
    except Exception as ex:
        reason='supervisor_error:'+type(ex).__name__+':'+str(ex)
    finally:
        if process.is_alive():process.terminate();process.join(5)
        if process.is_alive():process.kill();process.join()
        code=process.exitcode;process.close()
    j.write(attempt/'summary.json',{'status':'PASS' if code==0 and not reason else 'STOPPED','reason':reason,'return_code':code,
      'wall_seconds':time.perf_counter()-t,'initial':initial,'effective_cap_bytes':effective,'samples':rows,
      'scope':'sampled worker tree, excludes supervisor/browser/Next; peak not exact allocation peak',
      'peak_RSS_bytes':max((r['rss'] for r in rows),default=0),'peak_private_bytes':max((r['private'] for r in rows),default=0)})
    return 0 if code==0 and not reason else 2

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run']);p.add_argument('--authorized-local-run',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare();return 0
    if not a.authorized_local_run:p.error('Owner-local inference requires --authorized-local-run')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='2'
    # OS-owned lock releases on normal exit, interruption or process death.
    # Keep the tiny lock file; never remove a previous result to permit Resume.
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a+b') as lock:
        lock.seek(0,2)
        if not lock.tell():lock.write(b'0');lock.flush()
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:p.error('Another screen-noise runner is already active')
        try:return run()
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

if __name__=='__main__':raise SystemExit(main())
