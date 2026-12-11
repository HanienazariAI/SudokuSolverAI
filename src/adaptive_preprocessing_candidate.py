"""One fixed, conservative FFT screen; independent research, never product import."""
from pathlib import Path
from collections import Counter
import argparse,os,subprocess,sys,time
import cv2,numpy as np
from src import versioned_json as j,recovery_experiments as r,recovery_fusion as group

OUT=r.ROOT/'artifacts/adaptive-preprocessing-candidate-v1'
CONFIG={'version':'adaptive-fft-v1','diagnostic_input':'original raw81x42x42; central32x32 only',
 'diagnostic_inset':5,'detrend':'least-squares affine plane then2D Hann',
 'frequency_band_cycles_per_pixel':[.18,.50],'peak_pair_neighborhood_radius_bins':1,
 'min_peak_pair_energy_fraction':.25,'min_band_rms_gray':2.,'min_laplacian_variance':25.,
 'coherence_tolerance_bins':1,'minimum_coherent_cells':41,
 'svm_on':'Gaussian3x3,sigma0.6,REFLECT_101 then B','svm_off':'original B',
 'easyocr':'raw42','pixel_features':'original B','threshold_search':False,
 'origin_claim':'periodic texture evidence only; cannot establish screen versus printed halftone',
 'limits':{'preflight_free_bytes':3*1024**3,'reserve_bytes':2*1024**3,'cap_bytes':2*1024**3,'commit_ratio':.85,'seconds':900,'threads':2}}

def spectral_cell(tile):
    n=32;yy,xx=np.mgrid[:n,:n];design=np.stack([np.ones(n*n),xx.ravel(),yy.ravel()],axis=1)
    x=tile.astype(np.float64);plane=(design@np.linalg.lstsq(design,x.ravel(),rcond=None)[0]).reshape(n,n)
    window=np.outer(np.hanning(n),np.hanning(n));residual=(x-plane)*window
    power=np.abs(np.fft.fftshift(np.fft.fft2(residual)))**2
    fy,fx=np.meshgrid(np.fft.fftshift(np.fft.fftfreq(n)),np.fft.fftshift(np.fft.fftfreq(n)),indexing='ij')
    band=(np.hypot(fx,fy)>=.18)&(np.hypot(fx,fy)<=.50);total=float(power[band].sum())
    row,col=np.unravel_index(np.argmax(np.where(band,power,-1)),power.shape);ky,kx=row-n//2,col-n//2
    indices=set()
    for sign in (-1,1):
        for dy in (-1,0,1):
            for dx in (-1,0,1):indices.add(((n//2+sign*ky+dy)%n,(n//2+sign*kx+dx)%n))
    pair=sum(power[y,x] for y,x in indices if band[y,x]);fraction=float(pair/total) if total>1e-12 else 0.
    rms=float(np.sqrt(total/(n*n*np.square(window).sum())))
    lap=float(cv2.Laplacian(tile,cv2.CV_64F).var())
    if ky<0 or (ky==0 and kx<0):kx,ky=-kx,-ky
    return {'peak_bins':[int(kx),int(ky)],'peak_pair_fraction':fraction,'band_rms':rms,'laplacian_variance':lap,
      'qualifies':bool(fraction>=.25 and rms>=2. and lap>=25.)}

def distance(a,b):
    def wrapped(x,y):
        d=np.abs(np.array(x)-np.array(y));return float(np.minimum(d,32-d).max())
    return min(wrapped(a,b),wrapped(a,[-x for x in b]))

def decide(raw):
    """Pixels only. No labels, filenames, source type, model outputs or puzzle IDs."""
    if raw.shape!=(81,42,42) or raw.dtype!=np.uint8:raise ValueError('Expected81x42x42uint8')
    cells=[spectral_cell(im[5:37,5:37]) for im in raw];qualified=[i for i,c in enumerate(cells) if c['qualifies']]
    clusters=[sorted(j for j in qualified if distance(cells[i]['peak_bins'],cells[j]['peak_bins'])<=1) for i in qualified]
    best=min(clusters,key=lambda c:(-len(c),c)) if clusters else []
    enabled=len(best)>=41
    return {'blur_enabled':enabled,'noise_type':'coherent_periodic_texture' if enabled else 'insufficient_or_uncertain_periodic_evidence',
      'reason':'majority_coherent_high_frequency_peak_with_quality_gates' if enabled else 'retain_original_B_conservatively',
      'coherent_cells':len(best),'qualifying_cells':len(qualified),'median_peak_fraction':float(np.median([c['peak_pair_fraction'] for c in cells])),
      'median_band_rms':float(np.median([c['band_rms'] for c in cells])),
      'median_laplacian_variance':float(np.median([c['laplacian_variance'] for c in cells])),
      'dominant_peak_bins':cells[best[0]]['peak_bins'] if best else None,'cells':cells}

def prepare():
    r.checked()
    paths=['src/adaptive_preprocessing_candidate.py','tests/test_adaptive_preprocessing_candidate.py',
      'artifacts/recognition-recovery-candidate-v1/candidate-revision3.json',
      'artifacts/recognition-recovery-candidate-v1/group-completion.json',
      'artifacts/recognition-recovery-candidate-v1/hybrid-plan.json',
      'metadata/manifests/recognition-ink-ocr-v1.json']
    for job in j.read(r.OUT/'hybrid-plan.json')['jobs']:
        p=r.OUT/'hybrid-svm'/(job['key']+'.json')
        if r.sha(p)!=job['svm_sha256']:raise ValueError('Accepted Gaussian SVM checkpoint changed')
        paths.append(str(p.relative_to(r.ROOT)))
    j.write(OUT/'candidate.json',{'config':CONFIG,'pins':{p:r.sha(r.ROOT/p) for p in paths},
       'selection':'one predeclared rule on20development photos; no sealed/final Test input',
       'threshold_lock':'written before screen metrics; no retuning on these20photos'})
    print('PREPARED adaptive-fft20 NO_INFERENCE')
def checked():
    r.checked();p=j.read(OUT/'candidate.json')
    if p['config']!=CONFIG:raise ValueError('Fixed FFT configuration changed; do not retune')
    for path,h in p['pins'].items():
        if r.sha(r.ROOT/path)!=h:raise ValueError('Pinned input/code changed: '+path)
    return p

def metrics(y,p,flags):
    return r.screen.metrics(y,p,flags)
def comparisons(y,baseline,candidate):
    return {'corrected':sum(a!=v and b==v for a,b,v in zip(baseline,candidate,y)),
      'new_errors':sum(a==v and b!=v for a,b,v in zip(baseline,candidate,y))}

def screen():
    checked();cv2.setNumThreads(2);start=time.perf_counter();records=[];missing=[]
    for row in r.all_screen_rows():
        dest=OUT/'cases'/(row['key']+'.json');raw=r.raw_case(row);baseline,features,previous=r.base_and_features(row)
        cache=r.cache_cells(row,raw);old_ocr={'predictions':[cache[i]['prediction'] if i in cache else None for i in range(81)]}
        old_group=group.group_fuse(baseline,features,old_ocr)
        expected=j.read(r.OUT/'group-screen/cases'/(row['key']+'.json'))['policy']
        assert old_group==expected
        pending_path=OUT/'pending'/(row['key']+'.json')
        if dest.exists():
            rec=j.read(dest)
            if rec['candidate_sha256']!=r.sha(OUT/'candidate.json') or rec['raw_sha256']!=r.array_sha(raw):raise ValueError('Adaptive Resume mismatch')
            for i,ev in rec['ocr_evidence'].items():
                if ev.get('path'):
                    path=OUT/ev['path']
                    if r.sha(path)!=ev['sha256']:raise ValueError('Completed OCR file changed')
                    cell=j.read(path)
                    if cell['input_sha256']!=r.array_sha(raw[int(i)]) or cell['candidate_sha256']!=rec['candidate_sha256']:raise ValueError('Completed OCR lineage changed')
        elif pending_path.exists():
            rec={k:v for k,v in j.read(pending_path).items() if k not in ('hash_format','payload_sha256')}
            if rec['candidate_sha256']!=r.sha(OUT/'candidate.json') or rec['raw_sha256']!=r.array_sha(raw):raise ValueError('Pending adaptive Resume mismatch')
            for i in rec['missing_ocr_indices']:
                path=OUT/'new-raw-ocr'/row['key']/('%02d.json'%i)
                if path.exists():
                    cell=j.read(path)
                    if cell['candidate_sha256']!=rec['candidate_sha256'] or cell['input_sha256']!=r.array_sha(raw[i]):raise ValueError('Pending OCR identity mismatch')
                    r.validate_ocr(cell);cache[i]=cell
                    rec['ocr_evidence'][str(i)].update(path=str(path.relative_to(OUT)),sha256=r.sha(path))
            rec['missing_ocr_indices']=[i for i in rec['missing_ocr_indices'] if i not in cache]
            if not rec['missing_ocr_indices']:
                base={'predictions':rec['svm_predictions'],'scores':{'values':rec['svm_scores']}}
                op={'predictions':[cache[i]['prediction'] if i in cache else None for i in range(81)]}
                policy=group.group_fuse(base,features,op);seq=r.c.fuse(base,features,op)
                rec.update(adaptive_group_metrics=metrics(row['labels'],policy['predictions'],policy['abstain']),
                  adaptive_sequential_metrics=metrics(row['labels'],seq['predictions'],seq['abstain']),
                  adaptive_group=policy,adaptive_sequential=seq,
                  versus_group=comparisons(row['labels'],old_group['predictions'],policy['predictions']),
                  versus_frozen=comparisons(row['labels'],previous['predictions'],policy['predictions']))
                j.write(dest,rec)
        else:
            t=time.perf_counter();decision=decide(raw);decision_seconds=time.perf_counter()-t
            bp=r.OUT/'hybrid-svm'/(row['key']+'.json');blurred=j.read(bp)
            if blurred['identity']['raw_sha256']!=r.array_sha(raw):raise ValueError('Blurred SVM cache input mismatch')
            base=blurred if decision['blur_enabled'] else baseline;rr=r.c.route(base,features)
            need=[i for i,rs in enumerate(rr) if rs and i not in cache]
            cell_files={str(i):{'input_sha256':r.array_sha(raw[i]),'cached':i in cache} for i,rs in enumerate(rr) if rs}
            for i in need:
                path=OUT/'new-raw-ocr'/row['key']/('%02d.json'%i)
                if path.exists():
                    cell=j.read(path)
                    if cell['candidate_sha256']!=r.sha(OUT/'candidate.json') or cell['input_sha256']!=r.array_sha(raw[i]):raise ValueError('New OCR identity mismatch')
                    r.validate_ocr(cell);cache[i]=cell;cell_files[str(i)].update(path=str(path.relative_to(OUT)),sha256=r.sha(path))
            pending=[i for i in need if i not in cache]
            op={'predictions':[cache[i]['prediction'] if i in cache else None for i in range(81)]}
            rec={'key':row['key'],'cohort':row['cohort'],'puzzle_id':row['puzzle_id'],'labels':row['labels'],
              'candidate_sha256':r.sha(OUT/'candidate.json'),'raw_sha256':r.array_sha(raw),'decision':decision,'decision_seconds':decision_seconds,
              'baseline_metrics':metrics(row['labels'],previous['predictions'],previous['abstain']),
              'group_metrics':metrics(row['labels'],old_group['predictions'],old_group['abstain']),
              'svm_metrics':metrics(row['labels'],base['predictions'],[False]*81),
              'baseline_predictions':previous['predictions'],'group_predictions':old_group['predictions'],
              'svm_predictions':base['predictions'],'svm_scores':base['scores']['values'],'routes':rr,
              'ocr_calls':sum(bool(x) for x in rr),'missing_ocr_indices':pending,'ocr_evidence':cell_files,
              'adaptive_group_metrics':None,'adaptive_sequential_metrics':None,'scope':'stored-score replay, not new model inference'}
            if not pending:
                policy=group.group_fuse(base,features,op);seq=r.c.fuse(base,features,op)
                rec.update(adaptive_group_metrics=metrics(row['labels'],policy['predictions'],policy['abstain']),
                  adaptive_sequential_metrics=metrics(row['labels'],seq['predictions'],seq['abstain']),
                  adaptive_group=policy,adaptive_sequential=seq,
                  versus_group=comparisons(row['labels'],old_group['predictions'],policy['predictions']),
                  versus_frozen=comparisons(row['labels'],previous['predictions'],policy['predictions']))
            # Pending records are separate, never sealed as completed cases with invented OCR.
            if pending:j.write(OUT/'pending'/(row['key']+'.json'),rec)
            else:j.write(dest,rec)
        records.append(rec);missing.extend({'key':row['key'],'index':i,'input_sha256':rec['ocr_evidence'][str(i)]['input_sha256']} for i in rec['missing_ocr_indices'])
    def aggregate(co):
        chosen=[v for v in records if v['cohort']==co];complete=all(v['adaptive_group_metrics'] is not None for v in chosen)
        result={'images':len(chosen),'complete':complete,'blur_enabled':sum(v['decision']['blur_enabled'] for v in chosen)}
        for field in ('baseline_metrics','group_metrics','adaptive_group_metrics'):
            if any(v[field] is None for v in chosen):result[field]=None;continue
            result[field]={k:sum(v[field][k] for v in chosen) for k in ('total_errors','unflagged_errors','review_cells','blank_to_digit','digit_to_blank','digit_to_wrong_digit')}
            result[field]['exact_boards']=sum(v[field]['exact_board'] for v in chosen)
        if complete:
            gm=result['group_metrics'];cm=result['adaptive_group_metrics'];fm=result['baseline_metrics']
            lost=[v['key'] for v in chosen if v['baseline_metrics']['exact_board'] and not v['adaptive_group_metrics']['exact_board']]
            result['lost_frozen_exact_boards']=lost
            result['preservation_pass']=not lost and all(cm[k]<=fm[k] for k in ('total_errors','unflagged_errors','blank_to_digit'))
            result['improves_group']=cm['total_errors']<gm['total_errors'] and cm['unflagged_errors']<=gm['unflagged_errors'] and cm['blank_to_digit']<=gm['blank_to_digit']
        return result
    report={'config_locked':True,'new_model_inference_calls':0,'cases':20,'cohorts':{co:aggregate(co) for co in ('real','monitor')},
       'enabled_keys':[v['key'] for v in records if v['decision']['blur_enabled']],
       'pending_raw_ocr_calls':len(missing),'pending_cells':missing,'analysis_seconds':time.perf_counter()-start,
       'warning':'Source labels only score development decisions. FFT cannot prove display origin, useful filtering or digit sharpness.'}
    paper=report['cohorts']['real'];monitor=report['cohorts']['monitor']
    report['stop']=paper.get('preservation_pass') is False or (monitor['complete'] and not monitor.get('improves_group',False))
    report['screen_pass']=not report['stop'] and not missing and paper.get('preservation_pass',False) and monitor.get('improves_group',False)
    # Distinct filenames for pending/complete report, preserving completed evidence.
    name='screen-pending.json' if missing else 'screen-report.json'
    if (OUT/name).exists():
        old=j.read(OUT/name)
        if {k:v for k,v in old.items() if k not in ('hash_format','payload_sha256','analysis_seconds')}!={k:v for k,v in report.items() if k!='analysis_seconds'}:
            if not missing:raise ValueError('Changed completed adaptive summary')
            name='screen-pending-'+j.digest(missing)[:12]+'.json'
            if not (OUT/name).exists():j.write(OUT/name,report)
    else:j.write(OUT/name,report)
    call_plan=OUT/'new-call-plan.json'
    if call_plan.exists():
        old=j.read(call_plan)
        if old['candidate_sha256']!=r.sha(OUT/'candidate.json') or any(cell not in old['cells'] for cell in missing):raise ValueError('New unregistered OCR request')
    else:j.write(call_plan,{'candidate_sha256':r.sha(OUT/'candidate.json'),'cells':missing,'new_calls':len(missing),'eligible_to_request':bool(missing and not report['stop']),
      'reason':'Exact raw OCR missing after fixed adaptive routing; do not substitute filtered OCR or invent unqueried values.'})
    print('ADAPTIVE_SAVED_SCREEN',name,'enabled',report['enabled_keys'],'new_calls',len(missing),'stop',report['stop'],flush=True)
    for co,x in report['cohorts'].items():print(co,x,flush=True)

def fill_worker(budget):
    checked();plan=j.read(OUT/'new-call-plan.json')
    if not plan['eligible_to_request'] or plan['new_calls']!=budget:raise ValueError('Exact approved call budget required; stopped candidates cannot infer')
    if plan['candidate_sha256']!=r.sha(OUT/'candidate.json'):raise ValueError('Call plan identity changed')
    rows={x['key']:x for x in r.all_screen_rows()};predict=None
    for cell in plan['cells']:
        row=rows[cell['key']];raw=r.raw_case(row)[cell['index']];path=OUT/'new-raw-ocr'/cell['key']/('%02d.json'%cell['index'])
        if r.array_sha(raw)!=cell['input_sha256']:raise ValueError('OCR pixel mismatch')
        if path.exists():
            old=j.read(path)
            if old['input_sha256']!=cell['input_sha256'] or old['candidate_sha256']!=r.sha(OUT/'candidate.json'):raise ValueError('OCR Resume mismatch')
            continue
        if predict is None:predict=r.e.predictor('easyocr-auto')
        t=time.perf_counter();result=r.c.parse(predict(raw))
        j.write(path,{'candidate_sha256':r.sha(OUT/'candidate.json'),'input_sha256':cell['input_sha256'],**result,'seconds':time.perf_counter()-t})
    print('COMPLETE adaptive raw-ocr',budget,flush=True)

def owner_fill(budget):
    from src import svm_memory_benchmark as safety
    checked();plan=j.read(OUT/'new-call-plan.json')
    if not plan['eligible_to_request'] or plan['new_calls']!=budget:raise ValueError('Unapproved/ineligible exact budget')
    lock=OUT/'active-run.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    folder=OUT/'sessions'/str(time.time_ns());child=None;reason=None;samples=[];initial=None;t=time.perf_counter()
    try:
        initial=safety.system_sample();print('PREFLIGHT adaptive free_GiB',initial['available_bytes']/2**30,'required3 Commit',initial['commit_ratio'],flush=True)
        if initial['available_bytes']<3*1024**3 or (initial['commit_ratio'] is not None and initial['commit_ratio']>=.85):reason='NOT_STARTED_SAFETY_GATE';print(reason,flush=True);return 2
        gate=safety.Safety(min(2*1024**3,initial['available_bytes']-2*1024**3),2*1024**3,900)
        env=dict(os.environ,ADAPTIVE_FILL_WORKER='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
        child=subprocess.Popen([sys.executable,'-B','-u','-m','src.adaptive_preprocessing_candidate','_fill','--max-new-ocr',str(budget)],cwd=r.ROOT,env=env)
        while child.poll() is None:
            try:rss,private,missing=safety.process_sample(child.pid)
            except Exception:
                if child.poll() is not None:break
                raise
            sample=safety.system_sample();elapsed=time.perf_counter()-t;samples.append(dict(seconds=elapsed,rss=rss,private=private,**sample))
            reason='memory_sampling_incomplete' if missing else gate.reason(elapsed,rss,private,sample)
            if reason:safety.terminate_child(child);break
            time.sleep(.1)
        rc=child.wait()
        if rc or reason:reason=reason or 'worker_nonzero_exit:'+str(rc);print('STOPPED',reason,flush=True);return 2
        return 0
    except Exception as ex:reason=type(ex).__name__+':'+str(ex);print('STOPPED',reason,flush=True);raise
    finally:
        if child and child.poll() is None:safety.terminate_child(child)
        path=folder/'summary.json';j.write(path,{'reason':reason,'seconds':time.perf_counter()-t,'initial':initial,'samples':samples,'worker_code':None if child is None else child.returncode})
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()
        print('REPORT',path,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','screen','fill-ocr','_fill']);p.add_argument('--max-new-ocr',type=int);p.add_argument('--authorized-local-run',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='screen':screen()
    elif a.action=='_fill':
        if os.environ.get('ADAPTIVE_FILL_WORKER')!='1':p.error('Use supervised owner command')
        cv2.setNumThreads(2);fill_worker(a.max_new_ocr)
    elif not a.authorized_local_run:p.error('--authorized-local-run required')
    else:return owner_fill(a.max_new_ocr)
    return 0
if __name__=='__main__':raise SystemExit(main())
