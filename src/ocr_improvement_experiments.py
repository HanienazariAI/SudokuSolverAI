"""Owner-local frozen-model OCR experiments. No training, detector execution or Test route."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from src import stage5d_evaluation as legacy
from src.diagnostic_preprocessing import transform

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/ocr-improvement-v1'
VERSION='ocr-improvement-v1'
STABLE='206de39b956ee63079cf860d4af720ce72d5602f'
MODEL_SHA='90df9a6eb3b65c1a057df961e4a7706f655f35657f6940d528c748a2efc9464b'
OCR_SHA='e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8'
EXPERIMENTS=('easyocr-auto','blank-audit','center-b','cascade-offline')
CANDIDATES=('center-b','ink-ocr','consensus')
CONFIG={'schema_version':1,'threads':2,'blank':{'p95_method':'linear','drop':30,'central_inset':3,'min_area':3},
 'center':{'max_shift':4,'round':'nearest_ties_away_from_zero','border_fill':255,
           'reject_window_touch':True,'reject_long_line_span':28,'max_line_thickness':3,
           'discarded_pixels_must_equal':255,'no_resize_no_rotation':True},
 'cascade':{'low_margin_nonblank_per_board':5,'margin_tie':'row-major','reject_new_conflict_pairs':True,
            'invalid_ocr':'retain_baseline_and_abstain','score_scales_never_combined':True,
            'nonblank_consensus_requires_low_rank_or_conflict':True,'application_order':'row-major'},
 'easyocr':{'input':'shared_saved_automatic_geometry_raw_gray42_A','decoder':'greedy','allowlist':'123456789',
            'batch_size':1,'workers':0,'detector':False,'download_enabled':False},
 'limits':{'cap_GiB':2,'reserve_GiB':2,'commit_ratio':.85,'real_seconds':900,'protected_seconds':3600}}
SOURCES=('src/ocr_improvement_experiments.py','src/diagnostic_preprocessing.py','src/benchmark_recognition.py',
         'src/stage5d_evaluation.py','src/recognition_crops.py','src/geometry.py','src/svm_memory_benchmark.py')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def phash(v):return legacy.payload_hash(v)
def bhash(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if p.exists():
        if p.read_bytes()!=data:raise ValueError('Refuse overwrite of completed file: '+str(p))
        return
    tmp=p.with_suffix(p.suffix+'.partial');tmp.write_bytes(data);os.replace(tmp,p)
def seal(v):return dict(v,payload_sha256=phash(v))
def payload(p):
    v=read(p);body={k:x for k,x in v.items() if k!='payload_sha256'}
    if v.get('payload_sha256')!=phash(body):raise ValueError('Corrupt payload: '+str(p))
    return v
def path(rel):
    p=(ROOT/rel).resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Path escapes project')
    return p
def pixels_ok(x):
    if x.shape!=(81,42,42) or x.dtype!=np.uint8:raise ValueError('Expected81 uint8 gray42 cells')

def ink(im):
    """Contrast-defined proxy, never a true digit mask or guaranteed blank detector."""
    if im.shape!=(42,42) or im.dtype!=np.uint8:raise ValueError('Expected uint8 gray42')
    threshold=float(np.quantile(im,.95,method='linear'))-30
    mask=(im<threshold).astype(np.uint8)
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask[3:39,3:39],8)
    eligible=[i for i in range(1,n) if stats[i,4]>=3]
    result={'suspect_ink':bool(eligible),'threshold':threshold,'area':0,'bbox':None,'centroid':None,
            'long_line':bool((mask.sum(0)>=28).any() or (mask.sum(1)>=28).any())}
    if eligible:
        k=max(eligible,key=lambda i:(stats[i,4],-i));l,t,w,h,a=map(int,stats[k]);cx,cy=centers[k]
        result.update(area=a,bbox=[l+3,t+3,w,h],centroid=[float(cx+3),float(cy+3)],
                      window_touch=bool(l==0 or t==0 or l+w==36 or t+h==36),
                      line_component=bool((w>=28 and h<=3) or (h>=28 and w<=3)))
    return result

def center_cell(im):
    """Integer translation only; refuse any loss of observed B nonwhite pixels."""
    info=ink(im);result={'applied':False,'dx':0,'dy':0,'reason':'no_component','proxy':info,
                       'nonwhite_pixels_lost':0,'true_glyph_mask_available':False}
    if not info['suspect_ink']:return im.copy(),result
    if info['long_line'] or info['line_component']:
        result['reason']='grid_like_long_structure';return im.copy(),result
    if info['window_touch']:
        result['reason']='component_touches_proxy_window';return im.copy(),result
    delta=20.5-np.array(info['centroid']);shift=np.sign(delta)*np.floor(abs(delta)+.5)
    dx,dy=np.clip(shift,-4,4).astype(int).tolist()
    if not(dx or dy):result['reason']='already_centered';return im.copy(),result
    sx0,sx1=max(0,-dx),min(42,42-dx);sy0,sy1=max(0,-dy),min(42,42-dy)
    keep=np.zeros((42,42),bool);keep[sy0:sy1,sx0:sx1]=True
    if (im[~keep]!=255).any():
        result['reason']='would_discard_nonwhite_pixels';return im.copy(),result
    out=np.full_like(im,255);out[sy0+dy:sy1+dy,sx0+dx:sx1+dx]=im[sy0:sy1,sx0:sx1]
    if int((out!=255).sum())!=int((im!=255).sum()):raise ValueError('Nonwhite support lost')
    result.update(applied=True,dx=dx,dy=dy,reason='translated_without_nonwhite_loss')
    return out,result

def conflicts(pred):
    pairs=set()
    for i in range(81):
        for j in range(i+1,81):
            if pred[i] and pred[i]==pred[j] and (i//9==j//9 or i%9==j%9 or (i//27,i%9//3)==(j//27,j%9//3)):
                pairs.add((i,j,int(pred[i])))
    return pairs
def routing(base,center,features):
    scores=np.asarray(base['scores']['values']);ordered=np.sort(scores,axis=1);margins=ordered[:,-1]-ordered[:,-2]
    pred=base['predictions'];nonblank=[i for i,p in enumerate(pred) if p>0]
    low=set(sorted(nonblank,key=lambda i:(margins[i],i))[:5]);bad={i for pair in conflicts(pred) for i in pair[:2]}
    reasons=[]
    for i,p in enumerate(pred):
        r=[]
        if p==0 and features[i]['suspect_ink']:r.append('blank_with_ink')
        if i in low:r.append('low_margin_rank')
        if center['predictions'][i]!=p:r.append('centering_disagreement')
        if i in bad:r.append('sudoku_conflict')
        reasons.append(r)
    return reasons
def fuse(base,center,ocr,features,candidate):
    """No labels/font/photo IDs/solver/confidence mixing enter replacement decisions."""
    if candidate not in ('ink-ocr','consensus'):raise ValueError('Unknown cascade')
    reasons=routing(base,center,features);pred=list(base['predictions']);abstain=[False]*81;decisions=[]
    for i,flags in enumerate(reasons):
        old=pred[i];v=ocr['predictions'][i];valid=isinstance(v,int) and 1<=v<=9
        proposal=None;reason='retain_baseline'
        if 'blank_with_ink' in flags and valid:proposal=v;reason='ink_and_valid_single_digit'
        elif (candidate=='consensus' and old>0 and valid and v==center['predictions'][i] and v!=old
              and center['centering'][i]['applied'] and any(f in flags for f in ('low_margin_rank','sudoku_conflict'))):proposal=v;reason='safe_center_ocr_agree_and_suspect'
        if proposal is not None:
            trial=pred.copy();trial[i]=proposal
            if conflicts(trial)-conflicts(pred):abstain[i]=True;reason='new_conflict_reject'
            else:pred=trial
        elif flags and (not valid or v!=old):abstain[i]=True;reason='unresolved_evidence'
        decisions.append({'index':i,'route':flags,'old':old,'new':pred[i],'reason':reason,'abstain':abstain[i]})
    for i in {i for pair in conflicts(pred) for i in pair[:2]}:
        abstain[i]=True;decisions[i]['abstain']=True;decisions[i]['remaining_conflict']=True
    return {'predictions':pred,'abstain':abstain,'decisions':decisions,'manual_corrections':False}

def prepare():
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT).decode().strip()!='experiment/ocr-improvement':raise ValueError('Wrong branch')
    gp=ROOT/'artifacts/stage6-2-ocr-v1/plan.json';sp=ROOT/'artifacts/svm-fulltrain-evaluation-v1/cases.json'
    if digest(gp)!=read(gp.parent/'preparation.json')['plan_sha256'] or digest(sp)!=read(sp.parent/'plan.json')['case_file_sha256']:raise ValueError('Accepted source plan changed')
    if digest(legacy.FREEZE)!=legacy.PINS['freeze']:raise ValueError('Frozen real register changed')
    rows=[]
    for r in read(gp)['rows']:
        rec='artifacts/stage6-2-ocr-v1/svm-B/'+r['slot']+'.json'
        old=read(path(rec))
        ep='artifacts/stage5d-evaluation-v1/easyocr/'+r['case_id']+'.json';previous_ocr=read(path(ep))
        rows.append({'key':r['slot'],'cohort':'real','puzzle_id':r['puzzle_id'],'labels':r['labels'],
          'metadata':previous_ocr['metadata'], 'existing_manual_easyocr':{'path':ep,'sha256':digest(path(ep))},
          'source':{'kind':'automatic','path':r['automatic_path'],'sha256':r['automatic_file_sha256']},
          'raw_bytes_sha256':r['automatic_bytes_sha256'],'B_bytes_sha256':r['transformed_sha256']['B'],
          'baseline':{'path':rec,'sha256':digest(path(rec))},'manual_easyocr':r['case_id']})
        if old['labels']!=r['labels'] or old['identity']['model_sha256']!=MODEL_SHA:raise ValueError('Real baseline identity')
    for r in read(sp):
        if r['cohort'] not in ('validation','synthetic-development'):continue
        ref=r['old']['B']
        if ref is None:
            p='artifacts/svm-fulltrain-evaluation-v1/baseline-validation-B/'+r['case_id']+'.json';ref={'path':p,'sha256':digest(path(p))}
        rows.append({'key':r['cohort']+'__'+r['case_id'],'cohort':r['cohort'],'puzzle_id':r['puzzle_id'],
          'labels':r['labels'],'metadata':r['metadata'],'source':r['source'],'baseline':ref})
    if Counter(r['cohort'] for r in rows)!=Counter({'real':18,'validation':1200,'synthetic-development':684}):raise ValueError('Cohort counts')
    if len({r['key'] for r in rows})!=1902:raise ValueError('Duplicate cases')
    model=ROOT/'artifacts/stage5c/svm-C1.0.joblib';ocr=ROOT/'artifacts/stage5b/easyocr-weights/english_g2.pth'
    if digest(model)!=MODEL_SHA or digest(ocr)!=OCR_SHA:raise ValueError('Model hash')
    inputs=[gp,sp,ROOT/'metadata/manifests/stage5d-real-freeze-v1.json',ROOT/'artifacts/stage5c/validation-x.npy',
            ROOT/'artifacts/stage5c/validation-y.npy',ROOT/'artifacts/stage5d-preprocessing-v1/plan.json']
    plan={'version':VERSION,'config':CONFIG,'stable':STABLE,'models':{'svm_sha256':MODEL_SHA,'ocr_sha256':OCR_SHA},'rows':rows,
      'source_pins':{p:digest(ROOT/p) for p in SOURCES},'input_pins':{str(p.relative_to(ROOT)):digest(p) for p in inputs},
      'versions':{p:importlib.metadata.version(p) for p in ('numpy','pillow','opencv-python-headless','scikit-learn','scikit-image','easyocr','torch','psutil')},
      'no_test':True,'training':False,'protected_requires_frozen_candidate':True}
    plan_path=OUT/'plan.json'
    if plan_path.exists() and read(plan_path)!=plan:
        if any(OUT.rglob('identity.json')):raise ValueError('Executed plan is immutable; use a new version, not reset')
        archive=OUT/'plan-drafts'/(digest(plan_path)+'.json');archive.parent.mkdir(parents=True,exist_ok=True)
        if archive.exists():raise ValueError('Draft archive already exists; preserve for review')
        plan_path.rename(archive)  # preserve pre-execution draft; never touch original manifests/results
    atomic(plan_path,plan)
    print('PREPARED ocr-improvement 18 real + 1884 protected; NO_INFERENCE')
    return plan
def checked_plan(scope='real'):
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT).decode().strip()!='experiment/ocr-improvement':raise ValueError('Wrong branch')
    for ref in ('main','v0.6.0-baseline^{commit}'):
        if subprocess.check_output(['git','rev-parse',ref],cwd=ROOT).decode().strip()!=STABLE:raise ValueError('Stable reference changed')
    plan=read(OUT/'plan.json')
    if plan['version']!=VERSION or plan['config']!=CONFIG:raise ValueError('Configuration changed')
    for p,h in {**plan['source_pins'],**plan['input_pins']}.items():
        if scope=='real' and p.endswith(('validation-x.npy','validation-y.npy')):continue
        if digest(path(p))!=h:raise ValueError('Pinned input/source changed: '+p)
    for p,v in plan['versions'].items():
        if importlib.metadata.version(p)!=v:raise ValueError('Dependency changed: '+p)
    if digest(ROOT/'artifacts/stage5c/svm-C1.0.joblib')!=MODEL_SHA or digest(ROOT/'artifacts/stage5b/easyocr-weights/english_g2.pth')!=OCR_SHA:raise ValueError('Model changed')
    return plan
def baseline(row):
    ref=row['baseline'];p=path(ref['path'])
    if digest(p)!=ref['sha256']:raise ValueError('Baseline changed')
    r=payload(p)
    if r['labels']!=row['labels']:raise ValueError('Labels changed')
    s=np.asarray(r['scores']['values'])
    if s.shape!=(81,10) or r['scores'].get('classes')!=list(range(10)) or not np.isfinite(s).all() or np.argmax(s,axis=1).tolist()!=r['predictions']:raise ValueError('Baseline scores')
    identity=r['identity']
    if identity.get('arm')!='B':raise ValueError('Expected B baseline')
    if identity.get('model_sha256')!=MODEL_SHA:
        pp=ROOT/'artifacts/stage5d-preprocessing-v1/plan.json'
        if (identity.get('model')!='svm' or identity.get('arm')!='B' or identity.get('plan_sha256')!=digest(pp)
            or read(pp)['model_pins']['svm'][1]!=MODEL_SHA):raise ValueError('Baseline model')
    return r
def load_raw(row):
    source=row['source']
    if source['kind']=='automatic':
        p=path(source['path'])
        if digest(p)!=source['sha256']:raise ValueError('Automatic source changed')
        x=np.load(p,allow_pickle=False)
    elif source['kind']=='validation-cache':
        x=np.array(np.load(ROOT/'artifacts/stage5c/validation-x.npy',mmap_mode='r')[source['board_index']],copy=True)
        if np.load(ROOT/'artifacts/stage5c/validation-y.npy',mmap_mode='r')[source['board_index']].tolist()!=row['labels']:raise ValueError('Validation order/labels')
    elif source['kind']=='development':
        original=source['row'];path(original['annotation_absolute'])
        x,y=legacy.load_case(original)
        if y.tolist()!=row['labels']:raise ValueError('Diagnostic label mismatch')
    else:raise ValueError('Forbidden source kind')
    pixels_ok(x)
    if 'raw_bytes_sha256' in row and bhash(x)!=row['raw_bytes_sha256']:raise ValueError('Automatic bytes changed')
    return x
def check_source_files(row):
    source=row['source']
    if source['kind']=='automatic':
        if digest(path(source['path']))!=source['sha256']:raise ValueError('Automatic source changed on resume')
    elif source['kind']=='development':
        r=source['row']
        if digest(path(r['annotation_absolute']))!=r['annotation_sha256']:raise ValueError('Diagnostic annotation changed')
        rel,key=(r['crops_path'],'crops_sha256') if 'crops_path' in r else (r['image_path'],'image_sha256')
        p=(legacy.DATA/rel).resolve()
        if not p.is_relative_to(legacy.DATA.resolve()) or digest(p)!=r[key]:raise ValueError('Diagnostic pixels changed')
    elif source['kind']!='validation-cache':raise ValueError('Forbidden source kind')
def job_folder(experiment,scope,candidate=None):
    p=OUT/experiment/scope
    return p/candidate if scope=='protected' and candidate else p
def frozen(candidate):
    f=payload(OUT/'protected-candidate.json')
    if f['candidate']!=candidate or f['plan_sha256']!=digest(OUT/'plan.json'):raise ValueError('Protected candidate changed')
    report=job_folder('center-b' if candidate=='center-b' else 'cascade-offline','real')/'report.json'
    if digest(report)!=f['real_report_sha256']:raise ValueError('Selected real report changed')
    return f
def load_result(experiment,scope,row,candidate=None):
    p=job_folder(experiment,scope,candidate)/'cases'/(row['key']+'.json')
    r=payload(p)
    expected={'version':VERSION,'plan_sha256':digest(OUT/'plan.json'),'experiment':experiment,'scope':scope,'candidate':candidate}
    if r['identity_hash']!=phash(expected) or r['plan_sha256']!=expected['plan_sha256'] or r['baseline_sha256']!=row['baseline']['sha256']:raise ValueError('Dependency result changed')
    return r
def predictor(experiment):
    import torch
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if experiment=='center-b':
        import joblib
        from src.benchmark_recognition import hog_features
        model=joblib.load(ROOT/'artifacts/stage5c/svm-C1.0.joblib')
        def call(x):
            s=model.decision_function(hog_features(x))
            if model.classes_.tolist()!=list(range(10)):raise ValueError('Unexpected classes')
            return s
        return call
    import easyocr
    model=easyocr.Reader(['en'],gpu=False,detector=False,model_storage_directory=str(ROOT/'artifacts/stage5b/easyocr-weights'),download_enabled=False,verbose=False)
    return lambda im:model.recognize(im,horizontal_list=[[0,42,0,42]],free_list=[],allowlist='123456789',decoder='greedy',batch_size=1,workers=0,detail=1,paragraph=False)

def execute_cases(rows,folder,experiment,identity,scope='real',candidate=None,deps=None):
    """Injectable tiny/fake tests; real predictor is lazy and never called for resumed work."""
    deps=deps or {};loader=deps.get('loader',load_raw);old_loader=deps.get('baseline',baseline);factory=deps.get('factory',predictor)
    dependency=deps.get('dependency',load_result);source_check=deps.get('verify_source',check_source_files);predict=None;records=[]
    identity_hash=phash(identity)
    for position,row in enumerate(rows,1):
        source_check(row)
        dest=folder/'cases'/(row['key']+'.json')
        if dest.exists():
            old_loader(row)  # verify saved baseline/hash without another forward pass
            result=payload(dest)
            if result['identity_hash']!=identity_hash or result['labels']!=row['labels'] or result['baseline_sha256']!=row['baseline']['sha256']:raise ValueError('Resume identity mismatch')
            if 'centered_array' in result and digest(folder/result['centered_array'])!=result['centered_array_sha256']:raise ValueError('Centered array missing/corrupt')
            records.append(result);continue
        start=time.perf_counter();old=old_loader(row);raw=loader(row);pixels_ok(raw);b=transform(raw,'B')
        if old.get('source_crop_sha256') and bhash(raw)!=old['source_crop_sha256']:raise ValueError('Source differs from paired baseline')
        if old.get('transformed_crop_sha256') and bhash(b)!=old['transformed_crop_sha256']:raise ValueError('B differs from paired baseline')
        if row.get('B_bytes_sha256') and bhash(b)!=row['B_bytes_sha256']:raise ValueError('B differs from approved source')
        features=[ink(im) for im in b]
        common={'identity_hash':identity_hash,'plan_sha256':identity['plan_sha256'],'key':row['key'],'cohort':row['cohort'],'puzzle_id':row['puzzle_id'],'labels':row['labels'],
                'metadata':row.get('metadata',{}),'baseline_sha256':row['baseline']['sha256'],'raw_input_sha256':bhash(raw),'B_input_sha256':bhash(b)}
        if experiment=='blank-audit':
            result=dict(common,predictions=old['predictions'],features=features,suspect=[p==0 and f['suspect_ink'] for p,f in zip(old['predictions'],features)],inference_calls=0)
        elif experiment=='center-b':
            changed=[];centering=[];shifted=[]
            for i,im in enumerate(b):
                out,info=center_cell(im);shifted.append(out);centering.append(info)
                if info['applied']:changed.append(i)
            scores=np.array(old['scores']['values'],float)
            if changed:
                if predict is None:predict=factory('center-b')
                new=np.asarray(predict(np.stack([shifted[i] for i in changed])))
                if new.shape!=(len(changed),10) or not np.isfinite(new).all():raise ValueError('Invalid new SVM scores')
                scores[changed]=new
            result=dict(common,predictions=scores.argmax(1).tolist(),scores={'kind':'uncalibrated_class_margin','classes':list(range(10)),'values':scores.tolist()},
                        centering=centering,centered_input_sha256=bhash(np.stack(shifted)),inference_cells=len(changed),unchanged_predictions_reused=81-len(changed))
            array_path=folder/'crops'/(row['key']+'.npy');array_path.parent.mkdir(parents=True,exist_ok=True)
            tmp=array_path.with_suffix('.npy.partial')
            with tmp.open('wb') as f:np.save(f,np.stack(shifted),allow_pickle=False)
            if array_path.exists():
                if digest(array_path)!=digest(tmp):raise ValueError('Unfinished centered array disagrees')
                tmp.unlink()
            else:os.replace(tmp,array_path)
            result.update(centered_array=str(array_path.relative_to(folder)),centered_array_sha256=digest(array_path))
        elif experiment=='easyocr-auto':
            requested=[True]*81
            if scope=='protected':
                cent=dependency('center-b',scope,row,candidate)
                requested=[bool(r) for r in routing(old,cent,features)]
            cells=[]
            for i in range(81):
                cp=folder/'cells'/row['key']/('%02d.json'%i);cell_id=dict(identity_hash=identity_hash,index=i,input_sha256=bhash(raw[i]),requested=requested[i])
                if cp.exists():
                    cell=payload(cp)
                    if any(cell.get(k)!=v for k,v in cell_id.items()):raise ValueError('OCR cell resume mismatch')
                else:
                    cell=dict(cell_id,prediction=None,raw=[],reason='not_requested',seconds=0.)
                    if requested[i]:
                        if predict is None:predict=factory('easyocr-auto')
                        t=time.perf_counter();output=predict(raw[i]);label,reason=legacy.ocr_decision(output)
                        entries=[{'text':str(r[1]),'score':float(r[2])} for r in output]
                        if not all(np.isfinite(e['score']) for e in entries):raise ValueError('Nonfinite OCR score')
                        cell.update(prediction=label,raw=entries,reason=reason,seconds=time.perf_counter()-t)
                    cell=seal(cell);atomic(cp,cell)
                cells.append(cell)
            result=dict(common,predictions=[c['prediction'] for c in cells],raw=[c['raw'] for c in cells],parse_reasons=[c['reason'] for c in cells],
                        queried=requested,cell_seconds=[c['seconds'] for c in cells],cell_payloads=[c['payload_sha256'] for c in cells],input_photometry='raw_A_shared_geometry')
        elif experiment=='cascade-offline':
            cent=dependency('center-b',scope,row,candidate);ocr=dependency('easyocr-auto',scope,row,candidate)
            policies=(candidate,) if scope=='protected' else ('ink-ocr','consensus')
            result=dict(common,policies={p:fuse(old,cent,ocr,features,p) for p in policies},dependency_payloads=[cent['payload_sha256'],ocr['payload_sha256']],inference_calls=0)
        else:raise ValueError(experiment)
        result['compute_seconds']=time.perf_counter()-start;result=seal(result);atomic(dest,result);records.append(result)
        if position%6==0 or position==len(rows):print(f'{experiment} {scope} {position}/{len(rows)}',flush=True)
    return records

def summarize_records(rows,records,experiment,old_loader=baseline):
    old=[old_loader(r)['predictions'] for r in rows];y=np.array([r['labels'] for r in rows]);base=np.array(old)
    report={'baseline':legacy.metric(y,base),'photos_or_cases':len(rows),'puzzle_groups':len({r['puzzle_id'] for r in rows}),'development_only':True,'manual_edits':False}
    def compare(pred):
        p=np.array(pred);ok=(p==y).all(1);previous=(base==y).all(1);fixed=(base!=y)&(p==y);broken=(base==y)&(p!=y)
        real=any(r['cohort']=='real' for r in rows)
        return {'metrics':legacy.metric(y,p),'fixed_cells':int(fixed.sum()),'broken_cells':int(broken.sum()),
                'lost_exact_boards':[r['key'] for r,v in zip(rows,previous&~ok) if v], 'gained_exact_boards':[r['key'] for r,v in zip(rows,~previous&ok) if v],
                'by_case':{r['key']:{'errors':int((a!=b).sum()),'baseline_errors':int((a!=c).sum())} for r,a,b,c in zip(rows,y,p,base)},
                'by_puzzle':{k:{'cases':sum(r['puzzle_id']==k for r in rows),'baseline_exact':sum(bool(v) for r,v in zip(rows,previous) if r['puzzle_id']==k),'candidate_exact':sum(bool(v) for r,v in zip(rows,ok) if r['puzzle_id']==k)} for k in sorted({r['puzzle_id'] for r in rows})},
                'screen_pass':bool((ok.sum()>previous.sum() if real else ok.sum()>=previous.sum()) and not(previous&~ok).any()
                  and ((p!=y).sum()<(base!=y).sum() if real else (p!=y).sum()<=(base!=y).sum()) and not((y==0)&(p!=0)).any()),
                'paired_changes':[{'key':r['key'],'index':int(i),'row':int(i//9+1),'column':int(i%9+1),'true':int(y[j,i]),'old':int(base[j,i]),'new':int(p[j,i])} for j,r in enumerate(rows) for i in np.flatnonzero(p[j]!=base[j])]}
    if experiment=='cascade-offline':
        report['policies']={p:compare([r['policies'][p]['predictions'] for r in records]) for p in records[0]['policies']}
        for p,v in report['policies'].items():
            v['review_cells']=sum(sum(r['policies'][p]['abstain']) for r in records)
            v['exact_boards_without_review']=sum(r['policies'][p]['predictions']==r['labels'] and not any(r['policies'][p]['abstain']) for r in records)
    elif experiment=='blank-audit':
        flags=np.array([r['suspect'] for r in records]);report.update(flagged_false_blanks=int((flags&(y>0)&(base==0)).sum()),false_blank_warnings=int((flags&(y==0)).sum()),false_blanks_total=int(((y>0)&(base==0)).sum()),
          by_cohort={k:{'flags':int(flags[[r['cohort']==k for r in rows]].sum()),'false_warnings':int((flags&(y==0))[[r['cohort']==k for r in rows]].sum())} for k in sorted({r['cohort'] for r in rows})})
    elif experiment=='easyocr-auto' and any(not all(r['queried']) for r in records):report['partial_ocr_only_no_standalone_accuracy']=True
    else:report['candidate']=compare([r['predictions'] for r in records])
    if experiment=='easyocr-auto' and not report.get('partial_ocr_only_no_standalone_accuracy'):
        p=np.array([r['predictions'] for r in records]);report['same_geometry_oracle_NOT_A_CASCADE']={'errors':int((~((base==y)|(p==y))).sum()),'exact_boards':int(((base==y)|(p==y)).all(1).sum())}
    if experiment=='center-b':report['centering_reasons']=dict(Counter(c['reason'] for r in records for c in r['centering']))
    report['by_group']={}
    for field in ('font_id','family','condition','condition_id','severity'):
        for value in sorted({str(r.get('metadata',{}).get(field,'unknown')) for r in rows}):
            idx=[i for i,r in enumerate(rows) if str(r.get('metadata',{}).get(field,'unknown'))==value]
            group={'cases':len(idx),'baseline':legacy.metric(y[idx],base[idx])}
            if experiment=='blank-audit':
                group.update(flagged_false_blanks=int((flags&(y>0)&(base==0))[idx].sum()),false_blank_warnings=int((flags&(y==0))[idx].sum()))
            elif experiment=='cascade-offline':group['policies']={p:legacy.metric(y[idx],np.array([r['policies'][p]['predictions'] for r in records])[idx]) for p in records[0]['policies']}
            elif not report.get('partial_ocr_only_no_standalone_accuracy'):group['candidate']=legacy.metric(y[idx],np.array([r['predictions'] for r in records])[idx])
            report['by_group'][field+'/'+value]=group
    return report

def contacts(rows,records,folder,experiment):
    """Private diagnostic montage from saved crops only; no classifier invocation."""
    if not rows or rows[0]['cohort']!='real':return
    from PIL import Image,ImageDraw
    examples=[];controls=set()
    for row,rec in zip(rows,records):
        old=baseline(row);wrong=[i for i,(a,b) in enumerate(zip(row['labels'],old['predictions'])) if a!=b]
        indices=wrong[:]
        if row['puzzle_id'] not in controls:
            indices+=next(([i] for i in range(81) if row['labels'][i]>0 and old['predictions'][i]==row['labels'][i]),[]);controls.add(row['puzzle_id'])
        if not indices:continue
        raw=load_raw(row);b=transform(raw,'B')
        centered=np.load(folder/rec['centered_array'],allow_pickle=False) if experiment=='center-b' else None
        for i in indices:
            label=f'{row["key"]} r{i//9+1}c{i%9+1} y={row["labels"][i]} S={old["predictions"][i]}'
            if experiment=='cascade-offline':label+=' '+','.join(p+'='+str(x['predictions'][i]) for p,x in rec['policies'].items())
            elif experiment=='easyocr-auto':label+=' OCR='+str(rec['predictions'][i])
            elif experiment=='center-b':label+=' C='+str(rec['predictions'][i])+' '+rec['centering'][i]['reason']
            else:label+=' flag='+str(rec['suspect'][i])
            examples.append((raw[i],b[i] if centered is None else centered[i],label))
    for page in range((len(examples)+11)//12):
        sheet=Image.new('RGB',(1200,840),'white');d=ImageDraw.Draw(sheet)
        d.text((12,5),experiment+' / RAW | B or centered-B / private development examples',fill='black')
        for k,(a,b,label) in enumerate(examples[page*12:page*12+12]):
            x=(k%3)*400;y=30+(k//3)*200
            for j,im in enumerate((a,b)):sheet.paste(Image.fromarray(im).resize((126,126),Image.Resampling.NEAREST).convert('RGB'),(x+j*140,y))
            d.text((x+2,y+130),label[:55]+'\n'+label[55:110],fill='black')
        p=folder/f'contact-{page+1:02}.png';tmp=p.with_suffix('.png.partial');sheet.save(tmp,format='PNG')
        if p.exists():
            if digest(p)!=digest(tmp):raise ValueError('Existing contact differs')
            tmp.unlink()
        else:os.replace(tmp,p)

def worker(experiment,scope,candidate=None):
    plan=checked_plan(scope);rows=[r for r in plan['rows'] if (r['cohort']=='real')==(scope=='real')]
    if scope=='protected' and experiment!='blank-audit':frozen(candidate)
    folder=job_folder(experiment,scope,candidate);identity={'version':VERSION,'plan_sha256':digest(OUT/'plan.json'),'experiment':experiment,'scope':scope,'candidate':candidate}
    atomic(folder/'identity.json',identity)
    records=execute_cases(rows,folder,experiment,identity,scope,candidate)
    completion=seal({'status':'COMPLETE','identity':identity,'cases':len(records),'record_hashes':{r['key']:r['payload_sha256'] for r in records}})
    atomic(folder/'completion.json',completion)
    report=summarize_records(rows,records,experiment);atomic(folder/'report.json',report)
    contacts(rows,records,folder,experiment)
    print(f'COMPLETE ocr-improvement {experiment} {scope} {len(rows)}',flush=True)

def supervise(args):
    from src import svm_memory_benchmark as safety
    import psutil
    if args.scope=='protected' and args.experiment!='blank-audit':
        if not args.candidate:raise ValueError('Protected checks require explicitly frozen candidate')
        if args.experiment in ('easyocr-auto','cascade-offline') and args.candidate=='center-b':raise ValueError('Center-only candidate needs no OCR/cascade')
    OUT.mkdir(parents=True,exist_ok=True);lock=OUT/'active-run.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    child=None;start=time.perf_counter();rss=private=0;minimum=None;maximum_commit=0.;stop=None
    cpu=0.;stamp=time.time_ns();folder=job_folder(args.experiment,args.scope,args.candidate);folder.mkdir(parents=True,exist_ok=True)
    try:
        sample=safety.system_sample();own=psutil.Process().memory_info();reserve=2*1024**3;estimate=(1 if args.experiment=='easyocr-auto' else .5)*1024**3
        if sample['available_bytes']<reserve+estimate or (sample['commit_ratio'] is not None and sample['commit_ratio']>=.85):raise RuntimeError('NOT_STARTED_SAFETY_GATE')
        cap=min(2*1024**3,max(0,sample['available_bytes']-reserve));timeout=CONFIG['limits']['real_seconds' if args.scope=='real' else 'protected_seconds'];gate=safety.Safety(cap,reserve,timeout)
        cmd=[sys.executable,'-B','-u','-m','src.ocr_improvement_experiments','_worker','--experiment',args.experiment,'--scope',args.scope,'--authorized-local-run']
        if args.candidate:cmd+=['--candidate',args.candidate]
        env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
        child=subprocess.Popen(cmd,cwd=ROOT,env=env)
        while child.poll() is None:
            try:
                r,p,missing=safety.process_sample(child.pid);ct=psutil.Process(child.pid).cpu_times();cpu=max(cpu,ct.user+ct.system)
            except psutil.NoSuchProcess:continue
            sample=safety.system_sample();rss=max(rss,r);private=max(private,p);minimum=sample['available_bytes'] if minimum is None else min(minimum,sample['available_bytes']);maximum_commit=max(maximum_commit,sample['commit_ratio'] or 0)
            stop='memory_sampling_incomplete' if missing else gate.reason(time.perf_counter()-start,r,p,sample)
            if stop:safety.terminate_child(child);break
            time.sleep(.2)
        code=child.wait()
        if stop or code:raise RuntimeError('Worker stopped: '+str(stop or code))
    except BaseException as ex:
        stop=stop or repr(ex);raise
    finally:
        if child and child.poll() is None:safety.terminate_child(child)
        atomic(folder/('session-'+str(stamp)+'.json'),{'wall_seconds':time.perf_counter()-start,'sampled_cpu_seconds_lower_bound':cpu,'peak_tree_RSS':rss,'peak_tree_private':private,'min_free_bytes':minimum,'max_commit_ratio':maximum_commit,'stop_reason':stop,'return_code':None if child is None else child.returncode,'sample_interval':.2})
        if lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','_worker','freeze','clear-lock']);p.add_argument('--experiment',choices=EXPERIMENTS);p.add_argument('--scope',choices=['real','protected'],default='real');p.add_argument('--candidate',choices=CANDIDATES);p.add_argument('--authorized-local-run',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='freeze':
        if not a.candidate:p.error('--candidate required')
        checked_plan();f=job_folder('center-b' if a.candidate=='center-b' else 'cascade-offline','real')
        report=read(f/'report.json');result=report['candidate'] if a.candidate=='center-b' else report['policies'][a.candidate]
        if not result['screen_pass']:raise ValueError('Candidate has not passed real no-regression screen; do not start expensive protection')
        payload(f/'completion.json')
        atomic(OUT/'protected-candidate.json',seal({'candidate':a.candidate,'plan_sha256':digest(OUT/'plan.json'),'real_report_sha256':digest(f/'report.json'),'scope':'protected check candidate, not final model'}));print('FROZEN protected candidate',a.candidate)
    elif a.action=='clear-lock':
        import psutil
        lock=OUT/'active-run.lock'
        if lock.exists():
            if psutil.pid_exists(int(lock.read_text())):raise ValueError('Recorded supervisor PID still exists; refuse unlock')
            lock.unlink()
        print('LOCK_CLEAR')
    elif not a.authorized_local_run or not a.experiment:p.error('Owner-local run requires experiment and --authorized-local-run')
    elif a.scope=='real' and a.candidate:p.error('--candidate is only for frozen protected checks')
    elif a.action=='_worker':worker(a.experiment,a.scope,a.candidate)
    else:supervise(a)

if __name__=='__main__':main()
