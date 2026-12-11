"""Frozen Stage 5D evaluation preparation/runner; no training and no Test access."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
from src.recognition_crops import rectify_gray42

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/synthetic/stage5d2-diagnostic-v1'
REAL=ROOT/'artifacts/stage5d-real-reference-v1'
OUT=ROOT/'artifacts/stage5d-evaluation-v1'
FREEZE=ROOT/'metadata/manifests/stage5d-real-freeze-v1.json'
PANEL=ROOT/'metadata/manifests/stage5d-easyocr-panel.csv'
PINS={'synthetic':'c64d3d653bc26201d2c6a59258c9a791fddb3f872467b469337e3b57203e2419','panel':'fdc6e303e9717c06ce0e55f5f48e819ef96888eee0026ca780d7115de325ba4e','freeze':'e9d4d52652c7ec8a02154cb2fe8c0bf80b75eea606a6f57b96819a9f1750dbfa'}
MODELS={'svm':('svm-C1.0.joblib','90df9a6eb3b65c1a057df961e4a7706f655f35657f6940d528c748a2efc9464b'),'cnn001':('cnn-lr0.001.best.pt','51704bfd0f47b8bedebfe48f583df1150763adb7ba82d5a8dea3e517dd4f07c4'),'cnn002':('cnn-lr0.002.best.pt','110f35f9b0e7ccd2ed16e64ec3bb44a0d779f645ee93ea0463f5422adb3f8cee')}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial');tmp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,path)
def payload_hash(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def check(path,digest):
    if sha(path)!=digest:raise ValueError('Hash mismatch: '+str(path))
def verify_freeze():
    check(FREEZE,PINS['freeze']);f=read(FREEZE)
    if f['status']!='OWNER_APPROVED_FROZEN':raise ValueError('Unapproved real references')
    for rel,digest in f['files_sha256'].items():check(ROOT/rel,digest)
    return f

def inventory():
    verify_freeze();mp=DATA/'dataset-manifest.jsonl';check(mp,PINS['synthetic']);check(PANEL,PINS['panel'])
    with PANEL.open(newline='',encoding='utf-8-sig') as stream:panel=list(csv.DictReader(stream))
    ids={r['case_id'] for r in panel}
    if len(ids)!=252:raise ValueError('Panel identity count')
    result=[]
    for r in map(json.loads,mp.read_text().splitlines()):
        ap=DATA/r['annotation_path'];check(ap,r['annotation_sha256']);a=read(ap)
        if a.get('split')!='development':raise ValueError('Only diagnostic development allowed')
        result.append({**r,'domain':'synthetic','annotation_absolute':str(ap),'annotation_sha256':r['annotation_sha256'],'panel':r['case_id'] in ids})
    for ap in sorted((REAL/'annotations').glob('*.json')):
        a=read(ap)
        if a.get('role')!='development':raise ValueError('Real role')
        slot=a['slot'];group,condition=slot.split('_',1)
        result.append({'case_id':a['fixed_panel_case_id'],'puzzle_id':a['puzzle_id'],'font_id':next(r['font_id'] for r in panel if r['case_id']==a['fixed_panel_case_id']),'condition_id':group+'-'+condition,'family':'real-photo','severity':condition,'parameters':{'capture_condition':condition,'calibrated_severity':False},'domain':'real','slot':slot,'annotation_absolute':str(ap),'annotation_sha256':sha(ap),'panel':a['fixed_panel_case_id'] in ids})
    if len(result)!=702 or len({r['case_id'] for r in result})!=702:raise ValueError('Case membership')
    if Counter(r['domain'] for r in result)!=Counter(synthetic=684,real=18):raise ValueError('Domain counts')
    if sum(r['panel'] for r in result)!=252:raise ValueError('Incomplete panel')
    sets={d:{r['puzzle_id'] for r in result if r['domain']==d} for d in ('synthetic','real')}
    if len(sets['synthetic'])!=60 or len(sets['real'])!=6 or sets['synthetic']&sets['real']:raise ValueError('Puzzle grouping/leakage')
    return sorted(result,key=lambda r:r['case_id'])

def load_case(r):
    ap=Path(r['annotation_absolute']);check(ap,r['annotation_sha256']);a=read(ap)
    if r['domain']=='real':
        x=[]
        for c in a['cells']:
            cp=ROOT/c['crop_path'];check(cp,c['crop_sha256']);x.append(np.asarray(Image.open(cp)))
        y=np.array(list(map(int,a['puzzle_transcribed'])),dtype=np.uint8)
    else:
        y=np.array(list(map(int,a['puzzle'])),dtype=np.uint8)
        if r.get('extraction_failure'):raise ValueError('Recorded extraction failure; do not silently drop: '+r['case_id'])
        if 'crops_path' in r:
            cp=DATA/r['crops_path'];check(cp,r['crops_sha256']);x=np.load(cp,allow_pickle=False)
        else:
            ip=DATA/r['image_path'];check(ip,r['image_sha256']);gray=np.asarray(Image.open(ip).convert('L'))
            cells=a['geometry']['cells']
            if len(cells)!=81 or a['renderer']['crop_policy']['version']!='inner-cell-crop-v2':raise ValueError('Crop schema')
            x=[]
            for i,c in enumerate(cells):
                if (c['row'],c['column'],c['label'])!=(i//9+1,i%9+1,int(y[i])):raise ValueError('Label/order mismatch')
                x.append(rectify_gray42(gray,np.array(c['inner_crop_quad_final_px'])))
    x=np.asarray(x)
    if x.shape!=(81,42,42) or x.dtype!=np.uint8 or y.shape!=(81,):raise ValueError('Crop shape/type')
    return x,y

def metric(y,p):
    y=np.asarray(y).reshape(-1);p=np.asarray(p).reshape(-1)
    if y.size!=p.size or y.size%81 or np.any((y<0)|(y>9)) or np.any((p<-1)|(p>9)):raise ValueError('Metric input')
    per={}
    for k in range(10):
        tp=int(((y==k)&(p==k)).sum());fn=int(((y==k)&(p!=k)).sum());fp=int(((y!=k)&(p==k)).sum())
        per[str(k)]={'support':tp+fn,'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else None,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}
    present=[v['recall'] for v in per.values() if v['recall'] is not None]
    return {'cells':len(y),'boards':len(y)//81,'cell_accuracy':float((y==p).mean()),'board_exact':float((y.reshape(-1,81)==p.reshape(-1,81)).all(1).mean()),'macro_f1_fixed_10':sum(v['f1'] for v in per.values())/10,'balanced_accuracy_present_true_classes':sum(present)/len(present),'per_class':per,'invalid_predictions':int((p==-1).sum()),'blank_to_digit':int(((y==0)&(p>0)).sum()),'digit_to_blank':int(((y>0)&(p==0)).sum()),'digit_to_wrong_digit':int(((y>0)&(p>0)&(y!=p)).sum()),'invalid_on_blank':int(((y==0)&(p==-1)).sum()),'invalid_on_digit':int(((y>0)&(p==-1)).sum())}

def ocr_decision(output):
    strings=[str(r[1]).strip() for r in output if str(r[1]).strip()]
    if not strings:return 0,'blank_no_nonempty_text'
    if len(strings)!=1:return -1,'rejected_multiple_nonempty_tokens'
    if len(strings[0])!=1:return -1,'rejected_not_single_character'
    if strings[0] not in '123456789':return -1,'rejected_outside_digit_allowlist'
    return int(strings[0]),'accepted_single_digit'

def parse_ocr(output):
    return ocr_decision(output)[0]

def prepare():
    rows=inventory()
    for name,(filename,digest) in MODELS.items():check(ROOT/'artifacts/stage5c'/filename,digest)
    weights=ROOT/'artifacts/stage5b/easyocr-weights/english_g2.pth'
    plan={'schema_version':1,'protocol':'stage5d-frozen-model-evaluation-v1','pins':PINS,'models':MODELS,'cases':[{k:v for k,v in r.items() if k!='annotation_absolute'} for r in rows],'easyocr_weight_sha256':sha(weights),'threads':2,'training':False,'test_access':False,'confidence_policy':'CNN softmax uncalibrated; SVM margins not probabilities; OCR raw text/scores retained, empty is not calibrated blank confidence'}
    path=OUT/'evaluation-plan.json'
    if path.exists() and read(path)!=json.loads(json.dumps(plan)):raise ValueError('Existing evaluation plan differs')
    atomic(path,plan)
    # Bounded extraction-only feasibility probe: no model loading/inference.
    chosen=[]
    for family in ('clean','board-corner','crop-translation','shadow','blur','contrast','jpeg','real-photo'):
        chosen.append(next(r for r in rows if r['family']==family))
    times=[]
    import psutil
    process=psutil.Process();peak=process.memory_info().rss
    for r in chosen:
        start=time.perf_counter();x,y=load_case(r);times.append({'case_id':r['case_id'],'family':r['family'],'seconds':time.perf_counter()-start});peak=max(peak,process.memory_info().rss)
    atomic(OUT/'preparation.json',{'status':'PREPARATION_PASS_NO_MODEL_EXECUTION','plan_sha256':sha(path),'cases':702,'synthetic':684,'real':18,'panel':252,'cells_per_main_model':56862,'ocr_cells':20412,'extraction_probe':times,'sampled_rss_bytes':peak,'rss_note':'after-board samples, not transient peak','models_run':False})
    print(json.dumps(read(OUT/'preparation.json'),indent=2))

def make_predictor(model):
    import torch
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if model=='svm':
        import joblib
        from src.benchmark_recognition import hog_features
        filename,digest=MODELS[model];path=ROOT/'artifacts/stage5c'/filename;check(path,digest);m=joblib.load(path)
        def predict(x):
            start=time.perf_counter();features=hog_features(x);feature_seconds=time.perf_counter()-start;scores=m.decision_function(features);return m.classes_[scores.argmax(1)].astype(int).tolist(),{'kind':'uncalibrated_class_margin','classes':m.classes_.tolist(),'values':scores.tolist(),'hog_seconds':feature_seconds}
        return predict
    if model.startswith('cnn'):
        from src.benchmark_recognition import make_cnn
        filename,digest=MODELS[model];path=ROOT/'artifacts/stage5c'/filename;check(path,digest);m=make_cnn();state=torch.load(path,weights_only=True,map_location='cpu');m.load_state_dict(state['model']);m.eval()
        def predict(x):
            with torch.inference_mode():prob=m(torch.from_numpy(x.astype(np.float32)[:,None]/255)).softmax(1).numpy()
            return prob.argmax(1).tolist(),{'kind':'uncalibrated_softmax','values':prob.tolist()}
        return predict
    import easyocr
    m=easyocr.Reader(['en'],gpu=False,detector=False,model_storage_directory=str(ROOT/'artifacts/stage5b/easyocr-weights'),download_enabled=False,verbose=False)
    def predict(x):
        labels=[];raw=[];decisions=[]
        for crop in x:
            output=m.recognize(crop,horizontal_list=[[0,42,0,42]],free_list=[],allowlist='123456789',decoder='greedy',batch_size=1,workers=0,detail=1,paragraph=False)
            label,reason=ocr_decision(output);labels.append(label);decisions.append(reason);raw.append([{'text':str(r[1]),'score':float(r[2])} for r in output])
        return labels,{'kind':'ocr_raw_text_and_scores','values':raw,'parse_decisions':decisions}
    return predict

def _evaluate(model):
    import psutil
    from threadpoolctl import threadpool_limits
    if not (OUT/'preparation.json').exists():raise ValueError('Run preparation first')
    prep=read(OUT/'preparation.json');check(OUT/'evaluation-plan.json',prep['plan_sha256']);rows=inventory()
    if model=='easyocr':rows=[r for r in rows if r['panel']]
    plan=read(OUT/'evaluation-plan.json');check(ROOT/'artifacts/stage5b/easyocr-weights/english_g2.pth',plan['easyocr_weight_sha256'])
    versions={n:importlib.metadata.version(n) for n in ('numpy','pillow','torch','scikit-learn','scikit-image','easyocr')}
    run=OUT/model;run.mkdir(exist_ok=True);identity={'plan_sha256':prep['plan_sha256'],'model':model,'versions':versions,'threads':2}
    marker=run/'identity.json'
    if marker.exists() and read(marker)!=identity:raise ValueError('Resume environment/run mismatch')
    atomic(marker,identity)
    start=time.perf_counter();predict=make_predictor(model);load_seconds=time.perf_counter()-start
    process=psutil.Process();peak=process.memory_info().rss
    # Same fixed first two boards as warmups; not timed/scored, never fitting.
    with threadpool_limits(limits=2):
        for r in [r for r in rows if r['panel']][:2]:predict(load_case(r)[0])
        for i,r in enumerate(rows):
            dest=run/(r['case_id']+'.json')
            if dest.exists():
                old=read(dest)
                digest=old.pop('payload_sha256',None)
                if payload_hash(old)!=digest:raise ValueError('Corrupt saved prediction record')
                if old['identity']!=identity or old['annotation_sha256']!=r['annotation_sha256'] or len(old['predictions'])!=81:raise ValueError('Resume case mismatch')
                continue
            t=time.perf_counter();x,y=load_case(r);extract=time.perf_counter()-t;t=time.perf_counter();pred,scores=predict(x);recognize=time.perf_counter()-t
            record={'identity':identity,'case_id':r['case_id'],'annotation_sha256':r['annotation_sha256'],'metadata':{k:r[k] for k in ('domain','puzzle_id','font_id','family','severity','condition_id')},'labels':y.tolist(),'predictions':pred,'scores':scores,'extraction_seconds':extract,'recognition_seconds':recognize,'parameters':r['parameters']}
            record['payload_sha256']=payload_hash(record);atomic(dest,record)
            peak=max(peak,process.memory_info().rss)
            if (i+1)%12==0 or i+1==len(rows):print(f'{model}: {i+1}/{len(rows)} boards',flush=True)
    atomic(run/'completion.json',{'status':'COMPLETE','expected_cases':len(rows),'identity':identity,'load_seconds_this_session':load_seconds,'sampled_after_board_rss_bytes':peak,'case_hashes':{r['case_id']:sha(run/(r['case_id']+'.json')) for r in rows}})
    print('COMPLETE',model,len(rows))

def evaluate(model):
    """Log each local session, including interruption, without changing prediction rules."""
    import psutil
    import threading
    folder=OUT/model;folder.mkdir(parents=True,exist_ok=True)
    process=psutil.Process();cpu0=process.cpu_times();start=time.perf_counter()
    stop=threading.Event();samples=[]
    def sample():
        while not stop.is_set():
            try:samples.append(process.memory_info().rss)
            except psutil.Error:pass
            stop.wait(.1)
    worker=threading.Thread(target=sample,daemon=True);worker.start();status='FAILED';error=None
    try:
        _evaluate(model);status='COMPLETE'
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc);raise
    finally:
        stop.set();worker.join();cpu1=process.cpu_times()
        atomic(folder/('resources-session-'+str(time.time_ns())+'.json'),{'status':status,'error':error,'wall_seconds':time.perf_counter()-start,'cpu_seconds':cpu1.user+cpu1.system-cpu0.user-cpu0.system,'sampled_peak_process_rss_bytes':max(samples) if samples else None,'sampling_seconds':.1,'rss_scope':'current evaluation process; OS/external programs excluded','resume_note':'Each invocation has its own resource record; sum session CPU/wall for total work, avoid treating resumed session time as full run.'})

def summarize():
    """Read completed runs; no model loading. Keep domains and common panels separate."""
    import itertools
    all_results={};report={}
    for name in ('svm','cnn001','cnn002','easyocr'):
        folder=OUT/name
        if not (folder/'completion.json').exists():continue
        complete=read(folder/'completion.json');records=[]
        for case_id,digest in complete['case_hashes'].items():
            path=folder/(case_id+'.json');check(path,digest);records.append(read(path))
        all_results[name]={r['case_id']:r for r in records};groups={}
        for domain in ('synthetic','real'):
            domain_rows=[r for r in records if r['metadata']['domain']==domain]
            for field in (None,'font_id','family','severity','condition_id'):
                values=[None] if field is None else sorted({r['metadata'][field] for r in domain_rows})
                for value in values:
                    group=domain_rows if field is None else [r for r in domain_rows if r['metadata'][field]==value]
                    if not group:continue
                    key=domain+('/all' if field is None else '/'+field+'/'+value)
                    result=metric([r['labels'] for r in group],[r['predictions'] for r in group])
                    result['puzzle_clusters']=len({r['metadata']['puzzle_id'] for r in group})
                    result['recognition_median_p95_ms']=(np.quantile([r['recognition_seconds'] for r in group],[.5,.95])*1000).tolist()
                    result['extraction_median_p95_ms']=(np.quantile([r['extraction_seconds'] for r in group],[.5,.95])*1000).tolist()
                    groups[key]=result
        confidence={'correct':[],'incorrect':[]}
        for r in records:
            kind=r['scores']['kind'];values=r['scores']['values']
            for i,(y,p) in enumerate(zip(r['labels'],r['predictions'])):
                if kind=='uncalibrated_softmax':score=float(max(values[i]))
                elif kind=='uncalibrated_class_margin':
                    ordered=sorted(values[i]);score=float(ordered[-1]-ordered[-2])
                else:
                    entries=values[i]
                    if len(entries)!=1 or not entries[0]['text'].strip():continue
                    score=float(entries[0]['score'])
                confidence['correct' if y==p else 'incorrect'].append(score)
        confidence={k:{'count':len(v),'min_median_p90_max':np.quantile(v,[0,.5,.9,1]).tolist() if v else None} for k,v in confidence.items()}
        errors=[]
        for r in records:
            for i,(y,p) in enumerate(zip(r['labels'],r['predictions'])):
                if y!=p:errors.append({'case_id':r['case_id'],'row':i//9+1,'column':i%9+1,'true':y,'prediction':p,'metadata':r['metadata']})
        atomic(OUT/(name+'-error-index.json'),errors)
        if errors:
            from PIL import ImageDraw
            lookup={r['case_id']:r for r in inventory()};sheet=Image.new('RGB',(720,480),'white');draw=ImageDraw.Draw(sheet);cached={}
            for j,error in enumerate(sorted(errors,key=lambda e:(e['case_id'],e['row'],e['column']))[:24]):
                case=error['case_id']
                if case not in cached:cached[case]=load_case(lookup[case])[0]
                i=(error['row']-1)*9+error['column']-1;crop=Image.fromarray(cached[case][i]).resize((84,84),Image.Resampling.NEAREST).convert('RGB');x=(j%6)*120;y=(j//6)*120
                sheet.paste(crop,(x,y));draw.text((x,y+85),f"r{error['row']}c{error['column']} {error['true']}->{error['prediction']}",fill='black');draw.text((x,y+100),case[:12],fill='black')
            sheet.save(OUT/(name+'-error-examples.png'))
        report[name]={'groups':groups,'confidence_correct_vs_incorrect':confidence,'errors':len(errors),'note':'Scores are development evidence; uncalibrated confidence. No final Test.'}
    pairs={}
    for left,right in itertools.combinations(all_results,2):
        common=sorted(set(all_results[left])&set(all_results[right]))
        for domain in ('synthetic','real'):
            ids=[k for k in common if all_results[left][k]['metadata']['domain']==domain]
            if not ids:continue
            a=np.array([all_results[left][k]['predictions'] for k in ids]);b=np.array([all_results[right][k]['predictions'] for k in ids]);y=np.array([all_results[left][k]['labels'] for k in ids])
            ea=(a!=y);eb=(b!=y)
            pair={'common_boards':len(ids),'left_only_wrong_cells':int((ea&~eb).sum()),'right_only_wrong_cells':int((eb&~ea).sum()),'both_wrong_cells':int((ea&eb).sum()),'both_wrong_boards':int((ea.any(1)&eb.any(1)).sum()),'left_board_accuracy':float((~ea.any(1)).mean()),'right_board_accuracy':float((~eb.any(1)).mean())}
            # Resample whole puzzle clusters, preserving every repeated font/condition/photo.
            groups={}
            for i,k in enumerate(ids):groups.setdefault(all_results[left][k]['metadata']['puzzle_id'],[]).append(i)
            keys=sorted(groups);diff=(~ea.any(1)).astype(float)-(~eb.any(1)).astype(float)
            sums=np.array([diff[groups[k]].sum() for k in keys]);counts=np.array([len(groups[k]) for k in keys]);rng=np.random.Generator(np.random.PCG64(20261125));draw=rng.integers(0,len(keys),(2000,len(keys)));boot=sums[draw].sum(1)/counts[draw].sum(1)
            pair['matched_left_recognition_median_p95_ms']=(np.quantile([all_results[left][k]['recognition_seconds'] for k in ids],[.5,.95])*1000).tolist()
            pair['matched_right_recognition_median_p95_ms']=(np.quantile([all_results[right][k]['recognition_seconds'] for k in ids],[.5,.95])*1000).tolist()
            pair['paired_puzzle_bootstrap_difference_95_percentile']=np.quantile(boot,[.025,.975]).tolist();pair['clusters']=len(keys);pair['bootstrap_replicates']=2000
            pair['caution']='Descriptive CI; six real clusters are too few for precise inference; ceiling can give degenerate empirical CI. Oracle error overlap is not an implemented ensemble.'
            pairs[left+'__'+right+'/'+domain]=pair
    atomic(OUT/'comparison-summary.json',{'models':report,'paired_comparisons':pairs})
    print('Saved comparison-summary.json; no inference performed')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','run','summarize']);parser.add_argument('--model',choices=['svm','cnn001','cnn002','easyocr']);parser.add_argument('--authorized-local-run',action='store_true');args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='summarize':summarize()
    elif not args.authorized_local_run or not args.model:parser.error('Local evaluation requires explicit owner authorization and --model')
    else:evaluate(args.model)
if __name__=='__main__':main()
