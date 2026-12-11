"""Independent recovery candidate. Saved-only replay; explicitly owner-run new inference."""
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, os, subprocess, sys, time
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image,ImageDraw
from src import versioned_json as j
from src import ocr_improvement_experiments as e, ink_ocr_candidate as c
from src import screen_noise_experiment as screen
from src import recovery_fusion as fusion,recovery_geometry as geom
from src import grid_detection as grid
from src.final_evaluation_metrics import recognition_metrics

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/recognition-recovery-candidate-v1'
def plan_path():
    for name in ('candidate-revision3.json','candidate-revision2.json','candidate.json'):
        if (OUT/name).exists():return OUT/name
    return OUT/'candidate.json'
CONFIG={'version':'recognition-recovery-candidate-v1','group':fusion.CONFIG,'geometry':geom.CONFIG,
 'hybrid':{'svm':'Gaussian3x3/sigma0.6/REFLECT_101 then B','ocr':'raw42 unchanged','pixel_features':'original B',
           'first_policy':'frozen sequential','group_combination':'only after hybrid sequential passes real screening'},
 'limits':{'cap_bytes':2*1024**3,'reserve_bytes':2*1024**3,'preflight_free_bytes':3*1024**3,'commit_ratio':.85,
           'threads':2,'geometry_seconds':900,'hybrid_svm_seconds':900,'hybrid_ocr_seconds':900},
 'geometry_screen':{'real_original':18,'blur_sigma':1.2,'shadow_left_factor':.55,'negative_fixtures':18},
 'no_test_inputs':True,'not_product':True,'no_training':True}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def safe_path(value):
    p=(ROOT/value).resolve()
    if not p.is_relative_to(ROOT) or any(t.lower() in ('test','v2_test','stage8-final-v1') for t in p.parts):raise ValueError('Forbidden candidate source')
    return p
def assert_branch():
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()!='experiment/ocr-improvement':raise ValueError('Wrong branch')
def prepare():
    assert_branch()
    from src.recognition_runtime import verify_freeze
    verify_freeze();old=e.checked_plan('real')
    files=['src/recovery_experiments.py','src/recovery_fusion.py','src/recovery_geometry.py',
      'artifacts/ocr-improvement-v1/plan.json','artifacts/ink-ocr-candidate-v1/candidate.json',
      'artifacts/screen-noise-v1/plan.json','metadata/manifests/recognition-ink-ocr-v1.json',
      'artifacts/ocr-improvement-v1/easyocr-auto/real/completion.json',
      'artifacts/ocr-improvement-v1/cascade-offline/real/completion.json',
      'artifacts/ink-ocr-candidate-v1/protected/completion.json','tests/test_recovery_candidate.py','tests/test_recovery_runners.py']
    pins={p:sha(ROOT/p) for p in files}
    real=[r for r in old['rows'] if r['cohort']=='real']
    annotations=[]
    for r in real:
        ap=e.legacy.REAL/'annotations'/(r['key']+'.json');ref=e.read(ap)
        gp=ROOT/'artifacts/stage6-1-development-v1'/r['key']/'result.json'
        for p in [ap,ROOT/ref['original_path'],gp]:pins[str(p.relative_to(ROOT)).replace('\\','/')]=sha(p)
        annotations.append({'key':r['key'],'annotation':str(ap.relative_to(ROOT)),
           'image':ref['original_path'],'image_sha256':ref['original_sha256'],'saved_primary':str(gp.relative_to(ROOT))})
    for key in screen.CASES:
        folder=screen.source(key)
        for p in [folder/'snapshot.json',ROOT/'artifacts/screen-noise-v1/runs'/key/'gaussian/base.json']:
            pins[str(p.relative_to(ROOT)).replace('\\','/')]=sha(p)
    evidence={str(p.relative_to(ROOT)):sha(p) for p in (OUT/'group-screen/report.json',OUT/'group-protected/report.json') if p.exists()}
    j.write(OUT/'candidate-revision3.json',{'config':CONFIG,'pins':pins,'geometry_real':annotations,'manifest_revision':3,
       'revision_note':'Supervisor diagnostics/exception/worker-output capture and no-worker preflight; preserve revision1/2 and all evidence. Scientific algorithms and safety limits unchanged.',
       'prior_saved_group_evidence':evidence,
       'selection':'development/Validation only; observed final Test excluded from this runner',
       'new_real_split':{'N01':'development','N02':'development','N03':'sealed-evaluation','N04':'sealed-evaluation','N05':'sealed-evaluation','N06':'sealed-evaluation'},
       'scope':'Candidate research only. No product import or replacement. Owner executes new inference.'})
    print('PREPARED recovery candidate NO_INFERENCE')
def checked():
    assert_branch();p=j.read(plan_path())
    if p['config']!=CONFIG:raise ValueError('Candidate configuration changed; use a new version')
    for name,h in p['pins'].items():
        if sha(safe_path(name))!=h:raise ValueError('Pinned source changed: '+name)
    for name,h in p.get('prior_saved_group_evidence',{}).items():
        if sha(safe_path(name))!=h:raise ValueError('Saved group evidence changed')
    from src.recognition_runtime import verify_freeze
    verify_freeze();return p

def old_rows():return e.read(e.OUT/'plan.json')['rows']
@lru_cache(maxsize=1)
def lineage():
    prior=e.payload(c.OUT/'candidate.json')
    return {'pins':{k.replace('\\','/'):v for k,v in prior['pins'].items()},
      'rows':{r['key']:r for r in prior['rows']},
      'real_ocr':e.payload(e.OUT/'easyocr-auto/real/completion.json'),
      'real_fusion':e.payload(e.OUT/'cascade-offline/real/completion.json'),
      'protected':e.payload(c.OUT/'protected/completion.json')}
@lru_cache(maxsize=4)
def accepted_candidate_sha(path):
    # This immutable artifact is independently pinned at checked() process entry.
    return sha(path)
def raw_case(row):
    if row['cohort']=='monitor':return screen.load_saved(row['key'])[1]
    return e.load_raw(row)
def all_screen_rows():
    rows=[r for r in old_rows() if r['cohort']=='real']
    for key in screen.CASES:
        _,_,y=screen.load_saved(key);rows.append({'key':key,'cohort':'monitor','labels':y,'puzzle_id':key})
    return rows
def base_and_features(row):
    if row['cohort']=='monitor':
        r,raw,_=screen.load_saved(row['key']);base={'predictions':[x['baseline_prediction'] for x in r['cells']],
            'scores':{'values':[x['scores']['values'] for x in r['cells']]}}
        features=[e.ink(im) for im in e.transform(raw,'B')]
        previous=c.fuse(base,features,{'predictions':[x['ocr']['prediction'] if x.get('ocr') else None for x in r['cells']]})
        return base,features,previous
    base=e.baseline(row);blank=e.load_result('blank-audit','real' if row['cohort']=='real' else 'protected',row)
    rel=lineage()['rows'][row['key']]['blank_path'].replace('\\','/')
    if sha(ROOT/rel)!=lineage()['pins'][rel]:raise ValueError('Blank evidence differs from accepted candidate')
    if row['labels']!=blank['labels']:raise ValueError('Blank labels differ')
    if row['cohort']=='real':previous=e.load_result('cascade-offline','real',row)['policies']['ink-ocr']
    else:previous=e.payload(c.OUT/'protected/cases'/(row['key']+'.json'))['policy']
    return base,blank['features'],previous

def validate_ocr(v):
    prediction,reason=e.legacy.ocr_decision([(None,x['text'],x['score']) for x in v['raw']])
    if prediction!=v['prediction'] or reason!=v['reason']:raise ValueError('Cached OCR parser mismatch')
    return {k:v[k] for k in ('prediction','reason','raw')}
def cache_cells(row,raw=None):
    """Only exact raw42 cache; no filtered/manual-crop/Stage8 cache is admitted."""
    result={}
    if row['cohort']=='monitor':
        response,x,_=screen.load_saved(row['key'])
        if raw is not None and array_sha(raw)!=array_sha(x):raise ValueError('Monitor raw mismatch')
        for i,cell in enumerate(response['cells']):
            if cell.get('ocr'):result[i]=dict(validate_ocr(cell['ocr']),input_sha256=array_sha(x[i]),source='verified_raw_cache')
    elif row['cohort']=='real':
        rec=e.load_result('easyocr-auto','real',row)
        if rec['payload_sha256']!=lineage()['real_ocr']['record_hashes'][row['key']]:raise ValueError('Real OCR completion mismatch')
        if rec['raw_input_sha256']!=lineage()['rows'][row['key']]['raw_sha256']:raise ValueError('Real OCR input lineage mismatch')
        if raw is not None and array_sha(raw)!=rec['raw_input_sha256']:raise ValueError('Real raw mismatch')
        for i,h in enumerate(rec['cell_payloads']):
            p=e.OUT/'easyocr-auto/real/cells'/row['key']/('%02d.json'%i);v=e.payload(p)
            if v['payload_sha256']!=h or v['identity_hash']!=rec['identity_hash'] or v['index']!=i:raise ValueError('Cache parent mismatch')
            if v['requested']:
                if raw is not None and v['input_sha256']!=array_sha(raw[i]):raise ValueError('Cache pixel mismatch')
                result[i]=dict(validate_ocr(v),input_sha256=v['input_sha256'],source='verified_raw_cache')
    else:
        rec=e.payload(c.OUT/'protected/cases'/(row['key']+'.json'))
        if rec['payload_sha256']!=lineage()['protected']['records'][row['key']]:raise ValueError('Protected completion mismatch')
        if rec['raw_sha256']!=lineage()['rows'][row['key']]['raw_sha256']:raise ValueError('Protected pixel lineage mismatch')
        if rec['candidate_sha256']!=accepted_candidate_sha(c.OUT/'candidate.json') or rec['baseline_sha256']!=row['baseline']['sha256']:raise ValueError('Protected parent identity mismatch')
        for rel,h in rec['cell_files'].items():
            p=c.OUT/'protected'/Path(rel);v=e.payload(p)
            if sha(p)!=h:raise ValueError('Protected OCR hash mismatch')
            i=int(p.stem)
            if v['identity']['candidate_sha256']!=accepted_candidate_sha(c.OUT/'candidate.json'):raise ValueError('OCR model/config lineage mismatch')
            result[i]=dict(validate_ocr(v),input_sha256=v['identity']['input_sha256'],source='verified_raw_cache')
    return result

def comparison(rows,results):
    y=np.array([r['labels'] for r in rows]);old=np.array([r['previous']['predictions'] for r in results]);p=np.array([r['policy']['predictions'] for r in results]);flags=np.array([r['policy']['abstain'] for r in results]);of=np.array([r['previous']['abstain'] for r in results])
    corrected=int(((old!=y)&(p==y)).sum());new=int(((old==y)&(p!=y)).sum());newblank=int(((y==0)&(old==0)&(p!=0)).sum())
    oldexact=np.all(old==y,1);exact=np.all(p==y,1);lost=int((oldexact&~exact).sum());gain=int((~oldexact&exact).sum())
    m=recognition_metrics(y,p,flags);om=recognition_metrics(y,old,of)
    return {'images':len(rows),'groups':len({r['puzzle_id'] for r in rows}),'baseline':om,'candidate':m,
      'baseline_exact':int(oldexact.sum()),'candidate_exact':int(exact.sum()),'corrected_errors':corrected,'new_errors':new,
      'new_blank_errors':newblank,'lost_exact_boards':lost,'gained_exact_boards':gain,
      'pass':lost==0 and m['errors']<=om['errors'] and m['unflagged_errors']<=om['unflagged_errors'] and newblank==0,
      'warning':'Review/abstain growth is not accuracy improvement; no human correction counted.'}

def offline():
    import psutil
    plan=checked()
    if plan.get('prior_saved_group_evidence') and (OUT/'group-screen/report.json').exists() and (OUT/'group-protected/report.json').exists():
        print('COMPLETE recovery group-offline VERIFIED_SAVED_RESULTS_REUSED');return
    start=time.perf_counter();process=psutil.Process();samples=[]
    def sample():
        m=process.memory_info();samples.append({'seconds':time.perf_counter()-start,'rss':m.rss,'private':getattr(m,'private',m.rss)})
    rows=all_screen_rows();results=[];rng=np.random.default_rng(20261210)
    for row in rows:
        base,features,previous=base_and_features(row);cache=cache_cells(row);rr=c.route(base,features)
        if any(rs and i not in cache for i,rs in enumerate(rr)):raise ValueError('Missing OCR evidence; offline cannot infer')
        op={'predictions':[cache[i]['prediction'] if i in cache else None for i in range(81)]}
        policy=fusion.group_fuse(base,features,op)
        for order in [list(reversed(range(81)))]+[rng.permutation(81).tolist() for _ in range(10)]:
            if fusion.group_fuse(base,features,op,order)!=policy:raise AssertionError('Permutation dependence')
        rec={'key':row['key'],'input_baseline_sha256':j.digest(base),'policy':policy,'previous':previous,'permutation_checks':12,'inference_calls':0}
        j.write(OUT/'group-screen/cases'/(row['key']+'.json'),rec);results.append(rec)
        sample()
    reports={co:comparison([r for r in rows if r['cohort']==co],[x for r,x in zip(rows,results) if r['cohort']==co]) for co in ('real','monitor')}
    j.write(OUT/'group-screen/report.json',reports)
    # Do not expand a candidate that fails the original real-development safety screen.
    if reports['real']['pass']:
        protected=[r for r in old_rows() if r['cohort']!='real'];records=[]
        for n,row in enumerate(protected):
            dest=OUT/'group-protected/cases'/(row['key']+'.json')
            base,features,previous=base_and_features(row);cache=cache_cells(row);rr=c.route(base,features)
            if any(rs and i not in cache for i,rs in enumerate(rr)):raise ValueError('Incomplete protected cache')
            policy=fusion.group_fuse(base,features,{'predictions':[cache[i]['prediction'] if i in cache else None for i in range(81)]})
            rec={'key':row['key'],'previous':previous,'policy':policy,'baseline_sha256':row['baseline']['sha256'],'inference_calls':0}
            j.write(dest,rec);records.append(rec)
            sample()
            if n%200==0:print('saved group protection',n,'/1884',flush=True)
        pr={co:comparison([r for r in protected if r['cohort']==co],[x for r,x in zip(protected,records) if r['cohort']==co]) for co in ('validation','synthetic-development')}
        j.write(OUT/'group-protected/report.json',pr)
    j.write(OUT/'sessions'/('offline-'+str(time.time_ns())+'.json'),{'seconds':time.perf_counter()-start,'new_inference_calls':0,
       'samples':samples,'max_observed_rss':max(v['rss'] for v in samples),'max_observed_private':max(v['private'] for v in samples),
       'scope':'after-case snapshots, may miss transient peaks; saved-only CPU/IO, not inference'})
    print('COMPLETE recovery group-offline', 'REAL_SCREEN_PASS' if reports['real']['pass'] else 'STOPPED_REAL_REGRESSION',flush=True)

def gaussian(raw):return np.stack([cv2.GaussianBlur(im,(3,3),.6,sigmaY=.6,borderType=cv2.BORDER_REFLECT_101) for im in raw])
def hybrid_svm():
    checked();model=None
    for row in all_screen_rows():
        dest=OUT/'hybrid-svm'/(row['key']+'.json');raw=raw_case(row);x=e.transform(gaussian(raw),'B');identity={'candidate_sha256':sha(plan_path()),'raw_sha256':array_sha(raw),'B_sha256':array_sha(x),'model_sha256':e.MODEL_SHA}
        if dest.exists():
            r=j.read(dest)
            if r['identity']!=identity:raise ValueError('SVM Resume input mismatch')
            continue
        t=time.perf_counter()
        if row['cohort']=='monitor':
            p=ROOT/'artifacts/screen-noise-v1/runs'/row['key']/'gaussian/base.json';r=j.read(p)
            if r['B_sha256']!=array_sha(x) or r['identity']['plan_sha256']!=sha(screen.OUT/'plan.json'):raise ValueError('Gaussian SVM cache mismatch')
            scores=r['scores']['values'];source={'cache':str(p.relative_to(ROOT)),'sha256':sha(p)}
        else:
            if model is None:
                import joblib
                model=joblib.load(ROOT/'artifacts/stage5c/svm-C1.0.joblib')
                if model.classes_.tolist()!=list(range(10)):raise ValueError('SVM classes changed')
            from src.benchmark_recognition import hog_features
            scores=model.decision_function(hog_features(x)).tolist();source={'new_inference':True}
        j.write(dest,{'identity':identity,'scores':{'values':scores},'predictions':np.asarray(scores).argmax(1).tolist(),'source':source,'seconds':time.perf_counter()-t})
        print('hybrid SVM',row['key'],flush=True)
    print('COMPLETE recovery hybrid-svm 20 (18new+2cached)',flush=True)

def hybrid_plan():
    checked();jobs=[];missing=0
    for row in all_screen_rows():
        raw=raw_case(row);base=j.read(OUT/'hybrid-svm'/(row['key']+'.json'))
        if base['identity']['raw_sha256']!=array_sha(raw) or base['identity']['candidate_sha256']!=sha(plan_path()):raise ValueError('Hybrid parent mismatch')
        features=[e.ink(im) for im in e.transform(raw,'B')];rr=c.route(base,features);cache=cache_cells(row,raw)
        wanted=[i for i,rs in enumerate(rr) if rs];new=[i for i in wanted if i not in cache];missing+=len(new)
        jobs.append({'key':row['key'],'svm_sha256':sha(OUT/'hybrid-svm'/(row['key']+'.json')),'raw_sha256':array_sha(raw),'routes':rr,'new_indices':new,'calls':len(wanted),'cached_calls':len(wanted)-len(new)})
    j.write(OUT/'hybrid-plan.json',{'candidate_sha256':sha(plan_path()),'jobs':jobs,'new_ocr_calls':missing,'logical_calls':sum(r['calls'] for r in jobs),'scope':'raw EasyOCR only, no filtered OCR'} )
    print('PREPARED recovery hybrid-ocr NEW_CALLS',missing,'LOGICAL_CALLS',sum(r['calls'] for r in jobs),flush=True)

def hybrid_ocr(max_new):
    checked();plan=j.read(OUT/'hybrid-plan.json')
    if plan['candidate_sha256']!=sha(plan_path()) or max_new!=plan['new_ocr_calls']:raise ValueError('Explicit exact new-call budget required')
    rows={r['key']:r for r in all_screen_rows()};predict=None;results=[];ordered=[]
    for job in plan['jobs']:
        row=rows[job['key']];raw=raw_case(row);dest=OUT/'hybrid-screen/cases'/(row['key']+'.json')
        if sha(OUT/'hybrid-svm'/(row['key']+'.json'))!=job['svm_sha256'] or array_sha(raw)!=job['raw_sha256']:raise ValueError('Hybrid input mismatch')
        if dest.exists():
            rec=j.read(dest)
            if rec['hybrid_plan_sha256']!=sha(OUT/'hybrid-plan.json'):raise ValueError('Hybrid result Resume mismatch')
            for path,h in rec['cell_files'].items():
                if sha(OUT/path)!=h:raise ValueError('Completed OCR corrupted')
        else:
            base=j.read(OUT/'hybrid-svm'/(row['key']+'.json'));features=[e.ink(im) for im in e.transform(raw,'B')];cache=cache_cells(row,raw);op=[None]*81;files={}
            if c.route(base,features)!=job['routes']:raise ValueError('Hybrid routing changed')
            for i,rs in enumerate(job['routes']):
                if not rs:continue
                path=OUT/'hybrid-screen/cells'/row['key']/('%02d.json'%i);identity={'candidate_sha256':sha(plan_path()),'raw_sha256':array_sha(raw[i]),'index':i}
                if path.exists():
                    cell=j.read(path)
                    if cell['identity']!=identity:raise ValueError('OCR Resume mismatch')
                else:
                    t=time.perf_counter()
                    if i in cache:data={k:cache[i][k] for k in ('prediction','reason','raw')};source='verified_raw_cache'
                    else:
                        if i not in job['new_indices']:raise ValueError('Unplanned OCR call')
                        if predict is None:predict=e.predictor('easyocr-auto')
                        data=c.parse(predict(raw[i]));source='new_raw_inference'
                    cell=j.write(path,{'identity':identity,**data,'source':source,'seconds':time.perf_counter()-t})
                op[i]=cell['prediction'];files[str(path.relative_to(OUT))]=sha(path)
            _,_,previous=base_and_features(row);policy=c.fuse(base,features,{'predictions':op})
            rec={'key':row['key'],'policy':policy,'previous':previous,'cell_files':files,'hybrid_plan_sha256':sha(OUT/'hybrid-plan.json'),
              'base':base['predictions'],'svm_scores':base['scores']['values'],'raw_ocr_predictions':op,'features':features}
            j.write(dest,rec)
        ordered.append(row);results.append(rec)
    report={co:comparison([r for r in ordered if r['cohort']==co],[x for r,x in zip(ordered,results) if r['cohort']==co]) for co in ('real','monitor')}
    j.write(OUT/'hybrid-screen/report.json',report)
    if report['real']['pass'] and report['monitor']['pass']:
        combined=[dict(r,policy=fusion.group_fuse({'predictions':r['base'],'scores':{'values':r['svm_scores']}},r['features'],{'predictions':r['raw_ocr_predictions']})) for r in results]
        j.write(OUT/'hybrid-group-screen.json',{co:comparison([r for r in ordered if r['cohort']==co],[x for r,x in zip(ordered,combined) if r['cohort']==co]) for co in ('real','monitor')})
    print('COMPLETE recovery hybrid-screen 20',flush=True)

def fixture(kind,repeat):
    size=1100 if kind=='multiple' else 600;rgb=np.full((size,size,3),255,np.uint8);shift=repeat*2
    def lattice(x,y,p=50,n=10):
        for i in range(n):
            cv2.line(rgb,(x+i*p,y),(x+i*p,y+(n-1)*p),(0,0,0),2)
            if kind!='stripes':cv2.line(rgb,(x,y+i*p),(x+(n-1)*p,y+i*p),(0,0,0),2)
    if kind=='rectangle':cv2.rectangle(rgb,(60,60),(510,510),(0,0,0),3)
    elif kind=='multiple':lattice(30,100);lattice(600,100)
    elif kind in ('stripes','incomplete'):lattice(60+shift,60)
    elif kind=='non_sudoku_grid':lattice(60,60,p=70,n=7)
    if kind=='incomplete':rgb[:165]=255
    return rgb
def geometry_jobs(plan):
    jobs=[{'key':r['key']+'__'+variant,'real':r,'variant':variant} for r in plan['geometry_real'] for variant in ('original','blur','shadow')]
    jobs += [{'key':f'negative-{kind}-{i}','negative':kind,'repeat':i} for kind in ('blank','rectangle','stripes','incomplete','multiple','non_sudoku_grid') for i in range(3)]
    return jobs
def geometry_run():
    plan=checked();rows=[]
    for job in geometry_jobs(plan):
        folder=OUT/'geometry-screen'/job['key'];dp=folder/'detection.json';rp=folder/'result.json'
        identity={'candidate_sha256':sha(plan_path()),'job':job}
        if 'real' in job:
            item=job['real'];path=safe_path(item['image'])
            if sha(path)!=item['image_sha256']:raise ValueError('Geometry source changed')
            rgb,_=grid.decode_image(path.read_bytes());variant=job['variant']
            if variant=='blur':rgb=cv2.GaussianBlur(rgb,(0,0),1.2)
            elif variant=='shadow':rgb=np.rint(rgb.astype(float)*np.linspace(.55,1.,rgb.shape[1])[None,:,None]).astype(np.uint8)
        else:rgb=fixture(job['negative'],job['repeat'])
        if dp.exists():
            saved=j.read(dp)
            if saved['identity']!=identity or saved['pixel_sha256']!=array_sha(rgb):raise ValueError('Geometry Resume mismatch')
        else:
            t=time.perf_counter()
            if 'real' in job and variant=='original':
                primary=e.read(safe_path(item['saved_primary']))['detection']
                if primary['image_sha256']!=item['image_sha256']:raise ValueError('Baseline Detector cache mismatch')
                reused=True
            else:primary=grid.detect_grid(rgb);reused=False
            candidate=geom.fallback(rgb,primary)
            saved=j.write(dp,{'identity':identity,'pixel_sha256':array_sha(rgb),'primary':primary,'primary_reused':reused,'candidate':candidate,'seconds':time.perf_counter()-t})
        if rp.exists():
            record=j.read(rp)
            if record['detection_sha256']!=sha(dp):raise ValueError('Geometry result changed')
            for name,h in record['files'].items():
                if sha(folder/name)!=h:raise ValueError('Geometry asset corrupted')
            rows.append(record);continue
        record={'key':job['key'],'detection_sha256':sha(dp),'primary_status':saved['primary']['status'],'candidate_status':saved['candidate']['status'],'negative':'negative' in job,'files':{}}
        if saved['candidate']['status']=='detected':
            q=np.array(saved['candidate']['selected']['board_corners_edge_xy']);raw,geometry=grid.extract_cells(rgb,q)
            cp=folder/'crops.npy';tmp=folder/'crops.npy.partial'
            with tmp.open('wb') as f:np.save(f,raw,allow_pickle=False)
            os.replace(tmp,cp);record['files']['crops.npy']=sha(cp)
            j.write(folder/'extraction.json',geometry);record['files']['extraction.json']=sha(folder/'extraction.json')
            image=Image.fromarray(rgb);image.thumbnail((900,900));draw=ImageDraw.Draw(image);sx,sy=image.width/rgb.shape[1],image.height/rgb.shape[0];points=[(x*sx,y*sy) for x,y in q];draw.line(points+[points[0]],fill='red',width=3);image.save(folder/'overlay.png');record['files']['overlay.png']=sha(folder/'overlay.png')
            mosaic=Image.new('L',(378,378),255)
            for i,cell in enumerate(raw):mosaic.paste(Image.fromarray(cell),(42*(i%9),42*(i//9)))
            mosaic.save(folder/'cells.png');record['files']['cells.png']=sha(folder/'cells.png')
            if 'real' in job:
                ref=e.read(safe_path(item['annotation']));truth=np.array(ref['board_corners_display_edge_xy'],np.float32)
                from src.geometry import transform_edge_points
                h=cv2.getPerspectiveTransform(truth,np.array([[0,0],[450,0],[450,450],[0,450]],np.float32))
                record['iou']=grid.iou(q,truth);record['max_corner_canonical_px']=float(np.linalg.norm(transform_edge_points(h,q)-[[0,0],[450,0],[450,450],[0,450]],axis=1).max())
                record['new_recovery_geometry_gate']=record['iou']>=.95 and record['max_corner_canonical_px']<=5.
        if saved['primary']['status']=='detected' and saved['candidate']['selected']!=saved['primary']:raise AssertionError('Successful baseline changed')
        j.write(rp,record);rows.append(record);print('geometry',len(rows),'/72',flush=True)
    recovered=[r for r in rows if r['primary_status']!='detected' and r['candidate_status']=='detected']
    j.write(OUT/'geometry-screen/report.json',{'cases':len(rows),'primary_detected':sum(r['primary_status']=='detected' for r in rows),
     'candidate_detected':sum(r['candidate_status']=='detected' for r in rows),'recoveries':recovered,
     'negative_false_accepts':sum(r['negative'] and r['candidate_status']=='detected' for r in rows),
     'screen_pass_numeric_only':len(recovered)>=2 and all(not r['negative'] and r.get('new_recovery_geometry_gate',False) for r in recovered),
     'visual_review_required':True,'recognition_calls':0,'warning':'Controlled development/negative fixtures; not independent real evaluation.'})
    print('COMPLETE recovery geometry-screen 72',flush=True)

def supervised(action,max_new=None,preflight_only=False):
    from src import svm_memory_benchmark as safety
    import queue,threading,traceback
    child=None;reader=None;reason=None;initial=None;cap=None;exception=None;exit_code=2;status='STOPPED'
    t=time.perf_counter();samples=[];folder=OUT/'sessions'/str(time.time_ns());logfile=folder/'runner.log'
    lock=OUT/'active-run.lock';owned_lock=False;output=queue.Queue();violations=[];capture_errors=[]
    def emit(message):
        print(message,flush=True)
        with logfile.open('a',encoding='utf-8') as stream:stream.write(message+'\n')
    def pump():
        try:
            for line in child.stdout:output.put(line.rstrip('\r\n'))
        except Exception as ex:capture_errors.append(repr(ex));output.put('[WORKER_OUTPUT_CAPTURE_ERROR] '+repr(ex))
        finally:child.stdout.close()
    def drain():
        while True:
            try:line=output.get_nowait()
            except queue.Empty:break
            emit(line)
    try:
        folder.mkdir(parents=True,exist_ok=False)
        emit(f'[START] recovery {action}; session={folder}; preflight_only={preflight_only}')
        checked()
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);owned_lock=True
        with os.fdopen(fd,'w') as stream:stream.write(str(os.getpid()))
        initial=safety.system_sample();cap=min(2*1024**3,max(0,initial['available_bytes']-2*1024**3))
        if initial['available_bytes']<3*1024**3:violations.append('available_below_3GiB_preflight')
        if initial['commit_ratio'] is not None and initial['commit_ratio']>=.85:violations.append('commit_at_or_above_85_percent')
        commit='unavailable' if initial['commit_ratio'] is None else f"{initial['commit_ratio']:.2%}"
        emit(f"[PREFLIGHT] free={initial['available_bytes']/2**30:.3f} GiB; required=3.000 GiB; reserve=2.000 GiB; effective_worker_cap={cap/2**30:.3f} GiB; commit={commit}; commit_limit=85.00%")
        if violations:
            reason='NOT_STARTED_SAFETY_GATE'
            emit('[STOPPED] '+reason+': '+', '.join(violations)+'; no worker started. Free memory/close applications, then retry unchanged. Limits were NOT relaxed.')
        elif preflight_only:
            status='READY_NO_WORKER_STARTED';exit_code=0
            emit('[READY] Safety preflight passed. No worker, Detector or recognizer was started; this is not an experiment result.')
        else:
            gate=safety.Safety(cap,2*1024**3,900)
            env=dict(os.environ,RECOVERY_WORKER='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
            cmd=[sys.executable,'-B','-u','-m','src.recovery_experiments','_'+action]
            if max_new is not None:cmd+=['--max-new-ocr',str(max_new)]
            emit('[LAUNCH] '+action+'; worker output is mirrored to terminal and runner.log')
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1)
            reader=threading.Thread(target=pump,daemon=True);reader.start()
            while child.poll() is None:
                drain()
                try:rss,private,missing=safety.process_sample(child.pid)
                except Exception:
                    if child.poll() is not None:break
                    raise
                sample=safety.system_sample();elapsed=time.perf_counter()-t;samples.append(dict(seconds=elapsed,rss=rss,private=private,**sample))
                reason='memory_sampling_incomplete' if missing else gate.reason(elapsed,rss,private,sample)
                if reason:safety.terminate_child(child);break
                time.sleep(.1)
            rc=child.wait();reader.join(timeout=5);drain()
            if reader.is_alive():reason=reason or 'worker_output_capture_incomplete'
            if capture_errors:reason=reason or 'worker_output_capture_error'
            if reason is None and rc!=0:reason='worker_nonzero_exit:'+str(rc)
            if reason is None:status='PASS';exit_code=0;emit('[PASS] '+action+'; worker exit=0')
            else:emit(f'[STOPPED] {action}: {reason}; worker_exit={rc}; preserve checkpoints.')
    except KeyboardInterrupt:
        reason='owner_interrupted';status='STOPPED';exit_code=2
        try:emit('[STOPPED] owner_interrupted; preserve checkpoints.')
        except OSError:print('[STOPPED] owner_interrupted; log unavailable.',flush=True)
    except Exception as ex:
        status='STOPPED';exit_code=2
        reason=type(ex).__name__+':'+str(ex);exception={'type':type(ex).__name__,'message':str(ex),'traceback':traceback.format_exc()}
        try:emit('[STOPPED] '+reason+'\n'+exception['traceback'])
        except OSError:print('[STOPPED] '+reason+'; unable to write runner.log',flush=True)
    finally:
        try:
            if child and child.poll() is None:safety.terminate_child(child)
            if reader:reader.join(timeout=5);drain()
            if owned_lock and lock.exists() and lock.read_text()==str(os.getpid()):lock.unlink()
        except Exception as ex:
            status='STOPPED';exit_code=2;reason=reason or 'cleanup_failed:'+repr(ex)
            print('[CLEANUP_ERROR] '+repr(ex),flush=True)
        try:
            j.write(folder/'summary.json',{'action':action,'status':status,'reason':reason,'preflight_violations':violations,
             'preflight_only':preflight_only,'worker_started':child is not None,'supervisor_exit_code':exit_code,
             'return_code':None if child is None else child.returncode,'exception':exception,'worker_output_capture_errors':capture_errors,'seconds':time.perf_counter()-t,
             'initial':initial,'effective_cap_bytes':cap,'limits':CONFIG['limits'],'samples':samples,
             'peak_rss':max((r['rss'] for r in samples),default=0),'peak_private':max((r['private'] for r in samples),default=0),
             'scope':'sampled worker tree; excludes supervisor/browser','runner_log':str(logfile)})
            print('[REPORT] '+str(folder/'summary.json')+'\n[LOG] '+str(logfile),flush=True)
        except Exception as ex:
            exit_code=2;print('[REPORT_WRITE_FAILED] '+str(folder/'summary.json')+': '+repr(ex),flush=True)
    return exit_code

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','offline','hybrid-plan','hybrid-svm','hybrid-ocr','geometry-screen','_hybrid-svm','_hybrid-ocr','_geometry-screen']);p.add_argument('--authorized-local-run',action='store_true');p.add_argument('--max-new-ocr',type=int);p.add_argument('--preflight-only',action='store_true',help='Check pins/safety and write diagnostics without starting a worker');a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='offline':offline()
    elif a.action=='hybrid-plan':hybrid_plan()
    elif a.action.startswith('_'):
        if os.environ.get('RECOVERY_WORKER')!='1':p.error('Use supervised owner command')
        cv2.setNumThreads(2)
        if a.action=='_hybrid-svm':hybrid_svm()
        elif a.action=='_hybrid-ocr':hybrid_ocr(a.max_new_ocr)
        else:geometry_run()
    elif not a.authorized_local_run and not a.preflight_only:p.error('--authorized-local-run required')
    else:return supervised(a.action,a.max_new_ocr,a.preflight_only)
    return 0
if __name__=='__main__':raise SystemExit(main())
