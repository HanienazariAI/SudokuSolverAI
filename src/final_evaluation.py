"""Stage8 readiness and explicitly owner-authorized held-out evaluation.

prepare reads metadata and file hashes only; never decodes Test images or labels.
run is the sole inference gate. Automatic worker input is image bytes only.
"""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
from io import BytesIO
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
from functools import lru_cache
import numpy as np
from src import versioned_json as j
from src.final_evaluation_metrics import recognition_metrics,cluster_interval,recognition_intervals,solver_summary

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/stage8-final-v1'
SYN=ROOT/'data/synthetic/full-dataset-v1'
ICO=ROOT/'data/external/icosys-v2'
CONFIG={'version':'stage8-final-v1','threads':2,'oracle_crops':True,'user_confirmation_simulated':False,
 'raw_solver':'offline diagnostic, not product auto-solve','solver_seconds':2.,'recognition_seconds':60.,
 'cap_bytes':2*1024**3,'reserve_bytes':2*1024**3,'preflight_bytes':3*1024**3,'commit_limit':.85,
 'seed':20261210,'bootstrap_repeats':2000,'corner_reporting_bands_canonical_px':[1,2,4],
 'wrong_target_proxy_iou_below':.5,'no_filter':True,'no_tuning_after_test':True,
 'severity_cuts':{'abs_rotation_degrees':[1.,2.],'blur_sigma_px':[1/3,2/3],'noise_sigma':[1/255,2/255],
   'jpeg_quality':[80,90],'abs_brightness_delta':[.05,.10],'gradient_magnitude':[.05,.10],'composite_severity':[.48333333333333334,.6166666666666667]}}
SYN_SHA='2d5b451d9244af490122cba199c6bc4c553b865c4fb3b3b940c1b96bfcaded38'
ICO_SHA='83dd84cddbefb1117b12cfdfd7f55db9206fba56d3c861d643403e1f95e9a5f5'

class ResourceStop(RuntimeError):
    def __init__(self,message,evidence=None):super().__init__(message);self.evidence=evidence
@lru_cache(maxsize=1)
def source_solutions():
    return {r['puzzle_id']:r['solution'] for r in csv_rows(ROOT/'metadata/manifests/sudoku-2000-selection.csv')}
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def fingerprint(value):return hashlib.sha256(value.encode()).hexdigest()
def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def local(value):
    p=(ROOT/value).resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Path escapes project')
    return p
def plain(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def put(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Refuse overwrite: '+str(path))
        return
    partial=path.with_suffix(path.suffix+'.partial');partial.write_bytes(data);os.replace(partial,path)
def save_array(path,array):
    stream=BytesIO();np.save(stream,array,allow_pickle=False);put(path,stream.getvalue());return sha(path)

def prepare():
    from src.recognition_runtime import verify_freeze,FREEZE
    verify_freeze()
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT).decode().strip()!='experiment/ocr-improvement':raise ValueError('Wrong branch')
    ico_manifest=ROOT/'metadata/manifests/icosys-v2-manifest.csv'
    if sha(SYN/'dataset-manifest.jsonl')!=SYN_SHA or sha(ico_manifest)!=ICO_SHA:raise ValueError('Accepted dataset manifest changed')
    selected=csv_rows(ROOT/'metadata/manifests/sudoku-2000-selection.csv')
    split_groups={k:{fingerprint(r['puzzle']) for r in selected if r['split']==k} for k in ('train','validation','test')}
    assert [len(split_groups[k]) for k in split_groups]==[1600,200,200]
    assert not any(split_groups[a]&split_groups[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
    source_by_id={r['puzzle_id']:r for r in selected};rows=[]
    with (SYN/'dataset-manifest.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if r['split']!='test':continue
            src=source_by_id[r['puzzle_id']];assert src['split']=='test'
            rows.append({'key':'syn-'+r['puzzle_id']+'-'+r['variant_id'],'cohort':'synthetic-test',
              'group':fingerprint(src['puzzle']),'puzzle_id':r['puzzle_id'],'font':r['font_id'],'variant':r['variant_id'],
              'parameters':r['selected_parameters'],'attempt_index':r['attempt_index'],
              'image':str((SYN/r['image_path']).relative_to(ROOT)),'annotation':str((SYN/r['annotation_path']).relative_to(ROOT)),
              'image_sha256':r['image_sha256'],'annotation_sha256':r['annotation_sha256']})
    assert len(rows)==1200 and len({r['key'] for r in rows})==1200
    counts=Counter(r['group'] for r in rows);assert len(counts)==200 and set(counts.values())=={6}
    assert len(set((r['group'],r['variant']) for r in rows))==1200
    assert dict(Counter(r['font'] for r in rows))=={'roboto':402,'liberation_serif':402,'dejavu_sans_mono':396}
    assert set(Counter(r['variant'] for r in rows).values())=={200}
    ico=csv_rows(ico_manifest);test=[r for r in ico if r['official_split']=='test'];assert len(test)==40
    for r in test:
        assert r['policy_bucket']=='official_test_reserved' and r['has_outline']=='true'
        rows.append({'key':'ico-'+r['image_id'],'cohort':'icosys-test','group':r['puzzle_id'],'image_id':r['image_id'],
          'font':'not_annotated','variant':'real_photo','image':str((ICO/r['image_path']).relative_to(ROOT)),
          'annotation':str((ICO/r['annotation_path']).relative_to(ROOT)),
          'image_sha256':r['image_sha256'],'annotation_sha256':r['annotation_sha256'],
          'reference_outline_display_xy':[[float(r[f'p{i}_x']),float(r[f'p{i}_y'])] for i in range(1,5)]})
    # Byte hashing only: no JPEG/PNG decode or Test annotation parsing in prepare.
    for r in rows:
        if sha(local(r['image']))!=r['image_sha256'] or sha(local(r['annotation']))!=r['annotation_sha256']:raise ValueError('Test pair integrity mismatch:'+r['key'])
    dev=csv_rows(ROOT/'metadata/manifests/stage5d-puzzles.csv');dev_groups={fingerprint(r['puzzle']) for r in dev}
    from src.screen_noise_experiment import CASES
    dev_groups.update(fingerprint(''.join(v['rows'])) for v in CASES.values())
    ico_test_groups={r['puzzle_id'] for r in test};ico_train_groups={r['puzzle_id'] for r in ico if r['official_split']=='train'}
    overlaps={'synthetic_test_vs_train_validation':len(split_groups['test']&(split_groups['train']|split_groups['validation'])),
      'synthetic_test_vs_known_development':len(split_groups['test']&dev_groups),
      'icosys_test_vs_synthetic_train_validation':len(ico_test_groups&(split_groups['train']|split_groups['validation'])),
      'icosys_test_vs_known_development':len(ico_test_groups&dev_groups),
      'between_final_cohorts':len(ico_test_groups&split_groups['test'])}
    if any(overlaps.values()):raise ValueError('Unexpected exact puzzle overlap:'+str(overlaps))
    embargo=[r for r in ico if r['policy_bucket']=='train_overlap_embargo'];assert len(embargo)==94
    assert len(ico_test_groups&ico_train_groups)==15
    pins={}
    paths=['src/final_evaluation.py','src/final_evaluation_metrics.py','src/final_evaluation_visuals.py','src/input_compatibility.py',
      'src/stage7_service.py','src/mrv_worker.py','src/profile_sudoku.py','src/svm_memory_benchmark.py',
      'metadata/manifests/recognition-ink-ocr-v1.json','metadata/manifests/sudoku-2000-selection.csv',
      'metadata/manifests/sudoku-2000-font-assignments.csv','metadata/manifests/stage5d-puzzles.csv',
      'metadata/manifests/icosys-v2-manifest.csv','metadata/manifests/icosys-v2-provenance.json',
      'data/synthetic/full-dataset-v1/dataset-manifest.jsonl','data/synthetic/full-dataset-v1/run-config.json',
      'data/synthetic/full-dataset-v1/run-summary.json']
    for p in paths:pins[p]=sha(local(p))
    statistics={'cohorts':dict(Counter(r['cohort'] for r in rows)),
      'synthetic_puzzle_groups':200,'icosys_exact_puzzle_groups':len(ico_test_groups),
      'icosys_group_sizes':dict(Counter(r['puzzle_id'] for r in test)),
      'icosys_repeated_test_groups':sum(n>1 for n in Counter(r['puzzle_id'] for r in test).values()),
      'historical_cross_split_groups':15,'embargoed_train_images':94,'diagnostic_only_train_images':66,
      'exact_overlap_checks':overlaps,'synthetic_font_counts':dict(Counter(r['font'] for r in rows if r['cohort']=='synthetic-test')),
      'limitations':['exact strings only, not digit-renaming/rotations/isomorphism','no claim of never having seen similar web puzzles',
       'historical annotation-only QA exposure disclosed; no model-tuning Test exposure identified',
       'iCoSys outlines support approximate reference geometry, not independent curved-cell/digit masks']}
    j.write(OUT/'plan.json',{'config':CONFIG,'pins':pins,'statistics':statistics,'rows':sorted(rows,key=lambda r:r['key']),
      'approval_state':'prepared; owner must separately authorize held-out inference','test_pixels_decoded_in_preparation':False,
      'test_annotations_parsed_in_preparation':False})
    print('PREPARED stage8 1200 synthetic +40 official NO_INFERENCE',json.dumps(statistics),flush=True)

def checked():
    from src.recognition_runtime import verify_freeze
    p=j.read(OUT/'plan.json')
    if p['config']!=CONFIG:raise ValueError('Stage8 protocol changed')
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT).decode().strip()!='experiment/ocr-improvement':raise ValueError('Wrong branch')
    for name,h in p['pins'].items():
        if sha(local(name))!=h:raise ValueError('Stage8 pinned source changed:'+name)
    verify_freeze();return p

def _worker(connection):
    import cv2
    from PIL import Image
    from src.recognition_runtime import Pipeline
    from src.input_compatibility import recognize_compatible
    from src.ink_ocr_candidate import timed_board
    cv2.setNumThreads(2);pipeline=Pipeline()
    while True:
        try:mode,payload=connection.recv()
        except EOFError:break
        try:
            cold=pipeline.models is None
            if mode=='automatic':
                result,assets=recognize_compatible(pipeline,payload)
                raw=np.stack([np.array(Image.open(BytesIO(assets[f'cell-{i:02}.png']))) for i in range(81)]) if result['status']=='review_required' else None
                del assets
                connection.send(('ok',{'response':result,'crops':raw,'cold_models_before_call':cold}))
            elif mode=='oracle':
                t=time.perf_counter();pipeline.load_models();load=time.perf_counter()-t
                result=timed_board(payload,*pipeline.models)
                connection.send(('ok',{'response':result,'cold_models_before_call':cold,'model_access_seconds':load}))
            else:raise ValueError('Unknown evaluation worker mode')
        except Exception as ex:connection.send(('error',{'type':type(ex).__name__,'message':str(ex)}))
        finally:
            del payload
            import gc;gc.collect()

class EvaluationWorker:
    def __init__(self):self.process=None;self.connection=None;self.starts=0
    def close(self):
        if self.connection:self.connection.close();self.connection=None
        if self.process:
            if self.process.is_alive():self.process.terminate();self.process.join(5)
            if self.process.is_alive():self.process.kill();self.process.join()
            self.process.close();self.process=None
    def call(self,mode,payload):
        from src import svm_memory_benchmark as safety
        initial=safety.system_sample()
        if initial['available_bytes']<CONFIG['preflight_bytes'] or (initial['commit_ratio'] or 0)>=.85:raise ResourceStop('NOT_STARTED_SAFETY_GATE',{'initial':initial,'required_free_bytes':CONFIG['preflight_bytes']})
        new_worker=self.process is None or not self.process.is_alive();spawn_seconds=0.
        if new_worker:
            spawning=time.perf_counter()
            self.close();ctx=mp.get_context('spawn');self.connection,child=ctx.Pipe();self.process=ctx.Process(target=_worker,args=(child,),daemon=True);self.process.start();child.close();self.starts+=1
            spawn_seconds=time.perf_counter()-spawning
        gate=safety.Safety(min(CONFIG['cap_bytes'],initial['available_bytes']-CONFIG['reserve_bytes']),CONFIG['reserve_bytes'],CONFIG['recognition_seconds'])
        samples=[];start=time.perf_counter();self.connection.send((mode,payload))
        try:
            while not self.connection.poll(.1):
                if not self.process.is_alive():raise RuntimeError('Evaluation worker exited')
                rss,private,missing=safety.process_sample(self.process.pid);system=safety.system_sample();elapsed=time.perf_counter()-start
                samples.append({'seconds':elapsed,'rss':rss,'private':private,'free':system['available_bytes'],'commit':system['commit_ratio']})
                reason='sampling_incomplete' if missing else gate.reason(elapsed,rss,private,system)
                if reason:
                    self.close()
                    if reason=='wall_time_limit':return {'response':{'status':'execution_timeout'},'crops':None,'resources':{'wall_seconds':elapsed,'samples':samples,'failure':reason}}
                    raise ResourceStop(reason,{'initial':initial,'samples':samples})
            kind,result=self.connection.recv()
            if kind=='error':result={'response':{'status':'processing_error','error':result},'crops':None}
            rss,private,missing=safety.process_sample(self.process.pid);system=safety.system_sample()
            samples.append({'seconds':time.perf_counter()-start,'rss':rss,'private':private,'free':system['available_bytes'],'commit':system['commit_ratio']})
            reason='sampling_incomplete' if missing else gate.reason(time.perf_counter()-start,rss,private,system)
            if reason:
                self.close()
                if reason=='wall_time_limit':return {'response':{'status':'execution_timeout'},'crops':None,'resources':{'wall_seconds':time.perf_counter()-start,'samples':samples,'failure':reason}}
                raise ResourceStop(reason,{'initial':initial,'samples':samples})
            result['resources']={'wall_seconds':time.perf_counter()-start,'samples':samples,'worker_starts':self.starts,
              'worker_pid':self.process.pid,
              'new_worker_started':new_worker,'process_start_call_seconds':spawn_seconds,
              'scope':'sampled recognition worker tree only, no parent/browser/Next;0.1s sampling'}
            return result
        except (EOFError,BrokenPipeError,OSError) as ex:
            self.close();raise RuntimeError('Worker communication failed; completed checkpoints preserved') from ex

def identity(row,stage):return {'plan_sha256':sha(OUT/'plan.json'),'key':row['key'],'stage':stage,'image_sha256':row['image_sha256'],'annotation_sha256':row['annotation_sha256']}
def completed(path,row,stage):
    if not path.exists():return None
    r=j.read(path)
    if r['identity']!=identity(row,stage):raise ValueError('Resume identity mismatch')
    if r.get('crops_file') and sha(path.parent/r['crops_file'])!=r['crops_sha256']:raise ValueError('Saved crop corruption')
    return r

def read_reference(row):
    if sha(local(row['annotation']))!=row['annotation_sha256']:raise ValueError('Reference hash changed')
    if row['cohort']=='synthetic-test':
        ann=plain(local(row['annotation']));assert ann['split']=='test' and ann['puzzle_id']==row['puzzle_id'] and ann['variant_id']==row['variant']
        assert ann['renderer']['crop_policy']['version']=='inner-cell-crop-v2' and ann['renderer']['crop_policy']['inset_px']==4
        value=ann['puzzle'];corners=ann['geometry']['board_quad_final_px']
    else:
        from src.validate_icosys import parse_annotation
        value,_,_=parse_annotation(local(row['annotation']),row['image_id']);ann=None;corners=row['reference_outline_display_xy']
    if fingerprint(value)!=row['group']:raise ValueError('Reference puzzle identity mismatch')
    return list(map(int,value)),corners,ann

def oracle_crops(data,row,ann,corners):
    from src.input_compatibility import prepare_image
    from src.grid_detection import decode_image,extract_cells
    from src.recognition_crops import rectify_gray42
    from PIL import Image
    rgb,_=decode_image(prepare_image(data)[0])
    if row['cohort']=='icosys-test':return extract_cells(rgb,np.array(corners))[0]
    gray=np.array(Image.fromarray(rgb).convert('L'));cells=ann['geometry']['cells']
    assert len(cells)==81 and [(c['row'],c['column']) for c in cells]==[(i//9+1,i%9+1) for i in range(81)]
    # Explicit Stage8-only oracle route; do not weaken Stage5B's Test exclusion.
    return np.stack([rectify_gray42(gray,np.array(c['inner_crop_quad_final_px'])) for c in cells])

def solve_offline(values,cache_key):
    from src.stage7_service import conflicts,bounded_mrv,APIError
    t=time.perf_counter()
    if values is None:return {'status':'not_transcribed','solution':None,'elapsed_seconds':time.perf_counter()-t}
    if len(values)!=81 or any(type(v) is not int or not 0<=v<=9 for v in values):return {'status':'invalid_input','solution':None,'elapsed_seconds':time.perf_counter()-t}
    if conflicts(values):return {'status':'conflicts','solution':None,'elapsed_seconds':time.perf_counter()-t}
    folder=OUT/'solver-cache';key=fingerprint(''.join(map(str,values)));path=folder/(cache_key+'.json')
    if path.exists():
        old=j.read(path)
        if old['grid_sha256']!=key:raise ValueError('Solver resume grid mismatch')
        return {**old['result'],'cache_file':str(path.relative_to(OUT)),'cache_sha256':sha(path)}
    try:result=bounded_mrv(values,CONFIG['solver_seconds'])
    except APIError as ex:result={'status':'solver_error','message':str(ex),'solution':None}
    j.write(path,{'grid_sha256':key,'solver_seconds':CONFIG['solver_seconds'],'result':result,'mode':'offline_no_human_confirmation'})
    return {**result,'cache_file':str(path.relative_to(OUT)),'cache_sha256':sha(path)}

def geometry_score(response,reference):
    from src.grid_detection import iou,TARGET
    from src.geometry import transform_edge_points
    import cv2
    q=response.get('detection',{}).get('board_corners_edge_xy')
    if q is None:return None
    ref=np.array(reference,float);q=np.array(q,float);h=cv2.getPerspectiveTransform(ref.astype(np.float32),TARGET)
    err=np.linalg.norm(transform_edge_points(h,q)-TARGET,axis=1)
    return {'iou':iou(q,ref),'corner_mean_reference_canonical_px':float(err.mean()),'corner_max_reference_canonical_px':float(err.max()),
      'max_cell_pitch_fraction':float(err.max()/50),'raw_corner_mean_px':float(np.linalg.norm(q-ref,axis=1).mean()),
      'wrong_target_proxy_not_confirmed':bool(iou(q,ref)<CONFIG['wrong_target_proxy_iou_below']),
      'reporting_bands':{str(k):bool(err.max()<=k) for k in CONFIG['corner_reporting_bands_canonical_px']}}

def score_case(row,automatic,oracle,labels,corners):
    ref_solver=solve_offline(labels,'reference/'+row['group']);reference_unique=ref_solver['status']=='unique_solution';branches={}
    for name,record in [('automatic',automatic),('oracle',oracle)]:
        response=record['response']
        if name=='automatic':
            known=response.get('status')=='review_required';pred=np.array(response['raw_grid']).reshape(-1).tolist() if known else [-1]*81
            flags=[c['review_required'] for c in response['cells']] if known else [True]*81
            calls=sum(c.get('ocr') is not None for c in response.get('cells',[]))
        else:
            known='policy' in response;pred=response['policy']['predictions'] if known else [-1]*81
            flags=response['policy']['abstain'] if known else [True]*81;calls=response.get('queries',0)
        solver=solve_offline(pred if known else None,row['cohort']+'/'+row['key']+'/'+name);solver=dict(solver,reference_unique=reference_unique,
          exact_reference_solution=bool(reference_unique and solver['status']=='unique_solution' and solver['solution']==ref_solver['solution']))
        branches[name]={'predictions':pred,'flags':flags,'recognition':recognition_metrics(labels,pred,flags),'available':known,
          'exact_board':known and pred==labels,'easyocr_calls':calls,'solver':solver,
          'new_easyocr_calls':0 if record.get('reused_automatic_inputs') else calls,
          'raw_engine_plus_solver_seconds':record.get('phase_wall_seconds',0.)+solver.get('elapsed_seconds',0.),
          'scope':'raw machine offline diagnostic, not user-confirmed/assisted'}
    return {'labels':labels,'reference_solver':ref_solver,'branches':branches,
      'geometry':geometry_score(automatic['response'],corners),
      'detector_status':automatic['response'].get('detection',{}).get('status',automatic['response'].get('status')),
      'geometry_reference_quality':'analytic pixel-edge ground truth' if row['cohort']=='synthetic-test' else 'historical source outline, approximate edge interpretation; not curved-grid/digit masks',
      'incorrect_board_selection_human_review':'pending; IoU proxy is not a confirmed selection error'}

def execute_one(row,worker):
    folder=OUT/'cases'/row['cohort']/row['key'];scored=folder/'score.json'
    if sha(local(row['image']))!=row['image_sha256'] or sha(local(row['annotation']))!=row['annotation_sha256']:raise ValueError('Input pair changed')
    if scored.exists():
        old=completed(scored,row,'score')
        for stage in ('automatic','oracle'):
            saved=completed(folder/(stage+'.json'),row,stage)
            if saved is None or sha(folder/(stage+'.json'))!=old['stage_hashes'][stage]:raise ValueError('Completed stage corruption')
        return old
    data=local(row['image']).read_bytes();records={}
    auto=completed(folder/'automatic.json',row,'automatic')
    if auto is None:
        # No reference/label/corner data is read or supplied before this image-only call.
        t=time.perf_counter();record=worker.call('automatic',data);raw=record.pop('crops',None)
        if raw is not None:
            record.update(crops_file='automatic.npy',crops_sha256=save_array(folder/'automatic.npy',raw))
        record['phase_wall_seconds']=time.perf_counter()-t
        auto=j.write(folder/'automatic.json',{'identity':identity(row,'automatic'),**record})
    records['automatic']=auto
    labels,corners,ann=read_reference(row)
    oracle=completed(folder/'oracle.json',row,'oracle')
    if oracle is None:
        t=time.perf_counter()
        try:
            crops=oracle_crops(data,row,ann,corners);extract=time.perf_counter()-t
            same=False
            if auto['response'].get('status')=='review_required' and auto.get('crops_file'):
                same=np.array_equal(crops,np.load(folder/auto['crops_file'],allow_pickle=False))
            if same:
                ar=auto['response'];record={'response':{'policy':{'predictions':np.array(ar['raw_grid']).reshape(-1).tolist(),
                  'abstain':[c['review_required'] for c in ar['cells']]},'queries':sum(c.get('ocr') is not None for c in ar['cells'])},
                  'reused_automatic_inputs':True,'reuse_source_sha256':sha(folder/'automatic.json'),
                  'reuse_rule':'byte-identical gray42, same frozen recognition; scores/raw OCR in automatic.json'}
            else:record=worker.call('oracle',crops);record.pop('crops',None)
            record.update(crops_file='oracle.npy',crops_sha256=save_array(folder/'oracle.npy',crops),reference_extraction_seconds=extract)
        except ResourceStop:raise
        except (ValueError,AssertionError) as ex:record={'response':{'status':'reference_crop_failure','message':str(ex)}}
        record['phase_wall_seconds']=time.perf_counter()-t
        oracle=j.write(folder/'oracle.json',{'identity':identity(row,'oracle'),**record})
    records['oracle']=oracle
    t=time.perf_counter();score=score_case(row,auto,oracle,labels,corners)
    if row['cohort']=='synthetic-test':
        from src.stage7_service import valid_solution
        solution=source_solutions()[row['puzzle_id']]
        if not valid_solution(solution,labels):raise ValueError('Frozen synthetic source solution invalid')
        score['synthetic_source_solution_verified']=True
        if score['reference_solver']['status']=='unique_solution' and score['reference_solver']['solution']!=[list(map(int,solution[i:i+9])) for i in range(0,81,9)]:raise ValueError('Reference MRV disagrees with frozen synthetic solution')
    return j.write(scored,{'identity':identity(row,'score'),'reference_scoring_solver_wall_seconds':time.perf_counter()-t,
      'stage_hashes':{k:sha(folder/(k+'.json')) for k in records},**score})

def severity_tags(row):
    p=row.get('parameters',{});values=dict(p)
    if 'rotation_degrees' in p:values['abs_rotation_degrees']=abs(p['rotation_degrees'])
    if 'brightness' in p:values['abs_brightness_delta']=abs(p['brightness']-1)
    return {key:('low_numeric' if values[key]<cuts[0] else ('middle_numeric' if values[key]<cuts[1] else 'high_numeric')) for key,cuts in CONFIG['severity_cuts'].items() if key in values}

def report(cohort):
    plan=checked();rows=[r for r in plan['rows'] if r['cohort']==cohort];small=[];times=defaultdict(list);resources=[]
    for row in rows:
        if sha(local(row['image']))!=row['image_sha256'] or sha(local(row['annotation']))!=row['annotation_sha256']:raise ValueError('Final input hash mismatch')
        folder=OUT/'cases'/cohort/row['key'];r=completed(folder/'score.json',row,'score')
        if r is None:raise ValueError('Incomplete cohort; no final report allowed')
        for stage in ('automatic','oracle'):
            stage_path=folder/(stage+'.json');rec=completed(stage_path,row,stage)
            if sha(stage_path)!=r['stage_hashes'][stage]:raise ValueError('Scored input changed')
            times[stage+'_phase_wall'].append(rec.get('phase_wall_seconds',0.))
            for sample in rec.get('resources',{}).get('samples',[]):resources.append(sample)
            for key,v in rec['response'].get('timings_seconds',rec['response'].get('times_seconds',{})).items():times[stage+'_'+key].append(v)
            load=rec.get('model_access_seconds',rec['response'].get('timings_seconds',{}).get('model_access_or_cold_load'))
            if load is not None:times[('cold_model_load_' if rec.get('cold_models_before_call') else 'warm_model_access_')+stage].append(load)
            if rec.get('resources',{}).get('new_worker_started'):times['cold_worker_first_'+stage+'_phase'].append(rec.get('phase_wall_seconds',0.))
            if stage=='automatic' and rec['response'].get('status')=='review_required':
                times[('cold_' if rec.get('cold_models_before_call') else 'warm_')+'automatic_complete_phase'].append(rec.get('phase_wall_seconds',0.))
            elif stage=='automatic':times['automatic_failure_phase'].append(rec.get('phase_wall_seconds',0.))
        small.append((row,r))
        for solver in [r['reference_solver']]+[r['branches'][b]['solver'] for b in ('automatic','oracle')]:
            if solver.get('cache_file') and sha(OUT/solver['cache_file'])!=solver['cache_sha256']:raise ValueError('Solver checkpoint changed')
    result={'cohort':cohort,'images':len(rows),'groups':len({r['group'] for r in rows}),
      'raw_user_confirmation':'NOT_PERFORMED; offline only','incorrect_board_selection_confirmed':None,'visual_review':'pending owner review after completion',
      'detector_status_counts':dict(Counter(r['detector_status'] for _,r in small)),
      'timings':{k:{'n':len(v),'median_seconds':float(np.median(v)),'p95_seconds':float(np.quantile(v,.95))} for k,v in times.items() if v},
      'resources':{'peak_worker_RSS_bytes':max((s['rss'] for s in resources),default=None),'peak_worker_private_bytes':max((s['private'] for s in resources),default=None),
        'sampled_only':True,'scope':'worker tree only; excludes evaluator, Solver process, browser/Next'},'branches':{},'strata':{}}
    n=len(rows);detected=sum(r['detector_status']=='detected' for _,r in small)
    result.update(detection_success_rate=detected/n,geometry_failure_rate=(n-detected)/n,
      wrong_target_proxy_cases=[row['key'] for row,r in small if r['geometry'] and r['geometry']['wrong_target_proxy_not_confirmed']])
    result['detection_cluster_CI']=cluster_interval([int(r['detector_status']=='detected') for _,r in small],[row['group'] for row,_ in small])
    geom=[r['geometry'] for _,r in small if r['geometry']]
    result['geometry_conditional_on_returned_quad']={'n':len(geom),'mean_iou':float(np.mean([g['iou'] for g in geom])) if geom else None,
      'mean_corner_canonical_px':float(np.mean([g['corner_mean_reference_canonical_px'] for g in geom])) if geom else None,
      'max_corner_canonical_px':max((g['corner_max_reference_canonical_px'] for g in geom),default=None)}
    for branch in ('automatic','oracle'):
        y=[v for _,r in small for v in r['labels']];p=[v for _,r in small for v in r['branches'][branch]['predictions']];flags=[v for _,r in small for v in r['branches'][branch]['flags']]
        available=[(row,r) for row,r in small if r['branches'][branch]['available']]
        conditional=recognition_metrics([v for _,r in available for v in r['labels']],[v for _,r in available for v in r['branches'][branch]['predictions']]) if available else None
        exact=[int(r['branches'][branch]['exact_board']) for _,r in small]
        result['branches'][branch]={'all_inputs':recognition_metrics(y,p,flags),'conditional_available':conditional,
          'available_images':len(available),'exact_board_accuracy':sum(exact)/n,
          'exact_board_accuracy_conditional':sum(exact)/len(available) if available else None,
          'easyocr_calls':sum(r['branches'][branch]['easyocr_calls'] for _,r in small),
          'new_easyocr_calls':sum(r['branches'][branch]['new_easyocr_calls'] for _,r in small),
          'solver':solver_summary([r['branches'][branch]['solver'] for _,r in small]),
          'exact_board_cluster_CI':cluster_interval(exact,[row['group'] for row,_ in small]),
          'cell_accuracy_cluster_CI':cluster_interval([r['branches'][branch]['recognition']['cell_accuracy'] for _,r in small],[row['group'] for row,_ in small]),
          'recognition_cluster_CIs':recognition_intervals([(r['labels'],r['branches'][branch]['predictions']) for _,r in small],[row['group'] for row,_ in small]),
          'exact_solution_cluster_CI':cluster_interval([int(r['branches'][branch]['solver']['exact_reference_solution']) for _,r in small],[row['group'] for row,_ in small])}
        engine=[r['branches'][branch]['raw_engine_plus_solver_seconds'] for _,r in small]
        result['timings'][branch+'_engine_plus_raw_solver']={'n':len(engine),'median_seconds':float(np.median(engine)),'p95_seconds':float(np.quantile(engine,.95)),
          'scope':'recorded engine phase+own raw Solver startup/search; excludes reference derivation, browser, transport and human review'}
    result['paired_automatic_minus_oracle_exact_CI']=cluster_interval([int(r['branches']['automatic']['exact_board'])-int(r['branches']['oracle']['exact_board']) for _,r in small],[row['group'] for row,_ in small])
    for field in ('font','variant'):
        result['strata'][field]={}
        for value in sorted({r[field] for r in rows}):
            subset=[(row,r) for row,r in small if row[field]==value]
            result['strata'][field][value]={b:{'images':len(subset),'exact_boards':sum(r['branches'][b]['exact_board'] for _,r in subset),
              'exact_board_cluster_CI':cluster_interval([int(r['branches'][b]['exact_board']) for _,r in subset],[row['group'] for row,_ in subset]),
              'recognition':recognition_metrics([v for _,r in subset for v in r['labels']],[v for _,r in subset for v in r['branches'][b]['predictions']])} for b in ('automatic','oracle')}
    # Preserve exact augmentation parameters for descriptive severity analysis, no tuned bins.
    result['severity_policy']='Use recorded parameters and original variant definitions; no result-driven severity cutpoints.'
    result['severity_strata']={}
    for metric in CONFIG['severity_cuts']:
        for variant in sorted({row['variant'] for row in rows}):
            for band in ('low_numeric','middle_numeric','high_numeric'):
                subset=[(row,r) for row,r in small if row['variant']==variant and severity_tags(row).get(metric)==band]
                if subset:result['severity_strata'][variant+'/'+metric+'/'+band]={b:{'images':len(subset),'exact_boards':sum(r['branches'][b]['exact_board'] for _,r in subset),
                    'recognition':recognition_metrics([v for _,r in subset for v in r['labels']],[v for _,r in subset for v in r['branches'][b]['predictions']])} for b in ('automatic','oracle')}
    hashes={row['key']:sha(OUT/'cases'/cohort/row['key']/'score.json') for row in rows}
    from src.final_evaluation_visuals import create_sheets
    result['qa']=create_sheets(plan,cohort)
    j.write(OUT/cohort/'report.json',result);j.write(OUT/cohort/'completion.json',{'plan_sha256':sha(OUT/'plan.json'),'cases':len(rows),'records':hashes})
    print('COMPLETE stage8',cohort,len(rows),flush=True)
    return result

def run(cohort):
    plan=checked();rows=[r for r in plan['rows'] if r['cohort']==cohort];worker=EvaluationWorker();t=time.perf_counter();attempt=str(time.time_ns());done=0;failure_evidence=None
    try:
        for row in rows:
            execute_one(row,worker);done+=1;print('stage8',cohort,done,'/',len(rows),flush=True)
        report(cohort);status='PASS';reason=None
    except (ResourceStop,KeyboardInterrupt) as ex:status='STOPPED';reason=str(ex) or 'owner_interrupted';failure_evidence=getattr(ex,'evidence',None)
    except Exception as ex:
        import traceback;traceback.print_exc();status='FAILED';reason=type(ex).__name__+':'+str(ex)
    finally:worker.close()
    j.write(OUT/cohort/'attempts'/(attempt+'.json'),{'status':status,'reason':reason,'resource_failure_evidence':failure_evidence,
      'completed_this_scan':done,'wall_seconds':time.perf_counter()-t,'worker_starts':worker.starts})
    return 0 if status=='PASS' else 2

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','report']);p.add_argument('--cohort',choices=['synthetic-test','icosys-test']);p.add_argument('--authorized-heldout-run',action='store_true');a=p.parse_args()
    if a.action=='prepare':prepare();return 0
    if not a.cohort:p.error('--cohort is required')
    if a.action=='report':report(a.cohort);return 0
    if not a.authorized_heldout_run:p.error('Final Test inference requires separate owner authorization and --authorized-heldout-run')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
    import msvcrt
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a+b') as lock:
        lock.seek(0,2)
        if not lock.tell():lock.write(b'0');lock.flush()
        lock.seek(0)
        try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:p.error('Another Stage8 run is active')
        try:return run(a.cohort)
        finally:lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)

if __name__=='__main__':raise SystemExit(main())
