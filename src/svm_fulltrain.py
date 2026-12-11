"""Owner-local all-Train A/HOG -> exact block CSR64 -> guarded C=1 Fit.

No Test image, Validation inference, renderer or prior-model write path exists.
"""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings

import numpy as np
import psutil

from src import csr64_blocks as csr
from src import svm_memory_benchmark as safety
from src import svm_csr_fit as probe
from src import recognition_crops as crops

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/svm-fulltrain-A-v1'
BASE=ROOT/'artifacts/stage5c'
G=2**30
VERSION='svm-fulltrain-A-v1'
BLOCK_BOARDS=12
TIMEOUTS={'features':3600,'csr':600,'fit':900}
SOURCES=('src/svm_fulltrain.py','src/csr64_blocks.py','src/svm_memory_benchmark.py',
         'src/svm_csr_fit.py','src/recognition_crops.py','src/geometry.py','src/benchmark_recognition.py')
PACKAGES=('numpy','scipy','scikit-learn','scikit-image','Pillow','opencv-python-headless','joblib','psutil')


def owned_dataset_path(relative):
    p=(crops.DATASET/relative).resolve()
    if not p.is_relative_to(crops.DATASET.resolve()):raise ValueError('dataset path escapes root')
    return p


def board_map(source,fonts,records,oldboards,oldlabels,expected_puzzles=1600):
    """Labels are checked separately; no reference information enters image features."""
    train={r['puzzle_id']:r for r in source if r['split']=='train'}
    if len(train)!=expected_puzzles or len(train)!=sum(r['split']=='train' for r in source):
        raise ValueError('Train membership/duplicate mismatch')
    font={r['puzzle_id']:r['font_id'] for r in fonts if r['split']=='train'}
    if set(font)!=set(train) or len(font)!=sum(r['split']=='train' for r in fonts):raise ValueError('font membership')
    old={}
    if oldlabels.shape!=(len(oldboards),81):raise ValueError('old label shape')
    for i,r in enumerate(oldboards):
        key=(r['puzzle_id'],r['variant_id'])
        if r['split']!='train' or key in old:raise ValueError('old split/duplicate')
        old[key]=(i,r)
    result=[];seen=set()
    for r in records:
        if r['split']!='train':continue
        pid=r['puzzle_id'];key=(pid,r['variant_id'])
        if pid not in train or key in seen or r['variant_id'] not in crops.VARIANTS:raise ValueError('board identity')
        if r['font_id']!=font[pid]:raise ValueError('font mismatch')
        puzzle=train[pid]['puzzle']
        if len(puzzle)!=81 or any(c not in '0123456789' for c in puzzle):raise ValueError('puzzle labels')
        idx=None
        if key in old:
            idx,previous=old[key]
            if previous!=r:raise ValueError('reused board provenance differs')
            if not np.array_equal(oldlabels[idx],np.array(list(map(int,puzzle)),dtype=np.uint8)):
                raise ValueError('reused labels differ')
        result.append({**r,'puzzle':puzzle,'reused_board_index':idx});seen.add(key)
    if len(result)!=expected_puzzles*6 or set(old)-seen:raise ValueError('six variants/missing reuse')
    for pid in train:
        if {v for p,v in seen if p==pid}!=set(crops.VARIANTS):raise ValueError('variant completeness')
    result.sort(key=lambda r:(r['puzzle_id'],crops.VARIANTS.index(r['variant_id'])))
    for i,r in enumerate(result):r.update(board_index=i,first_feature_row=i*81)
    return result


def prepare():
    """Hashes/metadata only: no crop, HOG, CSR construction, Fit or inference."""
    probe_plan=probe.verify_plan()
    fit_summary=safety.read(probe.OUT/'summary.json');fit_sup=safety.read(probe.OUT/'case/supervisor.json')
    if (fit_summary['status']!='EQUIVALENCE_PASS' or
        fit_summary['supervisor_sha256']!=safety.digest(probe.OUT/'case/supervisor.json') or
        fit_sup['result_sha256']!=safety.digest(probe.OUT/'case/result.json')):raise ValueError('probe integrity')
    for name,value in safety.read(probe.OUT/'case/result.json')['files_sha256'].items():
        if safety.digest(probe.OUT/'case'/name)!=value:raise ValueError('probe output changed')
    src=ROOT/'metadata/manifests/sudoku-2000-selection.csv'
    font=ROOT/'metadata/manifests/sudoku-2000-font-assignments.csv'
    manifest=crops.DATASET/'dataset-manifest.jsonl'
    for p,h in ((src,crops.SOURCE_HASH),(font,crops.FONT_MANIFEST_HASH),(manifest,crops.DATASET_HASH)):
        if safety.digest(p)!=h:raise ValueError('frozen manifest changed')
    cache=safety.read(BASE/'cache-train.json');hog=safety.read(BASE/'hog-train.json')
    if not cache['complete'] or not hog['complete']:raise ValueError('old cache incomplete')
    for name,h in cache['hashes'].items():
        if safety.digest(BASE/name)!=h:raise ValueError('old crop cache changed')
    if safety.digest(BASE/'train-hog.npy')!=hog['sha256']:raise ValueError('old HOG changed')
    oldboards=safety.read(BASE/'train-boards.json');oldy=np.load(BASE/'train-y.npy',mmap_mode='r')
    oldx=np.load(BASE/'train-hog.npy',mmap_mode='r')
    if oldx.shape!=(124416,900) or oldx.dtype!=np.float32:raise ValueError('old HOG shape/type')
    import json
    # Only Train records are retained; no holdout image/annotation files opened.
    with manifest.open(encoding='utf-8') as f:records=[r for r in map(json.loads,f) if r['split']=='train']
    rows=board_map(crops.read_csv(src),crops.read_csv(font),records,oldboards,oldy)
    if sum(r['reused_board_index'] is not None for r in rows)!=1536:raise ValueError('reuse count')
    files=[src,font,manifest,BASE/'train-hog.npy',BASE/'train-y.npy',BASE/'train-x.npy',
           BASE/'train-boards.json',BASE/'plan.json',BASE/'cache-train.json',BASE/'hog-train.json',
           BASE/'svm-C1.0.joblib',probe.OUT/'summary.json',probe.OUT/'case/result.json']
    for rel in probe_plan['source_pins']:files.append(ROOT/rel)
    OUT.mkdir(parents=True,exist_ok=True)
    safety.pin(OUT/'boards.json',rows)
    plan={'version':VERSION,'recipe':'A: uint8 grayscale42, no brightness/contrast normalization',
      'crop_version':crops.VERSION,'crop_policy':'inner-cell-crop-v2','boards':9600,'puzzles':1600,
      'shape':[777600,900],'reused_boards':1536,'new_boards':8064,'block_boards':BLOCK_BOARDS,
      'board_order_sha256':safety.digest(OUT/'boards.json'),'parameters':probe.PARAMS,
      'source_pins':{p:safety.digest(ROOT/p) for p in SOURCES},
      'input_pins':{str(p.relative_to(ROOT)):safety.digest(p) for p in files},
      'versions':{p:importlib.metadata.version(p) for p in PACKAGES},
      'cpu_threads':2,'timeouts':TIMEOUTS,'process_cap_GiB':7,'reserve_GiB':2,
      'commit_limit':.85,'memory_sample_seconds':.05,'low_memory_grace_seconds':2,
      'evaluation':'separate approved development comparison; no inference in fit',
      'prior_recipe_pins':probe_plan['source_pins']}
    safety.pin(OUT/'plan.json',plan)
    safety.pin(OUT/'preparation.json',{'status':'PREPARED_NO_FEATURES_CSR_FIT',
      'plan_sha256':safety.digest(OUT/'plan.json'),'board_order_sha256':plan['board_order_sha256']})
    print('PREPARED fulltrain-A 1600; no features/CSR/Fit executed',flush=True)


def verify_plan():
    plan=safety.read(OUT/'plan.json')
    receipt=safety.read(OUT/'preparation.json')
    if receipt['plan_sha256']!=safety.digest(OUT/'plan.json') or receipt['board_order_sha256']!=plan['board_order_sha256']:
        raise ValueError('prepared plan hash changed')
    if (plan['version']!=VERSION or plan['parameters']!=probe.PARAMS or plan['timeouts']!=TIMEOUTS or
        plan['process_cap_GiB']!=7 or plan['reserve_GiB']!=2 or plan['commit_limit']!=.85 or
        plan['shape']!=[777600,900] or plan['block_boards']!=BLOCK_BOARDS):raise ValueError('plan identity')
    for rel,h in {**plan['source_pins'],**plan['input_pins']}.items():
        if safety.digest(ROOT/rel)!=h:raise ValueError('pin changed: '+rel)
    for name,v in plan['versions'].items():
        if importlib.metadata.version(name)!=v:raise ValueError('version changed')
    if safety.digest(OUT/'boards.json')!=plan['board_order_sha256']:raise ValueError('row map changed')
    return plan


def block_identity(rows,plan_hash):
    return {'plan_sha256':plan_hash,'boards':rows,'rows':len(rows)*81,'columns':900}


def checked_block(folder,identity):
    state=safety.read(folder/'complete.json')
    if state['identity']!=identity:raise ValueError('block identity mismatch')
    if set(state['hashes'])!={'hog.npy','labels.npy'}:raise ValueError('block files')
    for name,h in state['hashes'].items():
        if safety.digest(folder/name)!=h:raise ValueError('completed block corrupted: '+name)
    x=np.load(folder/'hog.npy',mmap_mode='r');y=np.load(folder/'labels.npy',mmap_mode='r')
    if x.shape!=(identity['rows'],900) or x.dtype!=np.float32 or y.shape!=(len(x),) or y.dtype!=np.uint8:
        raise ValueError('block shape/type')
    if not np.isfinite(x).all() or int(np.count_nonzero(x))!=state['nnz']:raise ValueError('block values')
    expected=np.array([int(c) for r in identity['boards'] for c in r['puzzle']],np.uint8)
    if not np.array_equal(y,expected):raise ValueError('block labels')
    return state


def verify_reused_values(folder,rows,oldx,oldy):
    values=np.load(Path(folder)/'hog.npy',mmap_mode='r')
    labels=np.load(Path(folder)/'labels.npy',mmap_mode='r')
    for i,r in enumerate(rows):
        previous=r['reused_board_index']
        if previous is not None and (not np.array_equal(values[i*81:(i+1)*81],oldx[previous*81:(previous+1)*81]) or
            not np.array_equal(labels[i*81:(i+1)*81],oldy[previous])):
            raise ValueError('reused features/labels/order differ from original')


def write_feature_block(folder,rows,plan_hash,oldx,oldy,extract):
    """Immutable completed blocks; interruption may discard only an uncommitted block."""
    folder=Path(folder);identity=block_identity(rows,plan_hash)
    if (folder/'complete.json').exists():
        state=checked_block(folder,identity);verify_reused_values(folder,rows,oldx,oldy)
        return state
    folder.mkdir(parents=True,exist_ok=True)
    x=np.empty((len(rows)*81,900),np.float32);y=np.empty(len(rows)*81,np.uint8)
    reused=0
    for j,r in enumerate(rows):
        first=j*81;previous=r['reused_board_index']
        if previous is not None:
            values=oldx[previous*81:(previous+1)*81];labels=oldy[previous]
            reused+=1
        else:values,labels=extract(r)
        expected=np.array(list(map(int,r['puzzle'])),np.uint8)
        if values.shape!=(81,900) or values.dtype!=np.float32 or not np.isfinite(values).all():
            raise ValueError('HOG shape/type/finiteness')
        if not np.array_equal(labels,expected):raise ValueError('board/cell label mismatch')
        x[first:first+81]=values;y[first:first+81]=labels
    # Only this new module's uncommitted files can be replaced, never a completed block.
    for name,values in (('hog.npy',x),('labels.npy',y)):
        temporary=folder/(name+'.partial')
        with temporary.open('wb') as f:np.save(f,values,allow_pickle=False);f.flush();os.fsync(f.fileno())
        os.replace(temporary,folder/name)
    state={'identity':identity,'reused_boards':reused,'extracted_boards':len(rows)-reused,
      'nnz':int(np.count_nonzero(x)), 'hashes':{n:safety.digest(folder/n) for n in ('hog.npy','labels.npy')}}
    safety.atomic(folder/'complete.json',state)
    state=checked_block(folder,identity);verify_reused_values(folder,rows,oldx,oldy)
    return state


def verify_source_pair(r,load_image=False):
    ip=owned_dataset_path(r['image_path']);ap=owned_dataset_path(r['annotation_path'])
    if safety.digest(ip)!=r['image_sha256'] or safety.digest(ap)!=r['annotation_sha256']:raise ValueError('pair hash')
    a=safety.read(ap)
    if any(a[k]!=r[k] for k in ('puzzle_id','split','variant_id','puzzle')) or a['split']!='train':
        raise ValueError('annotation/source identity')
    if a['renderer']['font']['font_id']!=r['font_id']:raise ValueError('annotation font')
    policy=a['renderer']['crop_policy']
    if policy['version']!='inner-cell-crop-v2' or policy['inset_px']!=4:raise ValueError('crop policy')
    cells=a['geometry']['cells']
    if len(cells)!=81:raise ValueError('cell count')
    for i,c in enumerate(cells):
        if (c['row'],c['column'],c['label'],c['is_blank'])!=(i//9+1,i%9+1,int(r['puzzle'][i]),r['puzzle'][i]=='0'):
            raise ValueError('cell labels/order')
    if not load_image:return None
    from PIL import Image
    with Image.open(ip) as image:gray=np.asarray(image.convert('L'))
    return crops.annotation_crops(gray,a)


def features(plan,phase):
    from src.benchmark_recognition import hog_features
    import cv2
    cv2.setNumThreads(1)
    rows=safety.read(OUT/'boards.json');ph=safety.digest(OUT/'plan.json')
    oldx=np.load(BASE/'train-hog.npy',mmap_mode='r');oldy=np.load(BASE/'train-y.npy',mmap_mode='r')
    def extract(r):
        x,y=verify_source_pair(r,True)
        return hog_features(x),y
    states=[]
    for i in range(0,len(rows),BLOCK_BOARDS):
        group=rows[i:i+BLOCK_BOARDS];folder=OUT/'features'/f'{i//BLOCK_BOARDS:04d}'
        if not (folder/'complete.json').exists():
            for r in group:
                if r['reused_board_index'] is not None:verify_source_pair(r)
        state=write_feature_block(folder,group,ph,oldx,oldy,extract);states.append(state)
        phase('feature_block',{'boards_complete':i+len(group),'total':len(rows)})
        print(f'features {i+len(group)}/{len(rows)}',flush=True)
    finish_features(plan,states)


def finish_features(plan,states):
    if sum(s['reused_boards'] for s in states)!=1536 or sum(s['extracted_boards'] for s in states)!=8064:
        raise ValueError('reuse/extraction accounting')
    counts=np.zeros(10,np.int64);pins={}
    for i in range(len(states)):
        folder=OUT/'features'/f'{i:04d}';y=np.load(folder/'labels.npy',mmap_mode='r')
        counts+=np.bincount(y,minlength=10);pins[f'{i:04d}']=safety.digest(folder/'complete.json')
    if counts.sum()!=777600 or np.any(counts<=0):raise ValueError('full class support')
    safety.pin(OUT/'features-complete.json',{'status':'FEATURES_COMPLETE','plan_sha256':safety.digest(OUT/'plan.json'),
      'blocks':pins,'shape':plan['shape'],'nnz':sum(s['nnz'] for s in states),'class_counts':counts.tolist(),
      'class_weights':(counts.sum()/(10*counts)).tolist(),'reused_boards':1536,'extracted_boards':8064})


def verify_features(plan):
    state=safety.read(OUT/'features-complete.json');rows=safety.read(OUT/'boards.json')
    if state['plan_sha256']!=safety.digest(OUT/'plan.json') or state['shape']!=plan['shape']:
        raise ValueError('features completion identity')
    expected={f'{i//BLOCK_BOARDS:04d}' for i in range(0,len(rows),BLOCK_BOARDS)}
    if set(state['blocks'])!=expected:raise ValueError('missing/extra blocks')
    nnz=0;counts=np.zeros(10,np.int64)
    oldx=np.load(BASE/'train-hog.npy',mmap_mode='r');oldy=np.load(BASE/'train-y.npy',mmap_mode='r')
    for name,h in state['blocks'].items():
        folder=OUT/'features'/name
        if safety.digest(folder/'complete.json')!=h:raise ValueError('block marker changed')
        i=int(name)*BLOCK_BOARDS
        part=checked_block(folder,block_identity(rows[i:i+BLOCK_BOARDS],state['plan_sha256']))
        verify_reused_values(folder,rows[i:i+BLOCK_BOARDS],oldx,oldy)
        nnz+=part['nnz'];counts+=np.bincount(np.load(folder/'labels.npy',mmap_mode='r'),minlength=10)
    if nnz!=state['nnz'] or counts.tolist()!=state['class_counts'] or not np.array_equal(
        counts.sum()/(10*counts),np.array(state['class_weights'])):raise ValueError('feature totals')
    return state


class BlockSource:
    """Array-like reader: only requested <=486 rows materialized, no global Dense32/64."""
    ndim=2
    dtype=np.dtype('float32')
    def __init__(self,folder,shape,block_rows):self.folder=Path(folder);self.shape=tuple(shape);self.block_rows=block_rows
    def __len__(self):return self.shape[0]
    def __getitem__(self,key):
        if not isinstance(key,slice) or key.step not in (None,1):raise ValueError('bounded row slices only')
        first,stop,_=key.indices(len(self))
        if stop-first>486:raise ValueError('unbounded dense request')
        result=np.empty((stop-first,self.shape[1]),np.float32)
        pos=first
        while pos<stop:
            index=pos//self.block_rows;offset=pos%self.block_rows
            data=np.load(self.folder/f'{index:04d}'/'hog.npy',mmap_mode='r')
            take=min(stop-pos,len(data)-offset)
            if take<=0:raise ValueError('feature block hole')
            result[pos-first:pos-first+take]=data[offset:offset+take];pos+=take;del data
        return result


def budget(rows,nnz):
    csr_bytes=12*nnz+4*(rows+1);native=16*(nnz+2*rows)+8*rows
    return {'rows':rows,'nnz':nnz,'CSR_bytes':csr_bytes,'native_node_bytes':native,
      'no_extra_CSR_tree_bytes':csr_bytes+native+int(.5*G),
      'extra_CSR_tree_bytes':2*csr_bytes+native+int(.5*G),
      'recommended_free_bytes':csr_bytes+native+int(2.8*G),'reserve_bytes':2*G}


def build_csr(plan,attempt,phase):
    state=verify_features(plan);parent=OUT/'csr'/attempt
    if (OUT/'csr-complete.json').exists():return verify_csr(plan)
    if (parent/'completion.json').exists():result=csr.check_complete(parent,plan['shape'])
    else:
        if parent.exists() and any(parent.iterdir()):raise ValueError('partial CSR retained; use another --attempt')
        source=BlockSource(OUT/'features',plan['shape'],BLOCK_BOARDS*81)
        labels_path=OUT/'full-labels.npy'
        if labels_path.exists():
            labels=np.load(labels_path,mmap_mode='r')
        else:
            temporary=OUT/'full-labels.npy.partial'
            labels=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.uint8,shape=(plan['shape'][0],))
            for i in range(len(state['blocks'])):
                y=np.load(OUT/'features'/f'{i:04d}'/'labels.npy',mmap_mode='r');start=i*BLOCK_BOARDS*81
                labels[start:start+len(y)]=y
            labels.flush();del labels;os.replace(temporary,labels_path)
            labels=np.load(labels_path,mmap_mode='r')
        # Always verify small label buffer; an interrupted initial label write cannot be trusted.
        expected=np.array([int(c) for r in safety.read(OUT/'boards.json') for c in r['puzzle']],np.uint8)
        if labels.shape!=expected.shape or not np.array_equal(labels,expected):
            raise ValueError('label assembly incomplete/corrupt; retain for review')
        result=csr.build(source,labels,parent,state['nnz'],phase,486)
    safety.pin(OUT/'csr-complete.json',{'status':'CSR_COMPLETE','plan_sha256':safety.digest(OUT/'plan.json'),
      'features_complete_sha256':safety.digest(OUT/'features-complete.json'),
      'array_relative':str(parent.relative_to(OUT)),'completion_sha256':safety.digest(parent/'completion.json'),
      'budget':budget(plan['shape'][0],result['nnz'])})
    return verify_csr(plan)


def verify_csr(plan):
    record=safety.read(OUT/'csr-complete.json')
    if (record['plan_sha256']!=safety.digest(OUT/'plan.json') or
        record['features_complete_sha256']!=safety.digest(OUT/'features-complete.json')):raise ValueError('CSR identity')
    folder=(OUT/record['array_relative']).resolve()
    if not folder.is_relative_to((OUT/'csr').resolve()):raise ValueError('CSR path')
    if safety.digest(folder/'completion.json')!=record['completion_sha256']:raise ValueError('CSR completion changed')
    result=csr.check_complete(folder,plan['shape'])
    if record['budget']!=budget(plan['shape'][0],result['nnz']):raise ValueError('CSR budget changed')
    return record


def fit_core(x,y,parameters,model_factory,phase):
    """Injectable for tiny fake-estimator tests, real Fit only in guarded worker."""
    from sklearn.utils.class_weight import compute_class_weight
    from sklearn.utils.validation import validate_data
    counts=np.bincount(y,minlength=10)
    if len(counts)!=10 or np.any(counts<=0):raise ValueError('Train class support')
    weights=compute_class_weight('balanced',classes=np.arange(10),y=y)
    if not np.array_equal(weights,len(y)/(10*counts)):raise ValueError('class weight rule')
    model=model_factory(**parameters)
    phase('validation_started',{})
    xv,yv=validate_data(model,x,y,accept_sparse='csr',dtype=np.float64,order='C',accept_large_sparse=False)
    sharing=probe.sharing(x,xv)
    if any(v is False for v in sharing.values()) or not np.array_equal(y,yv):
        raise ValueError('unexpected full validation copy/order change; stop before Fit')
    phase('fit_started',{'sharing':sharing,'class_counts':counts.tolist(),'balanced_weights':weights.tolist()})
    start=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model.fit(xv,yv)
    elapsed=time.perf_counter()-start
    records=[{'category':type(w.message).__name__,'message':str(w.message)} for w in caught]
    converged=int(model.n_iter_)<parameters['max_iter'] and not any(w['category']=='ConvergenceWarning' for w in records)
    if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all():raise ValueError('nonfinite model')
    phase('fit_finished',{'fit_seconds':elapsed,'iterations':int(model.n_iter_),'warnings':records})
    return model,{'fit_seconds':elapsed,'iterations':int(model.n_iter_),'warnings':records,
      'converged':converged,'class_counts':counts.tolist(),'class_weights':weights.tolist(),
      'sharing':sharing,'status':'TRAINING_COMPLETE_NOT_SELECTED' if converged else 'TRAINING_REVIEW_REQUIRED'}


def fit_model(plan,phase):
    import joblib
    from sklearn.svm import LinearSVC
    from threadpoolctl import threadpool_limits
    record=verify_csr(plan);folder=OUT/record['array_relative']
    model_path=OUT/'model/svm-C1.0-fulltrain.joblib';status_path=OUT/'fit-complete.json'
    if status_path.exists():
        state=safety.read(status_path)
        if (state['plan_sha256']!=safety.digest(OUT/'plan.json') or state['csr_sha256']!=safety.digest(OUT/'csr-complete.json') or
            safety.digest(model_path)!=state['model_sha256']):raise ValueError('saved full model changed')
        if state['status']!='TRAINING_COMPLETE_NOT_SELECTED':raise ValueError('completed Fit needs convergence review')
        return state
    model_path.parent.mkdir(exist_ok=True)
    if any(model_path.parent.iterdir()):raise ValueError('unfinished Fit retained; no automatic retraining')
    safety.pin(model_path.parent/'started.json',{'plan_sha256':safety.digest(OUT/'plan.json')})
    x,owners,shares=csr.open_shared(folder,plan['shape']);y=np.load(folder/'labels.npy',mmap_mode='r')
    phase('CSR_bound',{'shares_memory':shares})
    classes=safety.read(OUT/'features-complete.json')
    if np.bincount(y,minlength=10).tolist()!=classes['class_counts']:raise ValueError('CSR class counts')
    with threadpool_limits(limits=2):model,result=fit_core(x,y,plan['parameters'],LinearSVC,phase)
    if not np.array_equal(model.classes_,np.arange(10)) or model.get_params()!=plan['parameters']:
        raise ValueError('trained model contract')
    temporary=model_path.with_suffix('.partial');joblib.dump(model,temporary);os.replace(temporary,model_path)
    result.update(plan_sha256=safety.digest(OUT/'plan.json'),csr_sha256=safety.digest(OUT/'csr-complete.json'),
      model_sha256=safety.digest(model_path),feature_extraction=False,evaluation=False,final_model=False)
    safety.pin(status_path,result)
    return result


def worker(action,attempt,run_index):
    if os.environ.get('SUDOKU_FULLTRAIN_WORKER')!='1':raise ValueError('supervised local worker required')
    plan=verify_plan();folder=OUT/'operations'/action/attempt/'runs'/run_index
    if not folder.is_dir():raise ValueError('supervisor run directory absent')
    started=time.perf_counter();cpu=psutil.Process().cpu_times()
    phases=[]
    def phase(name,details):
        m=psutil.Process().memory_info();phases.append({'phase':name,'details':details,'monotonic_seconds':time.perf_counter(),
          'elapsed_seconds':time.perf_counter()-started,'rss_bytes':m.rss,'private_bytes':getattr(m,'private',m.rss)})
        safety.atomic(folder/'phases.json',phases)
    phase('worker_started',{})
    if action=='features':features(plan,phase);completion=OUT/'features-complete.json'
    elif action=='csr':build_csr(plan,attempt,phase);completion=OUT/'csr-complete.json'
    else:fit_model(plan,phase);completion=OUT/'fit-complete.json'
    now=psutil.Process().cpu_times()
    safety.atomic(folder/'result.json',{'action':action,'plan_sha256':safety.digest(OUT/'plan.json'),
      'completion':str(completion.relative_to(OUT)),'completion_sha256':safety.digest(completion),
      'wall_seconds':time.perf_counter()-started,'cpu_seconds':now.user+now.system-cpu.user-cpu.system})


def projected(action,plan):
    if action=='features':return int(.75*G)
    state=verify_features(plan)
    b=budget(plan['shape'][0],state['nnz'])
    if action=='csr':return b['CSR_bytes']+int(.6*G)
    record=verify_csr(plan)
    if record['budget']!=b:raise ValueError('budget source mismatch')
    return b['no_extra_CSR_tree_bytes']


def preflight(projected_bytes,sample,own_bytes):
    effective=min(7*G,max(0,own_bytes+sample['available_bytes']-2*G))
    safe=(sample['available_bytes']>=2*G and projected_bytes<effective and
          sample['commit_ratio'] is not None and sample['commit_ratio']<.85)
    return safe,effective


def ram():
    plan=verify_plan();record=verify_csr(plan);system=safety.system_sample();p=psutil.Process().memory_info()
    ok,cap=preflight(record['budget']['no_extra_CSR_tree_bytes'],system,max(p.rss,getattr(p,'private',p.rss)))
    print(__import__('json').dumps({'status':'RAM_GATE_PASS_NOT_TRAINING' if ok else 'NOT_STARTED_SAFETY_GATE',
      'system':system,'budget':record['budget'],'effective_cap_bytes':cap},indent=2),flush=True)
    return ok


def supervise(action,attempt):
    if not attempt or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in attempt):
        raise ValueError('simple versioned attempt required')
    started=time.perf_counter();plan=verify_plan()
    completion=OUT/({'features':'features-complete.json','csr':'csr-complete.json','fit':'fit-complete.json'}[action])
    if completion.exists():
        if action=='features':verify_features(plan)
        elif action=='csr':verify_csr(plan)
        else:fit_model(plan,lambda *_:None)
        print(f'VERIFIED REUSED fulltrain {action}',flush=True);return True
    estimate=projected(action,plan);sample=safety.system_sample();own=psutil.Process().memory_info()
    ok,cap=preflight(estimate,sample,max(own.rss,getattr(own,'private',own.rss)))
    folder=OUT/'operations'/action/attempt;folder.mkdir(parents=True,exist_ok=True)
    cfg={'action':action,'attempt':attempt,'plan_sha256':safety.digest(OUT/'plan.json'),'projected_bytes':estimate}
    safety.pin(folder/'config.json',cfg)
    # Features alone are block-resumable; retain each supervisor history without overwriting it.
    logs=folder/'runs';logs.mkdir(exist_ok=True);run_dir=logs/f'{len(list(logs.iterdir())):04d}';run_dir.mkdir()
    if not ok:
        safety.atomic(run_dir/'supervisor.json',{'status':'NOT_STARTED_SAFETY_GATE','system':sample,
          'projected_bytes':estimate,'effective_cap_bytes':cap});print('NOT_STARTED_SAFETY_GATE');return False
    if action=='fit' and (OUT/'model').exists() and any((OUT/'model').iterdir()):
        raise ValueError('interrupted Fit retained; owner review required, no automatic retry')
    policy=safety.Safety(cap,2*G,TIMEOUTS[action]);env=os.environ.copy();env['SUDOKU_FULLTRAIN_WORKER']='1'
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):env[k]='2'
    child=None;samples=[];reason=None;status='FAILED';error=None;clock=time.perf_counter()
    with (run_dir/'worker.log').open('w',encoding='utf-8') as log:
        try:
            child=subprocess.Popen([sys.executable,'-B','-u','-m','src.svm_fulltrain','_worker',action,'--attempt',attempt,
              '--run-index',run_dir.name],
              cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            last_progress=-1
            while child.poll() is None:
                elapsed=time.perf_counter()-clock;rss,private,missing=safety.process_sample(os.getpid());system=safety.system_sample()
                samples.append({'elapsed_seconds':elapsed,'monotonic_seconds':time.perf_counter(),
                  'tree_rss_bytes':rss,'tree_private_bytes':private,'unreadable_process':missing,**system})
                reason='unreadable_process_memory' if missing else policy.reason(elapsed,rss,private,system)
                if reason:safety.terminate_child(child);status='STOPPED_SAFETY_LIMIT';break
                if int(elapsed//30)!=last_progress:
                    last_progress=int(elapsed//30);print(f'{action}: {elapsed:.0f}s RSS={rss/2**20:.1f}MiB',flush=True)
                time.sleep(.05)
            if not reason:
                if child.returncode!=0:raise RuntimeError('worker failed; inspect retained worker.log')
                result=safety.read(run_dir/'result.json')
                if (result['plan_sha256']!=cfg['plan_sha256'] or result['action']!=action or
                    safety.digest(completion)!=result['completion_sha256']):raise ValueError('worker completion hash')
                if action=='features':verify_features(plan)
                elif action=='csr':verify_csr(plan)
                else:
                    fit_model(plan,lambda *_:None)
                    if safety.read(completion)['status']!='TRAINING_COMPLETE_NOT_SELECTED':
                        raise ValueError('training convergence needs review')
                status='COMPLETE'
        except BaseException as exc:
            error=type(exc).__name__+': '+str(exc)
            if child is not None:safety.terminate_child(child)
            raise
        finally:
            safety.atomic(run_dir/'supervisor.json',{'status':status,'reason':reason,'error':error,'config':cfg,
              'samples':samples,'wall_seconds':time.perf_counter()-clock,'effective_cap_bytes':cap,
              'timeout_seconds':TIMEOUTS[action],'peak_tree_RSS_bytes':max((s['tree_rss_bytes'] for s in samples),default=0),
              'peak_tree_private_bytes':max((s['tree_private_bytes'] for s in samples),default=0)})
    verify_plan()
    print(f'COMPLETE fulltrain {action} 1600' if status=='COMPLETE' else status,flush=True)
    return status=='COMPLETE'


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('prepare');sub.add_parser('ram')
    for action in ('features','csr','fit'):
        s=sub.add_parser(action);s.add_argument('--authorized-local-run',action='store_true');s.add_argument('--attempt',default='v1')
    w=sub.add_parser('_worker');w.add_argument('action',choices=TIMEOUTS);w.add_argument('--attempt',required=True)
    w.add_argument('--run-index',required=True)
    a=p.parse_args()
    if a.command=='prepare':prepare()
    elif a.command=='ram':
        if not ram():raise SystemExit(2)
    elif a.command=='_worker':worker(a.action,a.attempt,a.run_index)
    else:
        if not a.authorized_local_run:p.error('explicit owner-local authorization flag required')
        if not supervise(a.command,a.attempt):raise SystemExit(2)


if __name__=='__main__':main()
