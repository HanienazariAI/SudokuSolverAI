"""One owner-local CSR equivalence/resource fit, never retrain Dense reference."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

import numpy as np
import psutil
from src import svm_memory_benchmark as safety
from src import svm_csr_tools as tools
from src import csr64_blocks

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/stage5c'
OUT=ROOT/'artifacts/svm-csr-fit256-v1'
VERSION='csr256-dense-reference-equivalence-v1'
MODEL_SHA='90df9a6eb3b65c1a057df961e4a7706f655f35657f6940d528c748a2efc9464b'
PARAMS={'C':1.0,'class_weight':'balanced','dual':False,'fit_intercept':True,'intercept_scaling':1,
        'loss':'squared_hinge','max_iter':2000,'multi_class':'ovr','penalty':'l2',
        'random_state':20261124,'tol':.0001,'verbose':0}
SOURCES=('src/svm_csr_fit.py','src/svm_memory_benchmark.py','src/csr64_blocks.py','src/svm_csr_tools.py')
RESULT_FILES=('csr-C1.0.joblib','validation-margins.npy','validation-predictions.npy',
              'prediction-differences.json','comparison.json','phases.json')
GiB=2**30


def source_pins():return {p:safety.digest(ROOT/p) for p in SOURCES}


def prediction_payload_hash(values):
    """Stage 5C metadata hashes int8 array content, not the .npy container."""
    return hashlib.sha256(np.asarray(values,dtype=np.int8).tobytes()).hexdigest()


def difference(new,reference,rtol=1e-6,atol=1e-8):
    new=np.asarray(new);reference=np.asarray(reference)
    if new.shape!=reference.shape or not np.isfinite(new).all() or not np.isfinite(reference).all():
        return {'within_tolerance':False,'reason':'shape_or_finiteness_mismatch'}
    delta=np.abs(new-reference);scale=atol+rtol*np.abs(reference)
    return {'within_tolerance':bool(np.all(delta<=scale)),'max_absolute_difference':float(delta.max(initial=0)),
            'max_scaled_tolerance_ratio':float((delta/scale).max(initial=0)),
            'relative_l2_difference':float(np.linalg.norm(new-reference)/max(np.linalg.norm(reference),atol))}


def sharing(original,validated):
    return {name:bool(np.shares_memory(getattr(original,name),getattr(validated,name)))
            if len(getattr(original,name)) else None for name in ('data','indices','indptr')}


def prepare():
    """Metadata and hashes only. Load reference parameters, never fit/predict."""
    import joblib
    folder,_=tools.verify_plan('build');case=folder/'case';supervisor=safety.read(case/'supervisor.json')
    summary=safety.read(folder/'summary.json');result=safety.read(case/'result.json')
    if (summary['status']!='CSR64_BUILD_VERIFIED' or supervisor['status']!='CSR64_BUILD_VERIFIED' or
        summary['supervisor_sha256']!=safety.digest(case/'supervisor.json') or
        supervisor['result_sha256']!=safety.digest(case/'result.json')):raise ValueError('unverified builder output')
    arrays=csr64_blocks.check_complete(case/'arrays',(124416,900))
    if arrays!=result['arrays']:raise ValueError('array metadata mismatch')
    if safety.digest(BASE/'svm-C1.0.joblib')!=MODEL_SHA:raise ValueError('reference model changed')
    ref=joblib.load(BASE/'svm-C1.0.joblib')
    if ref.get_params()!=PARAMS or ref.n_features_in_!=900 or ref.classes_.tolist()!=list(range(10)):
        raise ValueError('reference settings/class order changed')
    baseline=safety.read(BASE/'svm-C1.0.json');pred=np.load(BASE/'svm-C1.0.predictions.npy',mmap_mode='r')
    if (not baseline['complete'] or baseline['model_sha256']!=MODEL_SHA or not baseline['converged'] or
        pred.shape!=(97200,) or pred.dtype!=np.int8 or prediction_payload_hash(pred)!=baseline['prediction_sha256']):
        raise ValueError('reference validation predictions changed')
    val=safety.read(BASE/'hog-validation.json');cache=safety.read(BASE/'cache-validation.json')
    if not val['complete'] or not cache['complete']:raise ValueError('existing Validation cache incomplete')
    files={str((BASE/'validation-hog.npy').relative_to(ROOT)):val['sha256'],
           str((BASE/'validation-y.npy').relative_to(ROOT)):cache['hashes']['validation-y.npy']}
    for name,value in files.items():
        if safety.digest(ROOT/name)!=value:raise ValueError('Validation hash mismatch')
    vx=np.load(BASE/'validation-hog.npy',mmap_mode='r');vy=np.load(BASE/'validation-y.npy',mmap_mode='r')
    if vx.shape!=(97200,900) or vx.dtype!=np.float32 or vy.shape!=(1200,81) or vy.dtype!=np.uint8:
        raise ValueError('Validation cache shape/dtype mismatch')
    y=np.load(case/'arrays/labels.npy',mmap_mode='r');original_y=np.load(BASE/'train-y.npy',mmap_mode='r').reshape(-1)
    if not np.array_equal(y,original_y):raise ValueError('Train labels differ')
    counts=np.bincount(y,minlength=10)
    if not np.all(counts>0) or len(counts)!=10:raise ValueError('unexpected Train classes')
    for name in csr64_blocks.FILES:files[str((case/'arrays'/name).relative_to(ROOT))]=arrays['files_sha256'][name]
    for p in (BASE/'svm-C1.0.joblib',BASE/'svm-C1.0.json',BASE/'svm-C1.0.predictions.npy',BASE/'plan.json',
              BASE/'hog-validation.json',BASE/'cache-validation.json',BASE/'train-y.npy',
              case/'arrays/completion.json',case/'result.json',case/'supervisor.json',folder/'summary.json',folder/'board-order.json'):
        files[str(p.relative_to(ROOT))]=safety.digest(p)
    OUT.mkdir(parents=True,exist_ok=True)
    plan={'version':VERSION,'source_pins':source_pins(),'input_pins':files,
          'versions':{p:importlib.metadata.version(p) for p in ('numpy','scipy','scikit-learn','joblib','psutil')},
          'array_relative':str((case/'arrays').relative_to(ROOT)),'parameters':PARAMS,
          'reference_model_sha256':MODEL_SHA,'reference_prediction_payload_sha256':baseline['prediction_sha256'],
          'rtol':1e-6,'atol':1e-8,'threads':2,
          'train_class_counts':counts.tolist(),'balanced_class_weights':(len(y)/(10*counts)).tolist(),
          'reference_iterations':int(ref.n_iter_),'train_shape':[124416,900],'validation_shape':[97200,900],
          'prediction_batch_rows':972,'process_cap_GiB':7,'reserve_GiB':2,
          'worker_seconds':120,'invocation_seconds':300,
          'scope':'same 256 Train A-recipe; full existing Validation for numerical equivalence only; no Test'}
    safety.pin(OUT/'plan.json',plan)
    safety.pin(OUT/'preparation.json',{'status':'PREPARED_NO_FIT_OR_PREDICTION','plan_sha256':safety.digest(OUT/'plan.json')})
    print('FIT PREPARATION PASS; no training or prediction executed.')


def verify_plan():
    plan=safety.read(OUT/'plan.json')
    if safety.digest(OUT/'plan.json')!=safety.read(OUT/'preparation.json')['plan_sha256']:
        raise ValueError('fit plan changed')
    if (plan['version']!=VERSION or plan['source_pins']!=source_pins() or plan['parameters']!=PARAMS or
        [plan[k] for k in ('process_cap_GiB','reserve_GiB','worker_seconds','invocation_seconds')]!=[7,2,120,300]):
        raise ValueError('implementation/estimator/safety identity changed')
    for rel,value in plan['input_pins'].items():
        if safety.digest(ROOT/rel)!=value:raise ValueError('input changed: '+rel)
    for name,value in plan['versions'].items():
        if importlib.metadata.version(name)!=value:raise ValueError('dependency changed')
    tools.verify_plan('build')
    return plan


def fit_compare(plan,folder,reference,estimator,x,y,validation_x,validation_y,reference_predictions,validate,save,phase):
    """Testable experiment core. Tests inject preset fake estimators, never train."""
    folder=Path(folder)
    if estimator.get_params()!=plan['parameters'] or reference.get_params()!=plan['parameters']:
        raise ValueError('estimator configuration differs')
    counts=np.bincount(y,minlength=10)
    if counts.tolist()!=plan['train_class_counts']:raise ValueError('Train class counts changed')
    weights=len(y)/(len(counts)*counts)
    if not np.array_equal(weights,np.array(plan['balanced_class_weights'])):raise ValueError('class weights changed')
    phase('before_input_validation',{'balanced_class_weights':weights.tolist()})
    xv,yv=validate(estimator,x,y)
    shared=sharing(x,xv);phase('after_input_validation',{'CSR_sharing':shared,'data_dtype':str(xv.data.dtype),
         'index_dtype':str(xv.indices.dtype),'label_dtype':str(yv.dtype),'label_shares':bool(np.shares_memory(y,yv))})
    if not np.array_equal(y,yv):raise ValueError('validation reordered labels')
    phase('fit_started',{})
    started=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');estimator.fit(xv,yv)
    fit_seconds=time.perf_counter()-started
    warning_records=[{'category':type(w.message).__name__,'message':str(w.message)} for w in caught]
    phase('fit_finished',{'fit_seconds':fit_seconds,'iterations':int(estimator.n_iter_),'warnings':warning_records})
    # Dense reference is NEVER fit or asked to predict.
    classes_equal=bool(np.array_equal(estimator.classes_,reference.classes_))
    coefs=difference(estimator.coef_,reference.coef_,plan['rtol'],plan['atol'])
    intercepts=difference(estimator.intercept_,reference.intercept_,plan['rtol'],plan['atol'])
    converged=bool(int(estimator.n_iter_)<plan['parameters']['max_iter'] and
                   not any(w['category']=='ConvergenceWarning' for w in warning_records))
    # Persist the new probe separately even if comparison later needs review.
    model_path=folder/'csr-C1.0.joblib';save(estimator,model_path)
    phase('model_saved',{'model_sha256':safety.digest(model_path)})
    n=len(validation_x);old=np.asarray(reference_predictions).reshape(-1);truth=np.asarray(validation_y).reshape(-1)
    if old.shape!=(n,) or truth.shape!=(n,) or n%81:raise ValueError('Validation output membership mismatch')
    margins=np.lib.format.open_memmap(folder/'validation-margins.npy',mode='w+',dtype=np.float64,shape=(n,10))
    predictions=np.lib.format.open_memmap(folder/'validation-predictions.npy',mode='w+',dtype=np.int8,shape=(n,))
    phase('new_model_Validation_inference_started',{})
    for first in range(0,n,plan['prediction_batch_rows']):
        stop=min(n,first+plan['prediction_batch_rows']);values=estimator.decision_function(validation_x[first:stop])
        if values.shape!=(stop-first,10) or not np.isfinite(values).all():raise ValueError('invalid new-model margins')
        margins[first:stop]=values;predictions[first:stop]=estimator.classes_[values.argmax(1)]
    margins.flush();predictions.flush()
    disagreements=np.flatnonzero(predictions!=old)
    prediction_agreement=not len(disagreements)
    practical={'prediction_agreement':prediction_agreement,'different_cells':int(len(disagreements)),
               'different_boards':int((predictions.reshape(-1,81)!=old.reshape(-1,81)).any(1).sum()),
               'new_cell_accuracy':float((predictions==truth).mean()),
               'old_cell_accuracy':float((old==truth).mean()),
               'new_exact_boards':int((predictions.reshape(-1,81)==truth.reshape(-1,81)).all(1).sum()),
               'old_exact_boards':int((old.reshape(-1,81)==truth.reshape(-1,81)).all(1).sum()),
               'boards':n//81}
    changes=[{'feature_row':int(i),'board_index':int(i//81),'cell_index':int(i%81),
              'true':int(truth[i]),'reference':int(old[i]),'new':int(predictions[i])} for i in disagreements]
    safety.atomic(folder/'prediction-differences.json',changes)
    del predictions,margins
    phase('new_model_Validation_inference_finished',practical)
    accepted=classes_equal and converged and coefs['within_tolerance'] and intercepts['within_tolerance'] and prediction_agreement
    result={'status':'EQUIVALENCE_PASS' if accepted else 'COMPARISON_REVIEW_REQUIRED',
            'fit_seconds':fit_seconds,'converged':converged,'new_iterations':int(estimator.n_iter_),
            'reference_iterations':int(reference.n_iter_),'classes_equal':classes_equal,
            'coefficient_comparison':coefs,'intercept_comparison':intercepts,'practical_comparison':practical,
            'external_validation_sharing':shared,'warnings':warning_records,
            'dense_reference_retrained':False,'dense_reference_predictions_reexecuted':False,
            'diagnostic_only_not_final_model':True}
    safety.atomic(folder/'comparison.json',result)
    return result


def worker(config_path,folder):
    if os.environ.get('SUDOKU_CSR_FIT_WORKER')!='1':raise ValueError('guarded owner-local supervisor required')
    import joblib
    from sklearn.svm import LinearSVC
    from sklearn.utils.validation import validate_data
    from threadpoolctl import threadpool_limits
    cfg=safety.read(config_path);plan=cfg['plan'];folder=Path(folder);started=time.perf_counter()
    cpu0=psutil.Process().cpu_times();phases=[]
    def phase(name,details):
        m=psutil.Process().memory_info();phases.append({'phase':name,'elapsed_seconds':time.perf_counter()-started,
             'monotonic_seconds':time.perf_counter(),
             'rss_bytes':m.rss,'private_bytes':getattr(m,'private',m.rss),'details':details})
        safety.atomic(folder/'phases.json',phases)
    phase('libraries_loaded',{})
    x,owners,shares=csr64_blocks.open_shared(ROOT/plan['array_relative'],plan['train_shape'])
    y=np.load(ROOT/plan['array_relative']/'labels.npy',mmap_mode='r')
    reference=joblib.load(BASE/'svm-C1.0.joblib');estimator=LinearSVC(**plan['parameters'])
    vx=np.load(BASE/'validation-hog.npy',mmap_mode='r');vy=np.load(BASE/'validation-y.npy',mmap_mode='r')
    oldpred=np.load(BASE/'svm-C1.0.predictions.npy',mmap_mode='r')
    phase('CSR_bound',{'shares_memory':shares,'logical_CSR_bytes':int(x.data.nbytes+x.indices.nbytes+x.indptr.nbytes)})
    def validate(model,a,b):
        return validate_data(model,a,b,accept_sparse='csr',dtype=np.float64,order='C',accept_large_sparse=False)
    with threadpool_limits(limits=2):
        result=fit_compare(plan,folder,reference,estimator,x,y,vx,vy,oldpred,validate,joblib.dump,phase)
    cpu1=psutil.Process().cpu_times()
    files={name:safety.digest(folder/name) for name in RESULT_FILES}
    safety.atomic(folder/'result.json',{'status':result['status'],'config':cfg,'comparison':result,'files_sha256':files,
          'wall_seconds':time.perf_counter()-started,'cpu_seconds':cpu1.user+cpu1.system-cpu0.user-cpu0.system,
          'probe_training':True,'dense_reference_retrained':False,'new_feature_extraction':False})


def projection(plan):
    n,d=plan['train_shape'];nnz=25678494;csr=nnz*12+(n+1)*4
    native=(nnz+2*n)*16+n*8
    return 2*csr+native+97200*900*4+plan['prediction_batch_rows']*900*8+int(.3*GiB)


def run():
    started=time.perf_counter();plan=verify_plan();folder=OUT/'case';folder.mkdir(exist_ok=True)
    projected=projection(plan)
    cfg={'plan':plan,'preflight_projected_tree_bytes':projected};safety.pin(folder/'config.json',cfg)
    if (folder/'supervisor.json').exists():
        previous=safety.read(folder/'supervisor.json')
        if previous['status']!='EQUIVALENCE_PASS':raise ValueError('previous stop/difference requires review')
        if previous['config']!=cfg or safety.digest(folder/'result.json')!=previous['result_sha256']:
            raise ValueError('completed fit identity/hash mismatch')
        result=safety.read(folder/'result.json')
        if set(result['files_sha256'])!=set(RESULT_FILES):raise ValueError('missing completed Fit artifacts')
        for name,value in result['files_sha256'].items():
            if safety.digest(folder/name)!=value:raise ValueError('completed fit artifact corrupted')
        print('VERIFIED COMPLETE REUSED csr-fit256');return True
    if any(p.name!='config.json' for p in folder.iterdir()):raise ValueError('unfinished Fit evidence retained; no automatic restart')
    initial=safety.system_sample();own=psutil.Process().memory_info()
    effective=min(7*GiB,max(0,max(own.rss,getattr(own,'private',own.rss))+initial['available_bytes']-2*GiB))
    if (initial['available_bytes']<2*GiB or projected>=effective or
        initial['commit_ratio'] is not None and initial['commit_ratio']>=.85):
        safety.atomic(folder/'supervisor.json',{'status':'NOT_STARTED_SAFETY_GATE','config':cfg,'initial_system':initial,
                                             'effective_cap_bytes':effective});print('NOT_STARTED_SAFETY_GATE');return False
    timeout=min(120,300-(time.perf_counter()-started))
    if timeout<=0:raise TimeoutError('Fit invocation time budget exhausted during preflight')
    policy=safety.Safety(effective,2*GiB,timeout);env=os.environ.copy();env['SUDOKU_CSR_FIT_WORKER']='1'
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):env[name]='2'
    child=None;samples=[];status='FAILED';reason=error=None;start=time.perf_counter()
    with (folder/'worker.log').open('w',encoding='utf-8') as log:
        try:
            child=subprocess.Popen([sys.executable,'-B','-u','-m','src.svm_csr_fit','_worker',
                       '--config',str(folder/'config.json'),'--output',str(folder)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                elapsed=time.perf_counter()-start;rss,private,missing=safety.process_sample(os.getpid());system=safety.system_sample()
                samples.append({'elapsed_seconds':elapsed,'monotonic_seconds':time.perf_counter(),
                                'tree_rss_bytes':rss,'tree_private_bytes':private,
                                'unreadable_process':missing,**system})
                reason='unreadable_process_memory' if missing else policy.reason(elapsed,rss,private,system)
                if reason:safety.terminate_child(child);status='STOPPED_SAFETY_LIMIT';break
                time.sleep(.05)
            if reason is None:
                if child.returncode!=0:raise RuntimeError('Fit worker failed; preserve worker.log')
                result=safety.read(folder/'result.json')
                if (result['config']!=cfg or result['status'] not in ('EQUIVALENCE_PASS','COMPARISON_REVIEW_REQUIRED') or
                    set(result['files_sha256'])!=set(RESULT_FILES)):raise ValueError('Fit worker output identity/completeness mismatch')
                for name,value in result['files_sha256'].items():
                    if safety.digest(folder/name)!=value:raise ValueError('Fit worker output hash mismatch')
                status=result['status']
        except BaseException as exc:
            error=type(exc).__name__+': '+str(exc)
            if child is not None:safety.terminate_child(child)
            raise
        finally:
            # Join stages AFTER the child closes its files, avoiding Windows
            # read-vs-atomic-replace races on the live phase log.
            phases=safety.read(folder/'phases.json') if (folder/'phases.json').exists() else []
            by_phase={}
            for sample in samples:
                active=[p for p in phases if p['monotonic_seconds']<=sample['monotonic_seconds']]
                sample['phase']=active[-1]['phase'] if active else 'startup'
                stats=by_phase.setdefault(sample['phase'],{'samples':0,'peak_tree_rss_bytes':0,'peak_tree_private_bytes':0})
                stats['samples']+=1
                for key in ('rss','private'):stats['peak_tree_'+key+'_bytes']=max(stats['peak_tree_'+key+'_bytes'],sample['tree_'+key+'_bytes'])
            record={'status':status,'reason':reason,'error':error,'config':cfg,'effective_cap_bytes':effective,
              'worker_time_limit_seconds':timeout,'wall_seconds':time.perf_counter()-start,'sampling_seconds':.05,
              'samples':samples,'per_phase_peaks':by_phase,'peak_tree_rss_bytes':max((s['tree_rss_bytes'] for s in samples),default=0),
              'peak_tree_private_bytes':max((s['tree_private_bytes'] for s in samples),default=0)}
            if status in ('EQUIVALENCE_PASS','COMPARISON_REVIEW_REQUIRED'):record['result_sha256']=safety.digest(folder/'result.json')
            safety.atomic(folder/'supervisor.json',record)
    verify_plan()
    safety.atomic(OUT/'summary.json',{'status':status,'plan_sha256':safety.digest(OUT/'plan.json'),
        'supervisor_sha256':safety.digest(folder/'supervisor.json'),'wall_seconds':time.perf_counter()-started,
        'probe_only_not_final_model':True})
    print('COMPLETE csr-fit256 EQUIVALENCE_PASS' if status=='EQUIVALENCE_PASS' else status,flush=True)
    return status=='EQUIVALENCE_PASS'


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True);sub.add_parser('prepare')
    r=sub.add_parser('run');r.add_argument('--authorized-local-run',action='store_true')
    w=sub.add_parser('_worker');w.add_argument('--config',type=Path,required=True);w.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='_worker':worker(args.config,args.output)
    else:
        if not args.authorized_local_run:p.error('explicit owner local execution flag required')
        if not run():raise SystemExit(2)


if __name__=='__main__':main()
