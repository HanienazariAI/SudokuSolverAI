"""Owner-local isolated allocation case and blockwise CSR preparation; no fit."""
from __future__ import annotations
import argparse
import csv
import gc
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import psutil
from src import svm_memory_benchmark as safety
from src import csr64_blocks

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/stage5c'
SINGLE=ROOT/'artifacts/svm-memory-single-csr32-v1'
BUILD=ROOT/'artifacts/svm-csr64-blocks-v1'
VERSION='svm-csr-preparation-v1'
LEGACY_CODE='f348e170cb9b5140242762ea4006e6ed4b32363f0c2fb18c07ec68b8fc43dcdf'
LEGACY_SUMMARY='1480e6e71d37a69c5e1dfb4a298955a4a39a14eec54e8dfc8c08d1355f5d84f3'
INPUT_SHA='4da118a4887854644fbbd35e190c5f53dfe209ccb9d27fa8e443dd4f9870375b'
VARIANTS=('v00_clean','v01_rotation','v02_perspective','v03_illumination','v04_quality','v05_composite')
SOURCES=('src/svm_csr_tools.py','src/csr64_blocks.py','src/svm_memory_benchmark.py','src/stage5c_experiments.py')
GiB=2**30


def csv_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def pins():return {p:safety.digest(ROOT/p) for p in SOURCES}


def prepare():
    """Hashes/header/labels only; no allocation benchmark or CSR construction."""
    if safety.digest(ROOT/'src/svm_memory_benchmark.py')!=LEGACY_CODE:raise ValueError('legacy safety code changed')
    legacy=ROOT/'artifacts/svm-memory-allocation-v1'
    if safety.digest(legacy/'summary.json')!=LEGACY_SUMMARY:raise ValueError('accepted benchmark evidence changed')
    plan=safety.read(BASE/'plan.json');cache=safety.read(BASE/'cache-train.json')
    marker=safety.read(BASE/'hog-train.json');oldcfg=safety.read(legacy/'256-dense64/config.json')
    if not cache['complete'] or not marker['complete'] or marker['sha256']!=INPUT_SHA:
        raise ValueError('existing Train features are incomplete/incompatible')
    paths={str((BASE/'train-hog.npy').relative_to(ROOT)):INPUT_SHA,
           str((BASE/'train-y.npy').relative_to(ROOT)):cache['hashes']['train-y.npy'],
           'metadata/manifests/stage5c-comparison-puzzles.csv':plan['subset_sha256'],
           'metadata/manifests/sudoku-2000-selection.csv':plan['source_manifest_sha256']}
    for rel,value in paths.items():
        if safety.digest(ROOT/rel)!=value:raise ValueError('input hash mismatch: '+rel)
    x=np.load(BASE/'train-hog.npy',mmap_mode='r');y=np.load(BASE/'train-y.npy',mmap_mode='r')
    if x.shape!=(124416,900) or x.dtype!=np.float32 or y.shape!=(1536,81) or y.dtype!=np.uint8:
        raise ValueError('existing Train feature/label shape changed')
    subset=sorted((r for r in csv_rows(ROOT/'metadata/manifests/stage5c-comparison-puzzles.csv') if r['split']=='train'),key=lambda r:r['puzzle_id'])
    original={r['puzzle_id']:r for r in csv_rows(ROOT/'metadata/manifests/sudoku-2000-selection.csv') if r['split']=='train'}
    if len(subset)!=256 or len({r['puzzle_id'] for r in subset})!=256:raise ValueError('Train subset membership changed')
    boards=[]
    for i,r in enumerate(subset):
        expected=np.array(list(map(int,original[r['puzzle_id']]['puzzle'])),np.uint8)
        if not np.array_equal(y[i*6:(i+1)*6],np.broadcast_to(expected,(6,81))):raise ValueError('source label/puzzle order mismatch')
        for j,variant in enumerate(VARIANTS):
            boards.append({'board_index':i*6+j,'puzzle_id':r['puzzle_id'],'split':'train','variant':variant,
                           'font_id':r['font_id'],'first_feature_row':(i*6+j)*81,'cell_order':'81 row-major'})
    del x,y;gc.collect()
    for p in (BASE/'plan.json',BASE/'cache-train.json',BASE/'hog-train.json',legacy/'summary.json',legacy/'256-dense64/config.json'):
        paths[str(p.relative_to(ROOT))]=safety.digest(p)
    if oldcfg['nnz']!=25678494 or oldcfg['rows']!=124416 or oldcfg['input_sha256']!=INPUT_SHA:
        raise ValueError('accepted expected nnz changed')
    common={'version':VERSION,'source_pins':pins(),'input_pins':paths,'input_sha256':INPUT_SHA,
            'rows':124416,'columns':900,'puzzles':256,'expected_nnz':oldcfg['nnz'],
            'versions':{n:importlib.metadata.version(n) for n in ('numpy','scipy','psutil')},
            'cap_GiB':7,'reserve_GiB':2,'case_seconds':60,'invocation_seconds':300,
            'input_recipe':'existing Stage 5C A HOG; no new features; no Test',
            'original_stop_preserved':'artifacts/svm-memory-allocation-v1/256-csr_via_dense64'}
    for action,folder in (('single',SINGLE),('build',BUILD)):
        folder.mkdir(parents=True,exist_ok=True);safety.pin(folder/'board-order.json',boards)
        value={**common,'action':action,'board_order_sha256':safety.digest(folder/'board-order.json')}
        safety.pin(folder/'plan.json',value)
        safety.pin(folder/'preparation.json',{'status':'PREPARED_NO_REAL_BENCHMARK','plan_sha256':safety.digest(folder/'plan.json')})
    print('PREPARATION PASS: both paths ready; hashes/labels/order only; no CSR built or benchmark run.')


def verify_plan(action):
    folder=SINGLE if action=='single' else BUILD;plan=safety.read(folder/'plan.json')
    if safety.digest(folder/'plan.json')!=safety.read(folder/'preparation.json')['plan_sha256']:
        raise ValueError('plan checksum changed')
    if plan['source_pins']!=pins() or plan['action']!=action or plan['version']!=VERSION:
        raise ValueError('prepared implementation changed')
    for name,value in plan['input_pins'].items():
        if safety.digest(ROOT/name)!=value:raise ValueError('prepared input/evidence changed: '+name)
    for name,value in plan['versions'].items():
        if importlib.metadata.version(name)!=value:raise ValueError('dependency changed')
    if safety.digest(folder/'board-order.json')!=plan['board_order_sha256']:raise ValueError('row map changed')
    if [plan[k] for k in ('cap_GiB','reserve_GiB','case_seconds','invocation_seconds')]!=[7,2,60,300]:
        raise ValueError('safety policy changed')
    return folder,plan


def configuration(plan,action):
    n,d,nnz=plan['rows'],plan['columns'],plan['expected_nnz']
    if action=='single':
        projection=n*d*4+nnz*40+(n+1)*8+int(.3*GiB)
    else:
        final=nnz*12+(n+1)*4+n
        # Source residency + final files + an extra CSR allowance if binding
        # unexpectedly copies (binding will then fail), bounded scratch, startup.
        projection=n*d*4+final+(final-n)+486*d*40+486*8+int(.3*GiB)
    return {'identity':plan,'mode':'csr_via_csr32' if action=='single' else 'blockwise_CSR64',
            'puzzles':256,'rows':n,'nnz':nnz,'input_sha256':plan['input_sha256'],
            'input_relative':str((BASE/'train-hog.npy').relative_to(ROOT)),
            'preflight_projected_tree_bytes':projection}


def build_worker(config_path,folder):
    if os.environ.get('SUDOKU_CSR_BUILD_WORKER')!='1':raise ValueError('bounded supervisor required')
    cfg=safety.read(config_path);folder=Path(folder);plan=cfg['identity']
    x=np.load(BASE/'train-hog.npy',mmap_mode='r');y=np.load(BASE/'train-y.npy',mmap_mode='r').reshape(-1)
    started=time.perf_counter();cpu0=psutil.Process().cpu_times();phases=[]
    def phase(name,details):
        m=psutil.Process().memory_info()
        phases.append({'phase':name,'elapsed_seconds':time.perf_counter()-started,'rss_bytes':m.rss,
                       'private_bytes':getattr(m,'private',m.rss),'details':details})
        safety.atomic(folder/'phases.json',phases)
    result=csr64_blocks.build(x,y,folder/'arrays',cfg['nnz'],phase,block_rows=486)
    cpu1=psutil.Process().cpu_times()
    safety.atomic(folder/'result.json',{'status':'CSR64_BUILD_VERIFIED','config':cfg,'arrays':result,
        'plan_board_order_sha256':plan['board_order_sha256'],'phases':phases,
        'wall_seconds':time.perf_counter()-started,'cpu_seconds':cpu1.user+cpu1.system-cpu0.user-cpu0.system,
        'training':False,'feature_extraction':False})


def supervise_build(config_path,folder,timeout):
    """Same fixed prelaunch rule, Safety class and kill helper as the old run."""
    folder=Path(folder);cfg=safety.read(config_path);initial=safety.system_sample();own=psutil.Process().memory_info()
    effective=min(7*GiB,max(0,max(own.rss,getattr(own,'private',own.rss))+initial['available_bytes']-2*GiB))
    if (initial['available_bytes']<2*GiB or cfg['preflight_projected_tree_bytes']>=effective or
        initial['commit_ratio'] is not None and initial['commit_ratio']>=.85):
        result={'status':'NOT_STARTED_SAFETY_GATE','config':cfg,'effective_cap_bytes':effective,'initial_system':initial}
        safety.atomic(folder/'supervisor.json',result);return result
    env=os.environ.copy();env['SUDOKU_CSR_BUILD_WORKER']='1'
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):env[key]='2'
    start=time.perf_counter();samples=[];reason=None;error=None;child=None;status='FAILED'
    policy=safety.Safety(effective,2*GiB,timeout)
    with (folder/'worker.log').open('w',encoding='utf-8') as log:
        try:
            child=subprocess.Popen([sys.executable,'-B','-u','-m','src.svm_csr_tools','_build_worker',
                                     '--config',str(config_path),'--output',str(folder)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                elapsed=time.perf_counter()-start;rss,private,missing=safety.process_sample(os.getpid());system=safety.system_sample()
                samples.append({'elapsed_seconds':elapsed,'tree_rss_bytes':rss,'tree_private_bytes':private,
                                'unreadable_process':missing,**system})
                reason='unreadable_process_memory' if missing else policy.reason(elapsed,rss,private,system)
                if reason:safety.terminate_child(child);status='STOPPED_SAFETY_LIMIT';break
                time.sleep(.05)
            if reason is None:
                if child.returncode!=0:raise RuntimeError('CSR worker failed; preserve worker.log')
                result=safety.read(folder/'result.json')
                if result['config']!=cfg or result['status']!='CSR64_BUILD_VERIFIED':raise ValueError('builder result mismatch')
                checked=csr64_blocks.check_complete(folder/'arrays',(cfg['rows'],900))
                if checked!=result['arrays']:raise ValueError('array completion differs from worker record')
                status='CSR64_BUILD_VERIFIED'
        except BaseException as exc:
            error=type(exc).__name__+': '+str(exc)
            if child is not None:safety.terminate_child(child)
            raise
        finally:
            result={'status':status,'reason':reason,'error':error,'config':cfg,'effective_cap_bytes':effective,
                    'wall_seconds':time.perf_counter()-start,'sampling_seconds':.05,'samples':samples,
                    'peak_tree_rss_bytes':max((s['tree_rss_bytes'] for s in samples),default=0),
                    'peak_tree_private_bytes':max((s['tree_private_bytes'] for s in samples),default=0)}
            if status=='CSR64_BUILD_VERIFIED':result['result_sha256']=safety.digest(folder/'result.json')
            safety.atomic(folder/'supervisor.json',result)
    return result


def run(action):
    started=time.perf_counter();folder,plan=verify_plan(action);case=folder/'case';case.mkdir(exist_ok=True)
    cfg=configuration(plan,action);safety.pin(case/'config.json',cfg)
    expected='ALLOCATION_ONLY_COMPLETE' if action=='single' else 'CSR64_BUILD_VERIFIED'
    if (case/'supervisor.json').exists():
        result=safety.read(case/'supervisor.json')
        if result['status']!=expected:raise ValueError('previous stop/failure requires review, not automatic retry')
        if result['config']!=cfg or safety.digest(case/'result.json')!=result['result_sha256']:
            raise ValueError('completed result identity/hash mismatch')
        if action=='build':
            checked=csr64_blocks.check_complete(case/'arrays',(124416,900))
            if checked!=safety.read(case/'result.json')['arrays']:raise ValueError('completed array identity mismatch')
        print('VERIFIED COMPLETE REUSED',action);return True
    if any((case/name).exists() for name in ('arrays','result.json','phases.json','worker.log')):
        raise ValueError('unfinished evidence retained; review before a separate attempt')
    left=300-(time.perf_counter()-started)
    if left<=0:raise TimeoutError('unchanged invocation time budget exhausted before worker launch')
    if action=='single':result=safety.supervise(case/'config.json',case,7*GiB,2*GiB,min(60,left))
    else:
        needed=plan['expected_nnz']*12+(plan['rows']+1)*4+plan['rows']+256*2**20
        if shutil.disk_usage(folder).free<needed:raise ValueError('insufficient E disk reserve for output arrays')
        result=supervise_build(case/'config.json',case,min(60,left))
    # Verify original inputs/evidence after work, even if a safety limit stopped it.
    verify_plan(action)
    safety.atomic(folder/'summary.json',{'status':result['status'],'action':action,
         'plan_sha256':safety.digest(folder/'plan.json'),'supervisor_sha256':safety.digest(case/'supervisor.json'),
         'wall_seconds':time.perf_counter()-started,'training':False,'feature_extraction':False})
    if result['status']==expected:
        print('COMPLETE single-csr32 256' if action=='single' else 'COMPLETE csr64-blocks 256',flush=True);return True
    print(result['status'],flush=True);return False


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('prepare')
    for action in ('single','build'):
        p=sub.add_parser(action);p.add_argument('--authorized-local-run',action='store_true')
    p=sub.add_parser('_build_worker');p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='_build_worker':build_worker(args.config,args.output)
    else:
        if not args.authorized_local_run:parser.error('owner local execution flag required')
        if not run(args.action):raise SystemExit(2)


if __name__=='__main__':main()
