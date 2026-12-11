"""Owner-local Dense/CSR allocation benchmark. Never fit/predict/extract HOG."""
from __future__ import annotations
import argparse
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/stage5c'
OUT=ROOT/'artifacts/svm-memory-allocation-v1'
VERSION='svm-dense-csr-allocation-v1'
MODES=('dense64','csr_via_dense64','csr_via_csr32')
GiB=1024**3


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8');os.replace(tmp,p)


def pin(p,value):
    if p.exists():
        if read(p)!=value:raise ValueError('immutable benchmark identity changed: '+str(p))
    else:atomic(p,value)


def system_sample():
    vm=psutil.virtual_memory();ratio=None;note='unavailable'
    if os.name=='nt':
        class PerformanceInfo(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in (
                'CommitTotal','CommitLimit','CommitPeak','PhysicalTotal','PhysicalAvailable',
                'SystemCache','KernelTotal','KernelPaged','KernelNonpaged','PageSize')]+[
                (k,ctypes.c_ulong) for k in ('HandleCount','ProcessCount','ThreadCount')]
        info=PerformanceInfo();info.cb=ctypes.sizeof(info)
        if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info),info.cb) and info.CommitLimit:
            ratio=info.CommitTotal/info.CommitLimit;note='Windows GetPerformanceInfo committed/limit'
    return {'available_bytes':vm.available,'physical_bytes':vm.total,'commit_ratio':ratio,'commit_source':note}


class Safety:
    """Pure deterministic policy; supervisor samples the child between calls."""
    def __init__(self,cap_bytes,reserve_bytes,timeout,low_grace=2):
        self.cap=cap_bytes;self.reserve=reserve_bytes;self.timeout=timeout;self.grace=low_grace;self.low_since=None

    def reason(self,elapsed,rss,private,sample):
        if elapsed>=self.timeout:return 'wall_time_limit'
        if max(rss,private)>=self.cap:return 'process_tree_memory_cap'
        if sample.get('commit_ratio') is not None and sample['commit_ratio']>=.85:return 'system_commit_limit'
        if sample['available_bytes']<self.reserve:
            if self.low_since is None:self.low_since=elapsed
            if elapsed-self.low_since>=self.grace:return 'system_available_memory_reserve'
        else:self.low_since=None
        return None


def validate_sizes(sizes):
    if not sizes or sorted(set(sizes))!=sizes or any(n<1 or n>256 for n in sizes):
        raise ValueError('sizes must be distinct ascending puzzle counts within existing 1..256')


def conversion(source,mode,phase):
    """Allocation-only core; unit tests use tiny arrays. No estimator imports."""
    from scipy import sparse
    if source.dtype!=np.float32 or source.ndim!=2 or not len(source):raise ValueError('expected nonempty existing float32 HOG matrix')
    if mode not in MODES:raise ValueError('unsupported allocation mode')
    phase('mapped_source',{'shape':list(source.shape),'dtype':str(source.dtype),'logical_bytes':int(source.nbytes)})
    extra={}
    if mode=='dense64':
        result=np.array(source,dtype=np.float64,order='C',copy=True)
        extra={'shares_source_memory':bool(np.shares_memory(source,result)),'c_contiguous':bool(result.flags.c_contiguous)}
        phase('dense64_live',{'dtype':str(result.dtype),'live_array_bytes':int(result.nbytes),**extra})
    elif mode=='csr_via_dense64':
        dense=np.array(source,dtype=np.float64,order='C',copy=True)
        phase('dense64_intermediate_live',{'live_array_bytes':int(dense.nbytes)})
        result=sparse.csr_matrix(dense)
        phase('dense64_and_CSR_live',{'known_live_array_bytes':int(dense.nbytes+result.data.nbytes+result.indices.nbytes+result.indptr.nbytes)})
        del dense;gc.collect();phase('dense64_intermediate_released',{})
    else:
        small=sparse.csr_matrix(source)
        phase('CSR32_live',{'data_dtype':str(small.data.dtype),'structure_bytes':int(small.data.nbytes+small.indices.nbytes+small.indptr.nbytes)})
        result=small.astype(np.float64,copy=True)
        extra={'CSR32_CSR64_data_shared':bool(np.shares_memory(small.data,result.data)),
               'CSR32_CSR64_indices_shared':bool(np.shares_memory(small.indices,result.indices)),
               'CSR32_CSR64_indptr_shared':bool(np.shares_memory(small.indptr,result.indptr))}
        phase('CSR32_and_CSR64_live',{'known_live_array_bytes':int(sum(z.nbytes for z in (
            small.data,small.indices,small.indptr,result.data,result.indices,result.indptr))),**extra})
        del small;gc.collect();phase('CSR32_intermediate_released',{})
    if sparse.issparse(result):
        details={'format':'CSR','shape':list(result.shape),'dtype':str(result.dtype),'nnz':int(result.nnz),
             'data_bytes':int(result.data.nbytes),'indices_bytes':int(result.indices.nbytes),
             'indptr_bytes':int(result.indptr.nbytes),'index_dtype':str(result.indices.dtype),
             'indptr_dtype':str(result.indptr.dtype),'has_sorted_indices':bool(result.has_sorted_indices),
             'has_canonical_format':bool(result.has_canonical_format),**extra}
        if not result.has_canonical_format or np.any(result.data==0):raise ValueError('noncanonical CSR / explicit zeros')
    else:details={'format':'dense','shape':list(result.shape),'dtype':str(result.dtype),'array_bytes':int(result.nbytes),**extra}
    # Verify EVERY value with bounded blocks, never a whole-matrix CSR.toarray.
    for first in range(0,len(source),486):
        stop=min(len(source),first+486)
        block=result[first:stop].toarray() if sparse.issparse(result) else result[first:stop]
        if not np.array_equal(block,source[first:stop]):raise ValueError('representation changed feature values')
    del block
    details['all_feature_values_verified_exact']=True
    details['verification_block_rows']=486
    phase('final_representation_live',details)
    return details


def worker(config_path,folder):
    if os.environ.get('SUDOKU_ALLOCATION_WORKER')!='1':raise ValueError('worker must be launched by the bounded supervisor')
    cfg=read(config_path);folder=Path(folder);source=np.load(ROOT/cfg['input_relative'],mmap_mode='r')[:cfg['rows']]
    started=time.perf_counter();cpu0=psutil.Process().cpu_times();phases=[]
    def phase(name,details):
        m=psutil.Process().memory_info()
        phases.append({'phase':name,'elapsed_seconds':time.perf_counter()-started,'rss_bytes':m.rss,
                       'private_bytes':getattr(m,'private',m.rss),'details':details})
        atomic(folder/'phases.json',phases)
        # Keep intentionally overlapping representations live long enough to sample.
        time.sleep(.25)
    result=conversion(source,cfg['mode'],phase)
    if result['shape']!=[cfg['rows'],900] or result['dtype']!='float64':raise ValueError('converted shape/dtype mismatch')
    if result['format']=='CSR' and result['nnz']!=cfg['nnz']:raise ValueError('converted nonzero count mismatch')
    cpu1=psutil.Process().cpu_times()
    atomic(folder/'result.json',{'status':'ALLOCATION_ONLY_COMPLETE','config':cfg,'representation':result,
                               'wall_seconds':time.perf_counter()-started,'phases':phases,
                               'cpu_seconds':cpu1.user+cpu1.system-cpu0.user-cpu0.system,
                               'training':False,'inference':False,'feature_extraction':False})


def process_sample(pid):
    p=psutil.Process(pid);rss=private=0;missing=False
    for proc in [p]+p.children(recursive=True):
        try:
            m=proc.memory_info();rss+=m.rss;private+=getattr(m,'private',m.rss)
        except psutil.NoSuchProcess:pass  # A child may exit between poll and sampling.
        except psutil.AccessDenied:missing=True
    return rss,private,missing


def terminate_child(child):
    """Only the exact child created by this supervisor; never global process search."""
    if child.poll() is None:
        child.terminate()
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)


def supervise(config_path,folder,cap_bytes,reserve_bytes,timeout):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    cfg=read(config_path);initial=system_sample();own=psutil.Process().memory_info()
    own_private=max(own.rss,getattr(own,'private',own.rss))
    effective=min(cap_bytes,max(0,own_private+initial['available_bytes']-reserve_bytes))
    if (initial['available_bytes']<reserve_bytes or cfg['preflight_projected_tree_bytes']>=effective or
        initial['commit_ratio'] is not None and initial['commit_ratio']>=.85):
        result={'status':'NOT_STARTED_SAFETY_GATE','config':cfg,'effective_cap_bytes':effective,'initial_system':initial}
        atomic(folder/'supervisor.json',result);return result
    env=os.environ.copy();env['SUDOKU_ALLOCATION_WORKER']='1'
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):env[key]='2'
    child=None;samples=[];start=time.perf_counter();reason=None;policy=Safety(effective,reserve_bytes,timeout)
    status='FAILED';error=None
    with (folder/'worker.log').open('w',encoding='utf-8') as log:
        try:
            child=subprocess.Popen([sys.executable,'-B','-u','-m','src.svm_memory_benchmark','_worker',
                                    '--config',str(config_path),'--output',str(folder)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                elapsed=time.perf_counter()-start
                rss,private,missing=process_sample(os.getpid());system=system_sample()
                samples.append({'elapsed_seconds':elapsed,'tree_rss_bytes':rss,'tree_private_bytes':private,
                                'unreadable_process':missing,**system})
                reason='unreadable_process_memory' if missing else policy.reason(elapsed,rss,private,system)
                if reason:terminate_child(child);status='STOPPED_SAFETY_LIMIT';break
                time.sleep(.05)
            if reason is None:
                if child.returncode!=0:raise RuntimeError('worker failed; inspect '+str(folder/'worker.log'))
                result=read(folder/'result.json')
                if result['config']!=cfg or result['status']!='ALLOCATION_ONLY_COMPLETE':raise ValueError('worker output mismatch')
                status='ALLOCATION_ONLY_COMPLETE'
        except BaseException as exc:
            error=type(exc).__name__+': '+str(exc)
            if child is not None:terminate_child(child)
            raise
        finally:
            final={'status':status,'reason':reason,'error':error,'config':cfg,'effective_cap_bytes':effective,
                   'wall_seconds':time.perf_counter()-start,'sampling_seconds':.05,'samples':samples,
                   'peak_tree_rss_bytes':max((r['tree_rss_bytes'] for r in samples),default=0),
                   'peak_tree_private_bytes':max((r['tree_private_bytes'] for r in samples),default=0),
                   'input_sha256':cfg['input_sha256'],'scope':'supervisor + child; summed RSS may double-count shared pages'}
            if status=='ALLOCATION_ONLY_COMPLETE':final['result_sha256']=digest(folder/'result.json')
            atomic(folder/'supervisor.json',final)
    return final


def inspect_input(puzzles):
    """Read existing HOG values only, count nonzeros; no feature extraction."""
    source=np.load(BASE/'train-hog.npy',mmap_mode='r');n=puzzles*6*81
    if source.dtype!=np.float32 or source.shape!=(124416,900):raise ValueError('unexpected existing Train HOG shape/type')
    nnz=0
    for i in range(0,n,486):
        block=source[i:min(n,i+486)]
        if not np.isfinite(block).all():raise ValueError('nonfinite input feature')
        nnz+=int(np.count_nonzero(block))
    del block,source;gc.collect()
    return n,nnz


def run(sizes,cap_gib=7.,reserve_gib=2.,case_seconds=60.,total_seconds=300.):
    validate_sizes(sizes)
    if not (0<cap_gib<=7 and reserve_gib>=2 and 0<case_seconds<=120 and 0<total_seconds<=600):
        raise ValueError('resource limits exceed approved benchmark safety envelope')
    OUT.mkdir(parents=True,exist_ok=True);started=time.perf_counter();records=[]
    marker=read(BASE/'hog-train.json');cp=read(BASE/'cache-train.json');plan=read(BASE/'plan.json')
    if not marker['complete'] or not cp['complete']:raise ValueError('incomplete existing Train features/cache')
    if digest(BASE/'train-hog.npy')!=marker['sha256']:raise ValueError('Train HOG hash mismatch')
    if digest(ROOT/'metadata/manifests/stage5c-comparison-puzzles.csv')!=plan['subset_sha256']:
        raise ValueError('existing subset manifest changed')
    identity={'version':VERSION,'module_sha256':digest(Path(__file__)),'input_sha256':marker['sha256'],
              'sizes':sizes,'modes':list(MODES),'process_tree_cap_GiB':cap_gib,'reserve_GiB':reserve_gib,
              'per_case_seconds':case_seconds,'per_invocation_seconds':total_seconds,
              'versions':{p:importlib.metadata.version(p) for p in ('numpy','scipy','psutil')},
              'scope':'existing 256-puzzle Train A-HOG; allocation/conversion only; no native solver allocation'}
    pin(OUT/'identity.json',identity)
    status='ALLOCATION_ONLY_COMPLETE'
    for puzzles in sizes:
        for mode in MODES:
            folder=OUT/f'{puzzles:03d}-{mode}';folder.mkdir(exist_ok=True);old=folder/'supervisor.json'
            if old.exists():
                saved=read(old)
                if saved['status']!='ALLOCATION_ONLY_COMPLETE':
                    raise ValueError('previous safety-stop/failed case requires review; no automatic retry')
                if digest(folder/'result.json')!=saved['result_sha256']:raise ValueError('corrupt completed benchmark')
                cfg=read(folder/'config.json')
                if cfg!=saved['config'] or cfg['identity']!=identity:raise ValueError('completed case identity mismatch')
                records.append(saved);continue
            left=total_seconds-(time.perf_counter()-started)
            if left<=0:status='STOPPED_TOTAL_TIME';break
            n,nnz=inspect_input(puzzles);elements=n*900
            left=total_seconds-(time.perf_counter()-started)
            if left<=0:status='STOPPED_TOTAL_TIME';break
            # Conservative live array envelope incl source residency and transient
            # nonzero-index construction. Extra fixed 0.3GiB for parent/imports/allocator.
            if mode=='dense64':projected=elements*12
            elif mode=='csr_via_dense64':projected=elements*12+nnz*32+(n+1)*4
            else:projected=elements*4+nnz*40+(n+1)*8
            cfg={'identity':identity,'puzzles':puzzles,'rows':n,'mode':mode,'nnz':nnz,
                 'input_relative':str((BASE/'train-hog.npy').relative_to(ROOT)),
                 'input_sha256':marker['sha256'],'preflight_projected_tree_bytes':int(projected+.3*GiB)}
            pin(folder/'config.json',cfg)
            result=supervise(folder/'config.json',folder,int(cap_gib*GiB),int(reserve_gib*GiB),min(case_seconds,max(.1,left)))
            records.append(result);print(puzzles,mode,result['status'],flush=True)
            if result['status']!='ALLOCATION_ONLY_COMPLETE':status=result['status'];break
        if status!='ALLOCATION_ONLY_COMPLETE':break
    if digest(BASE/'train-hog.npy')!=marker['sha256']:raise ValueError('source features changed during benchmark')
    atomic(OUT/'summary.json',{'status':status,'identity':identity,'cases':records,'wall_seconds':time.perf_counter()-started,
           'training':False,'feature_extraction':False,'no_full_fit_feasibility_claim':True})
    print('COMPLETE allocation-only',len(records)) if status=='ALLOCATION_ONLY_COMPLETE' else print(status,flush=True)
    return status


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('run');p.add_argument('--puzzles',nargs='+',type=int,default=[64,128,256]);p.add_argument('--authorized-local-run',action='store_true')
    p.add_argument('--cap-gib',type=float,default=7);p.add_argument('--reserve-gib',type=float,default=2)
    p.add_argument('--case-seconds',type=float,default=60);p.add_argument('--total-seconds',type=float,default=300)
    w=sub.add_parser('_worker');w.add_argument('--config',type=Path,required=True);w.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='_worker':worker(args.config,args.output)
    else:
        if not args.authorized_local_run:parser.error('owner-local authorization flag required')
        status=run(args.puzzles,args.cap_gib,args.reserve_gib,args.case_seconds,args.total_seconds)
        if status!='ALLOCATION_ONLY_COMPLETE':raise SystemExit(2)


if __name__=='__main__':main()
