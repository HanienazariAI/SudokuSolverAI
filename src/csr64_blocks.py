"""Exact bounded-block CSR64 construction. No estimator or HOG operations."""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
from src.svm_memory_benchmark import atomic,digest,read

FILES=('data.npy','indices.npy','indptr.npy','labels.npy')


def open_shared(folder,shape):
    """Bind read-only canonical arrays and fail if SciPy copies a full buffer."""
    from scipy.sparse import csr_matrix
    folder=Path(folder)
    arrays=[np.load(folder/name,mmap_mode='r',allow_pickle=False) for name in FILES[:3]]
    data,indices,indptr=arrays
    if data.dtype!=np.float64 or indices.dtype!=np.int32 or indptr.dtype!=np.int32:
        raise ValueError('unexpected CSR dtype')
    matrix=csr_matrix((data,indices,indptr),shape=tuple(shape),copy=False)
    shares={name:bool(np.shares_memory(a,b)) if len(a) else None for name,a,b in
            zip(('data','indices','indptr'),arrays,(matrix.data,matrix.indices,matrix.indptr))}
    if any(v is False for v in shares.values()):raise ValueError('SciPy copied a final CSR buffer')
    if not matrix.has_canonical_format or not matrix.has_sorted_indices:raise ValueError('noncanonical CSR')
    return matrix,arrays,shares


def verify_arrays(source,labels,folder,block_rows,phase):
    """Check every value, label and structural property without a full dense copy."""
    folder=Path(folder);n,d=source.shape
    data=np.load(folder/'data.npy',mmap_mode='r');indices=np.load(folder/'indices.npy',mmap_mode='r')
    ptr=np.load(folder/'indptr.npy',mmap_mode='r');outlabels=np.load(folder/'labels.npy',mmap_mode='r')
    if (data.dtype!=np.float64 or indices.dtype!=np.int32 or ptr.dtype!=np.int32 or
        ptr.shape!=(n+1,) or outlabels.shape!=(n,) or outlabels.dtype!=labels.dtype or
        ptr[0]!=0 or ptr[-1]!=len(data) or len(indices)!=len(data)):
        raise ValueError('CSR shape/dtype/endpoints mismatch')
    from scipy.sparse import csr_matrix
    for first in range(0,n,block_rows):
        stop=min(n,first+block_rows);lo,hi=int(ptr[first]),int(ptr[stop])
        local=np.array(ptr[first:stop+1],copy=True)
        if np.any(np.diff(local)<0):raise ValueError('decreasing CSR row offsets')
        local-=lo;values=data[lo:hi];cols=indices[lo:hi]
        if not np.isfinite(values).all() or np.any(values==0) or np.any(cols<0) or np.any(cols>=d):
            raise ValueError('invalid CSR values/column indices')
        part=csr_matrix((values,cols,local),shape=(stop-first,d),copy=False)
        if not part.has_canonical_format:raise ValueError('duplicate/unsorted indices')
        dense=part.toarray()  # At most block_rows x d, never n x d.
        if not np.array_equal(dense,source[first:stop]):raise ValueError('feature values/order changed')
        if not np.array_equal(outlabels[first:stop],labels[first:stop]):raise ValueError('label order changed')
        del part,dense,local,values,cols
        if first==0 or stop==n or (first//block_rows+1)%32==0:
            phase('verify_block',{'rows_verified':stop,'total_rows':n})
    del data,indices,ptr,outlabels;gc.collect()
    matrix,mapped,shares=open_shared(folder,source.shape)
    phase('final_CSR_bound_without_copy',{'shares_memory':shares,'nnz':int(matrix.nnz),
          'data_bytes':int(matrix.data.nbytes),'indices_bytes':int(matrix.indices.nbytes),
          'indptr_bytes':int(matrix.indptr.nbytes)})
    nnz=int(matrix.nnz);del matrix,mapped;gc.collect()
    return {'all_values_exact':True,'all_labels_exact':True,'canonical_sorted':True,
            'no_explicit_zeros':True,'shares_memory':shares,'nnz':nnz}


def build(source,labels,target,expected_nnz,phase=lambda *_:None,block_rows=486):
    """Two passes over an EXISTING matrix; bounded scratch, E-backed final arrays."""
    if (source.ndim!=2 or source.dtype!=np.float32 or not len(source) or
        labels.ndim!=1 or len(labels)!=len(source) or labels.dtype!=np.uint8 or
        block_rows<1 or block_rows>486 or expected_nnz<0):
        raise ValueError('invalid source/labels/block configuration')
    n,d=source.shape
    if expected_nnz>np.iinfo(np.int32).max or d>np.iinfo(np.int32).max:
        raise ValueError('int32 capacity exceeded')
    target=Path(target)
    if target.exists() and any(target.iterdir()):raise ValueError('refuse to overwrite existing CSR evidence')
    target.mkdir(parents=True,exist_ok=True)
    ptr=np.lib.format.open_memmap(target/'indptr.npy',mode='w+',dtype=np.int32,shape=(n+1,));ptr[0]=0
    offset=0
    phase('count_started',{'source_shape':[n,d],'block_rows':block_rows})
    for first in range(0,n,block_rows):
        stop=min(n,first+block_rows);block=source[first:stop]
        if not np.isfinite(block).all():raise ValueError('nonfinite source')
        counts=np.count_nonzero(block,axis=1)
        cumulative=np.cumsum(counts,dtype=np.int64)+offset
        if cumulative[-1]>np.iinfo(np.int32).max:raise ValueError('int32 offset overflow')
        ptr[first+1:stop+1]=cumulative;offset=int(cumulative[-1])
        if first==0 or stop==n or (first//block_rows+1)%64==0:phase('count_block',{'rows_counted':stop,'nnz':offset})
    ptr.flush()
    if offset!=expected_nnz:raise ValueError('source nnz differs from pinned expected value')
    data=np.lib.format.open_memmap(target/'data.npy',mode='w+',dtype=np.float64,shape=(offset,))
    indices=np.lib.format.open_memmap(target/'indices.npy',mode='w+',dtype=np.int32,shape=(offset,))
    y=np.lib.format.open_memmap(target/'labels.npy',mode='w+',dtype=labels.dtype,shape=(n,))
    phase('final_arrays_preallocated',{'nnz':offset,'array_bytes':int(data.nbytes+indices.nbytes+ptr.nbytes+y.nbytes)})
    for first in range(0,n,block_rows):
        stop=min(n,first+block_rows);block=source[first:stop];rr,cc=np.nonzero(block)
        lo,hi=int(ptr[first]),int(ptr[stop])
        if hi-lo!=len(rr):raise ValueError('source changed between count/fill passes')
        data[lo:hi]=block[rr,cc]  # Exact float32->float64 assignment, bounded values only.
        indices[lo:hi]=cc;y[first:stop]=labels[first:stop]
        del rr,cc
        if first==0 or stop==n or (first//block_rows+1)%32==0:
            data.flush();indices.flush();y.flush();phase('fill_block',{'rows_filled':stop,'values_filled':hi})
    data.flush();indices.flush();ptr.flush();y.flush()
    del data,indices,ptr,y,block,counts,cumulative;gc.collect()
    phase('arrays_flushed_closed',{})
    verified=verify_arrays(source,labels,target,block_rows,phase)
    result={'status':'CSR64_BUILD_VERIFIED','shape':[n,d],'nnz':offset,'block_rows':block_rows,
            'data_dtype':'float64','index_dtype':'int32','label_dtype':str(labels.dtype),
            'verification':verified,'files_sha256':{name:digest(target/name) for name in FILES},
            'training':False,'feature_extraction':False}
    atomic(target/'completion.json',result)
    return result


def check_complete(folder,expected_shape):
    folder=Path(folder);result=read(folder/'completion.json')
    if (result['status']!='CSR64_BUILD_VERIFIED' or result['shape']!=list(expected_shape) or
        set(result['files_sha256'])!=set(FILES) or not result['verification']['all_values_exact'] or
        not result['verification']['all_labels_exact']):
        raise ValueError('invalid CSR completion')
    for name,value in result['files_sha256'].items():
        if digest(folder/name)!=value:raise ValueError('corrupt completed CSR array')
    return result
