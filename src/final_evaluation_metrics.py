"""Held-out reporting only: unavailable predictions remain in total denominators."""
import numpy as np

def recognition_metrics(labels,predictions,flags=None):
    y=np.asarray(labels,int).reshape(-1);p=np.asarray(predictions,int).reshape(-1)
    if not len(y) or y.shape!=p.shape or not np.isin(y,range(10)).all() or not np.isin(p,range(-1,10)).all():raise ValueError('Invalid metric arrays')
    cm=np.zeros((10,11),np.int64)
    np.add.at(cm,(y,np.where(p<0,10,p)),1)
    support=cm.sum(1);tp=np.diag(cm[:,:10]);fp=cm[:,:10].sum(0)-tp;fn=support-tp
    f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(10),where=(2*tp+fp+fn)>0)
    recalls=np.divide(tp,support,out=np.zeros(10),where=support>0)
    digits=y>0;blank=y==0;wrong=y!=p;known=p>=0
    result={'cells':len(y),'cell_accuracy':float((~wrong).mean()),
      'digit_accuracy':float((p[digits]==y[digits]).mean()) if digits.any() else None,
      'blank_accuracy':float((p[blank]==0).mean()) if blank.any() else None,
      'macro_f1_fixed_10':float(f1.mean()),'balanced_accuracy_supported':float(recalls[support>0].mean()),
      'support':support.tolist(),'confusion_matrix':cm.tolist(),'confusion_columns':list(range(10))+['unavailable'],
      'errors':int(wrong.sum()),'unavailable_cells':int((~known).sum()),'digit_to_blank':int((digits&(p==0)).sum()),
      'digit_to_wrong_digit':int((digits&known&(p>0)&wrong).sum()),'blank_to_digit':int((blank&(p>0)).sum())}
    if flags is not None:
        flags=np.asarray(flags,bool).reshape(-1)
        if flags.shape!=y.shape:raise ValueError('Review shape mismatch')
        result.update(review_cells=int(flags.sum()),known_flagged_errors=int((flags&wrong&known).sum()),
          unflagged_errors=int((~flags&wrong&known).sum()))
    return result

def cluster_interval(values,groups,seed=20261210,repeats=2000):
    """Percentile cluster bootstrap of image-weighted means; resample whole puzzles."""
    x=np.asarray(values,float);g=np.asarray(groups)
    if x.shape!=g.shape or x.ndim!=1 or not len(x):raise ValueError('Invalid cluster data')
    names=sorted(set(groups));sums=np.array([x[g==k].sum() for k in names]);sizes=np.array([(g==k).sum() for k in names])
    if len(names)<2:return {'estimate':float(x.mean()),'groups':len(names),'low':None,'high':None,'reason':'fewer_than_two_groups'}
    rng=np.random.default_rng(seed);draw=rng.integers(0,len(names),(repeats,len(names)))
    estimates=sums[draw].sum(1)/sizes[draw].sum(1)
    return {'estimate':float(x.mean()),'groups':len(names),'low':float(np.quantile(estimates,.025)),
      'high':float(np.quantile(estimates,.975)),'seed':seed,'bootstrap_repeats':repeats,
      'degenerate_observed_values':bool(np.all(x==x[0])),
      'limitation':'exact-string puzzle clusters; not all Sudoku equivalence/source dependencies'}

def recognition_intervals(records,groups,seed=20261210,repeats=2000):
    names=sorted(set(groups));matrices=np.zeros((len(names),10,11),np.int64);lookup={k:i for i,k in enumerate(names)}
    for (y,p),group in zip(records,groups):matrices[lookup[group]]+=np.array(recognition_metrics(y,p)['confusion_matrix'])
    estimates={k:[] for k in ('cell_accuracy','digit_accuracy','blank_accuracy','macro_f1_fixed_10','balanced_accuracy_supported')}
    if len(names)<2:return {'groups':len(names),'intervals':None,'reason':'fewer_than_two_groups'}
    rng=np.random.default_rng(seed)
    for _ in range(repeats):
        cm=matrices[rng.integers(0,len(names),len(names))].sum(0);tp=np.diag(cm[:,:10]);support=cm.sum(1);fp=cm[:,:10].sum(0)-tp;fn=support-tp
        f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(10),where=(2*tp+fp+fn)>0)
        recall=np.divide(tp,support,out=np.zeros(10),where=support>0)
        values={'cell_accuracy':tp.sum()/cm.sum(),'digit_accuracy':tp[1:].sum()/support[1:].sum() if support[1:].sum() else np.nan,
          'blank_accuracy':tp[0]/support[0] if support[0] else np.nan,'macro_f1_fixed_10':f1.mean(),'balanced_accuracy_supported':recall[support>0].mean()}
        for k,v in values.items():estimates[k].append(v)
    def bounds(v):
        v=np.asarray(v);v=v[np.isfinite(v)]
        return {'low':float(np.quantile(v,.025)),'high':float(np.quantile(v,.975))} if len(v) else {'low':None,'high':None}
    return {'groups':len(names),'seed':seed,'bootstrap_repeats':repeats,'intervals':{k:bounds(v) for k,v in estimates.items()},
      'limitation':'cluster percentile intervals; degenerate perfect results do not prove population perfection'}

def solver_summary(rows):
    n=len(rows)
    if not n:raise ValueError('Empty solver report')
    counts={k:sum(r['status']==k for r in rows) for k in ('unique_solution','conflicts','invalid_input','no_solution','multiple_solutions','timeout','not_transcribed','solver_error')}
    eligible=sum(r.get('reference_unique',False) for r in rows);exact=sum(r.get('exact_reference_solution',False) for r in rows)
    return {'images':n,'status_counts':counts,'solve_success_rate':counts['unique_solution']/n,
      'exact_reference_solution_rate_all_inputs':exact/n,'reference_unique_images':eligible,
      'exact_solution_accuracy_reference_eligible':exact/eligible if eligible else None,
      'invalid_or_conflicting_board_rate':(counts['invalid_input']+counts['conflicts'])/n,
      'unsolvable_rate':counts['no_solution']/n,'multiple_solution_rate':counts['multiple_solutions']/n,'timeout_rate':counts['timeout']/n,
      'scope':'offline raw-board diagnostic; not user confirmation or assisted product success'}
