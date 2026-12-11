"""Independent research candidate: simultaneous blank proposals; no product import."""
import numpy as np
from src.ink_ocr_candidate import route
from src.ocr_improvement_experiments import conflicts

VERSION='group-fusion-abstain-v1'
CONFIG={'version':VERSION,'eligibility':'unchanged blank_with_ink + parsed single digit',
 'baseline':'immutable SVM grid','baseline_conflict':'reject proposal and review',
 'proposal_conflict':'abstain entire connected component; retain original baseline values',
 'score_ranking':False,'confidence_calibration':False,'solver_used':False}

def peers(i,j):
    return i//9==j//9 or i%9==j%9 or (i//27,i%9//3)==(j//27,j%9//3)

def group_fuse(base,features,ocr,order=None):
    p=list(base['predictions']);values=list(ocr['predictions'])
    scores=np.asarray(base['scores']['values'])
    if len(p)!=81 or len(values)!=81 or len(features)!=81 or scores.shape!=(81,10) or not np.isfinite(scores).all():
        raise ValueError('Expected81cells and finite81x10scores')
    if any(type(v) is not int or v not in range(10) for v in p):raise ValueError('Invalid baseline')
    order=list(range(81)) if order is None else list(order)
    if sorted(order)!=list(range(81)):raise ValueError('Expected a complete cell permutation')
    rr=route(base,features);review=[False]*81;reasons=['retain_baseline']*81;proposals={}
    # Collection has no mutation of the baseline and no dependence on enumeration order.
    for i in order:
        v=values[i];valid=type(v) is int and 1<=v<=9
        if 'blank_with_ink' in rr[i] and valid:proposals[i]=v
        elif rr[i] and (not valid or v!=p[i]):review[i]=True;reasons[i]='unresolved_evidence'
    blocked={i for i,v in proposals.items() if any(p[j]==v and peers(i,j) for j in range(81) if j!=i)}
    for i in blocked:review[i]=True;reasons[i]='immutable_baseline_conflict'
    eligible=sorted(set(proposals)-blocked);adj={i:set() for i in eligible}
    for n,i in enumerate(eligible):
        for k in eligible[n+1:]:
            if proposals[i]==proposals[k] and peers(i,k):adj[i].add(k);adj[k].add(i)
    components=[];seen=set()
    for i in eligible:
        if i in seen:continue
        todo=[i];component=set()
        while todo:
            k=todo.pop()
            if k in component:continue
            component.add(k);todo.extend(adj[k]-component)
        seen|=component;nodes=sorted(component);components.append(nodes)
        if len(nodes)>1:
            for k in nodes:review[k]=True;reasons[k]='unresolved_proposal_component'
        else:p[i]=proposals[i];reasons[i]='simultaneous_nonconflicting_proposal'
    original=list(base['predictions'])
    if conflicts(p)-conflicts(original):raise AssertionError('New conflict escaped group validation')
    for pair in conflicts(p):
        for i in pair[:2]:review[i]=True
    decisions=[{'index':i,'old':original[i],'new':p[i],'route':rr[i],'reason':reasons[i],
                'abstain':review[i],'value_status':'uncertain' if review[i] else 'machine_prediction_unconfirmed'} for i in range(81)]
    return {'predictions':p,'abstain':review,'decisions':decisions,'components':components,
            'proposals':{str(i):proposals[i] for i in sorted(proposals)},'manual_corrections':False}
