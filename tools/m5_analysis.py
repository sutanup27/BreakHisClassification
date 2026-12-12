"""Saved-prediction analysis for the frozen, single-split M5 study."""
import math
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from tools.m4_engine import metrics


def probability_metrics(targets, probabilities):
    y=np.asarray(targets);p=np.asarray(probabilities,dtype=float)
    if len(y)==0 or p.shape!=(len(y),2) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError('Invalid probability alignment')
    score=p[:,1];both=len(set(y.tolist()))==2
    confidence=p.max(1);correct=(p.argmax(1)==y);ece=0.
    for low in np.linspace(0,1,11)[:-1]:
        selected=(confidence>=low)&(confidence<low+.1 if low<.9 else confidence<=1)
        if selected.any():ece+=selected.mean()*abs(correct[selected].mean()-confidence[selected].mean())
    return dict(roc_auc=float(roc_auc_score(y,score)) if both else None,
        malignant_pr_auc_average_precision=float(average_precision_score(y,score)) if both else None,
        brier_score=float(np.mean((score-y)**2)),ece_10_equal_width_bins=float(ece),
        auc_missing_reason=None if both else 'Only one true class present')


def evaluate(rows,probabilities):
    result=metrics(rows,probabilities)
    result['image'].update(probability_metrics([int(r['label']=='malignant') for r in rows],probabilities))
    groups=list(result['groups'].values())
    result['group'].update(probability_metrics([g['target'] for g in groups],[[1-g['malignant_probability'],g['malignant_probability']] for g in groups]))
    result['by_magnification']={}
    for mag in sorted({r['magnification'] for r in rows}):
        ids=[i for i,r in enumerate(rows) if r['magnification']==mag]
        result['by_magnification'][mag]=metrics([rows[i] for i in ids],[probabilities[i] for i in ids])
    result['by_subtype']={}
    for subtype in sorted({r['subtype'] for r in rows}):
        ids=[i for i,r in enumerate(rows) if r['subtype']==subtype]
        result['by_subtype'][subtype]=metrics([rows[i] for i in ids],[probabilities[i] for i in ids])
    return result


def draws_for(groups,repeats=5000,seed=505):
    ordered=sorted(groups);targets=np.array([groups[k]['target'] for k in ordered]);rng=np.random.default_rng(seed)
    by_class=[np.flatnonzero(targets==label) for label in (0,1)]
    if min(map(len,by_class))<1:raise ValueError('Bootstrap requires both group classes')
    draws=np.concatenate([rng.choice(ids,size=(repeats,len(ids)),replace=True) for ids in by_class],axis=1)
    return ordered,targets,draws


def bootstrap_values(rows,probabilities,ordered,targets,draws):
    measured=metrics(rows,probabilities);groups=measured['groups']
    if set(ordered)!=set(groups) or any(groups[k]['target']!=int(t) for k,t in zip(ordered,targets)):
        raise ValueError('Paired bootstrap group identity differs')
    correct=np.array([groups[k]['correct'] for k in ordered],dtype=float)
    counts=np.array([groups[k]['images'] for k in ordered]);image_correct={k:0 for k in ordered}
    for row,p in zip(rows,probabilities):image_correct[row['group_id']]+=int(int(p[1]>p[0])==int(row['label']=='malignant'))
    selected=correct[draws];mal=targets[draws]==1
    sensitivity=(selected*mal).sum(1)/mal.sum(1);specificity=(selected*~mal).sum(1)/(~mal).sum(1)
    return dict(group_sensitivity=sensitivity,group_specificity=specificity,
        group_balanced_accuracy=(sensitivity+specificity)/2,
        image_accuracy=np.array([image_correct[k] for k in ordered])[draws].sum(1)/counts[draws].sum(1))


def interval(values):
    a=np.asarray(values,dtype=float)
    if a.size==0 or not np.isfinite(a).all():raise ValueError('Nonfinite bootstrap values')
    low,high=np.quantile(a,[.025,.975])
    return dict(low=float(low),high=float(high),confidence=.95,method='percentile class-stratified paired group bootstrap')


def pareto(records):
    """Descriptive frontier only, never used to choose new test winners."""
    return [r['id'] for r in records if not any(
        q['latency']<=r['latency'] and q['accuracy']>=r['accuracy'] and
        (q['latency']<r['latency'] or q['accuracy']>r['accuracy']) for q in records)]
