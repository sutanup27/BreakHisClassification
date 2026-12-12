"""Pure group-damage summaries for development-only channel perturbation probes."""
from collections import defaultdict
import math


def mean(values):
    return sum(values)/len(values)


def group_values(rows, predictions):
    if len(rows)!=len(predictions) or not rows:
        raise ValueError('Prediction/row alignment differs')
    grouped=defaultdict(lambda:defaultdict(list))
    labels={}
    for row,pred in zip(rows,predictions):
        group=row['group_id'];target=0 if row['label']=='benign' else 1
        if group in labels and labels[group]!=target:raise ValueError('Conflicting group labels')
        labels[group]=target
        if len(pred)!=2 or any(not math.isfinite(p) or p<0 or p>1 for p in pred) or abs(sum(pred)-1)>1e-5:
            raise ValueError('Invalid class probabilities')
        grouped[group][row['magnification']].append(dict(loss=-math.log(max(pred[target],1e-12)),
            malignant_probability=pred[1],margin=pred[target]-pred[1-target]))
    result={}
    for group,magnifications in sorted(grouped.items()):
        by_mag={mag:dict(images=len(items),**{k:mean([v[k] for v in items]) for k in items[0]})
                for mag,items in sorted(magnifications.items())}
        # Equal magnification weighting precedes equal group weighting.
        scores={k:mean([v[k] for v in by_mag.values()]) for k in ('loss','malignant_probability','margin')}
        # Argmax resolves exact probability ties to class 0, matching the M2 protocol.
        probability=scores['malignant_probability']
        result[group]=dict(target=labels[group],images=sum(v['images'] for v in by_mag.values()),
            magnifications=by_mag,correct=int(probability>.5)==labels[group],**scores)
    return result


def damage(reference, candidate):
    if set(reference)!=set(candidate):raise ValueError('Groups differ')
    result={}
    for group,before in reference.items():
        after=candidate[group]
        if before['target']!=after['target'] or before['images']!=after['images'] or set(before['magnifications'])!=set(after['magnifications']):
            raise ValueError('Group support differs')
        result[group]=dict(target=before['target'],images=before['images'],
            loss_delta=after['loss']-before['loss'],
            malignant_probability_delta=after['malignant_probability']-before['malignant_probability'],
            margin_delta=after['margin']-before['margin'],
            correct_to_incorrect=before['correct'] and not after['correct'],
            incorrect_to_correct=not before['correct'] and after['correct'])
    return result


def summarize(groups,tail_fraction=.25):
    result={}
    for label,target in [('benign',0),('malignant',1)]:
        selected=[v for v in groups.values() if v['target']==target]
        if not selected:raise ValueError('Both group classes required')
        ordered=sorted([v['loss_delta'] for v in selected],reverse=True)
        size=max(1,math.ceil(len(ordered)*tail_fraction))
        result[label]=dict(groups=len(selected),images=sum(v['images'] for v in selected),
            mean_loss_delta=mean(ordered),tail_mean_loss_delta=mean(ordered[:size]),tail_groups=size,
            max_loss_delta=max(ordered),mean_malignant_probability_delta=mean([v['malignant_probability_delta'] for v in selected]),
            mean_margin_delta=mean([v['margin_delta'] for v in selected]),
            correct_to_incorrect=sum(v['correct_to_incorrect'] for v in selected),
            incorrect_to_correct=sum(v['incorrect_to_correct'] for v in selected))
    return result


def correlation(left,right):
    if len(left)!=len(right) or len(left)<3:return None
    if len(set(left))<2 or len(set(right))<2:return None
    from scipy.stats import spearmanr
    value=float(spearmanr(left,right).statistic)
    return value if math.isfinite(value) else None


def top_groups(groups,fraction=.25):
    malignant=[g for g,v in groups.items() if v['target']==1]
    return set(sorted(malignant,key=lambda g:(-groups[g]['loss_delta'],g))[:max(1,math.ceil(len(malignant)*fraction))])
