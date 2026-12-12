"""M4 physical candidate primitives and frozen selection rules.

Initial dense-parent candidates only. Iterative narrow-model reassessment and
trained comparisons are separate M4 work, not established by these primitives.
"""
import math
import torch


def candidate_groups(model,family):
    if family=='vgg':
        from breakhis.pruning import vgg_channel_layers
        return [name for name,_ in vgg_channel_layers(model)]
    if family=='resnet18':
        from breakhis.resnet_pruning import GROUPS,validate_source
        validate_source(model)
        return list(GROUPS)
    raise ValueError('M4 physical candidates support VGG and ResNet18')


def physical_candidate(model,family,group,fraction):
    """Magnitude-ranked single-group physical removal from an unchanged dense source."""
    groups=candidate_groups(model,family)
    if group not in groups:raise ValueError('Unknown physical dependency group')
    if type(fraction) not in (float,int) or not math.isfinite(fraction) or not 0<fraction<1:
        raise ValueError('Removal fraction must lie strictly between zero and one')
    ratios={name:float(fraction) if name==group else 0. for name in groups}
    if family=='vgg':
        from breakhis.pruning import prune_vgg_channels
        candidate=prune_vgg_channels(model,settings=ratios,ranking='l1')
        metadata=candidate.channel_pruning
    else:
        from breakhis.resnet_pruning import prune_resnet_channels
        candidate=prune_resnet_channels(model,settings=ratios,ranking='l1')
        metadata=candidate.channel_pruning
    before=sum(p.numel() for p in model.parameters());after=sum(p.numel() for p in candidate.parameters())
    if after>=before:raise ValueError('Candidate failed to physically reduce parameters')
    return candidate,dict(family=family,dependency_group=group,fraction=fraction,
        ranking='magnitude',dense_parameters=before,physical_parameters=after,topology=metadata)


def protection_score(summary,include_tail=True):
    values=[summary['malignant']['mean_loss_delta'],summary['benign']['mean_loss_delta']]
    if include_tail:values.append(summary['malignant']['tail_mean_loss_delta'])
    if any(type(v) not in (float,int) or not math.isfinite(v) for v in values):
        raise ValueError('Protection score requires finite signed group loss changes')
    return sum(values)


def select_candidate(candidates,variant,baseline,min_speedup=.05,sensitivity_margin=.01,specificity_margin=.02):
    """Common speed target; B/C/D/E share identical validation class constraints.

    Ranking/channel sets for each variant are supplied by its experiment runner.
    A/B/C/E select accuracy; D uses training-group mean+tail damage, D_mean omits
    the tail. Return None when no candidate is feasible; never relax margins.
    """
    if variant not in ('A','B','C','D','E','D_mean'):raise ValueError('Unknown M4 variant')
    if not 0<=min_speedup<1 or not 0<=sensitivity_margin<=1 or not 0<=specificity_margin<=1:
        raise ValueError('Invalid speed target or class-rate margin')
    for key in ('latency_ms','sensitivity','specificity'):
        if key not in baseline or not math.isfinite(baseline[key]):raise ValueError('Invalid dense reference')
    if baseline['latency_ms']<=0:raise ValueError('Dense latency must be positive')
    if any(not 0<=baseline[k]<=1 for k in ('sensitivity','specificity')):raise ValueError('Class rates must be fractions')
    feasible=[]
    for item in candidates:
        numeric=[item.get(k) for k in ('accuracy','sensitivity','specificity','latency_ms')]
        if any(type(v) not in (float,int) or not math.isfinite(v) for v in numeric):
            raise ValueError('Invalid candidate measurements')
        if item['latency_ms']<=0:raise ValueError('Candidate latency must be positive')
        if not 0<=item['accuracy']<=100 or any(not 0<=item[k]<=1 for k in ('sensitivity','specificity')):
            raise ValueError('Accuracy must be percent and class rates fractions')
        if item['latency_ms']>baseline['latency_ms']*(1-min_speedup):continue
        if variant!='A' and (item['sensitivity']<baseline['sensitivity']-sensitivity_margin
                            or item['specificity']<baseline['specificity']-specificity_margin):continue
        feasible.append(item)
    if not feasible:return None
    if variant in ('D','D_mean'):
        return min(feasible,key=lambda r:(protection_score(r['training_group_damage'],variant=='D'),r['latency_ms'],r['id']))
    return min(feasible,key=lambda r:(-r['accuracy'],r['latency_ms'],r['id']))
