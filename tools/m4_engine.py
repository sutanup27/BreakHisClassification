"""M4 iterative physical surgery, published-criterion adaptations and data isolation.

Independent of the immutable M1/M2 checkpoint format. Saved M4 models explicitly
carry their dynamic topology and channel lineage; no L1 label is attached to a
gradient- or trace-ranked model.
"""
import copy
import hashlib
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from breakhis.checkpoints import create_model
from breakhis.models.resnet import ChannelResNet18
from breakhis.models.vgg import VGG
from breakhis.resnet_pruning import producers
from breakhis.data import ManifestDataset,train_transform,test_transform,set_seed
from breakhis.reporting import classification_metrics,CLASSES
from tools.m3_analysis import group_values,damage,summarize


def graph(model,family):
    if family=='vgg':
        return {f'backbone.conv{i}':[(f'backbone.conv{i}',f'backbone.bn{i}')] for i in range(8)}
    if family=='resnet18':return producers()
    raise ValueError('Unsupported M4 family')


def widths(model,family):
    return {group:model.get_submodule(members[0][0]).out_channels for group,members in graph(model,family).items()}


def topology(model,family):
    if family=='vgg':return [model.get_submodule(f'backbone.conv{i}').out_channels for i in range(8)]
    return dict(version=1,stage_widths=[model.get_submodule(f'layer{s}.0.conv2').out_channels for s in range(1,5)],
        hidden_widths=[[model.get_submodule(f'layer{s}.{b}.conv1').out_channels for b in range(2)] for s in range(1,5)])


@torch.no_grad()
def rebuild(model,family,retained):
    """Apply arbitrary valid retained indices to dense OR already narrowed models."""
    original=widths(model,family)
    if set(retained)!=set(original):raise ValueError('Every dependency group must be specified')
    ids={}
    for group,width in original.items():
        values=retained[group]
        if not values or values!=sorted(set(values)) or any(type(i) is not int or i<0 or i>=width for i in values):
            raise ValueError('Invalid dependency indices')
        ids[group]=torch.tensor(values,device=next(model.parameters()).device,dtype=torch.long)
    if family=='vgg':channels=[len(ids[f'backbone.conv{i}']) for i in range(8)]
    else:channels=dict(version=1,stage_widths=[len(ids[f'stage{s}']) for s in range(1,5)],
            hidden_widths=[[len(ids[f'layer{s}.{b}.hidden']) for b in range(2)] for s in range(1,5)])
    with torch.random.fork_rng(devices=[]):
        child=create_model(family,channels=channels)
    child=child.to(device=next(model.parameters()).device,dtype=next(model.parameters()).dtype)
    def conv(name,out,inp):
        child.get_submodule(name).weight.copy_(model.get_submodule(name).weight[out][:,inp])
    def bn(name,index):
        old,new=model.get_submodule(name),child.get_submodule(name)
        for key in ('weight','bias','running_mean','running_var'):getattr(new,key).copy_(getattr(old,key)[index])
        new.num_batches_tracked.copy_(old.num_batches_tracked);new.eps=old.eps;new.momentum=old.momentum
    if family=='vgg':
        previous=torch.arange(3,device=next(model.parameters()).device)
        for i in range(8):
            keep=ids[f'backbone.conv{i}'];conv(f'backbone.conv{i}',keep,previous);bn(f'backbone.bn{i}',keep);previous=keep
        child.fc2.weight.copy_(model.fc2.weight[:,previous]);child.fc2.bias.copy_(model.fc2.bias)
    else:
        conv('conv1',ids['stage1'],torch.arange(3,device=next(model.parameters()).device));bn('bn1',ids['stage1'])
        for s in range(1,5):
            output=ids[f'stage{s}']
            for b in range(2):
                name=f'layer{s}.{b}';inputs=ids[f'stage{s-1}'] if s>1 and b==0 else output;hidden=ids[name+'.hidden']
                conv(name+'.conv1',hidden,inputs);bn(name+'.bn1',hidden)
                conv(name+'.conv2',output,hidden);bn(name+'.bn2',output)
                if s>1 and b==0:conv(name+'.downsample.0',output,inputs);bn(name+'.downsample.1',output)
        child.fc.weight.copy_(model.fc.weight[:,ids['stage4']]);child.fc.bias.copy_(model.fc.bias)
    child.train(model.training)
    lineage=getattr(model,'m4_lineage',{g:list(range(w)) for g,w in original.items()})
    child.m4_lineage={g:[lineage[g][i] for i in retained[g]] for g in retained}
    return child


def magnitude(model,family):
    return {group:torch.stack([model.get_submodule(conv).weight.detach().abs().flatten(1).mean(1).cpu()
                              for conv,bn in members]).mean(0).tolist() for group,members in graph(model,family).items()}


def prune(model,family,groups,fraction,scores=None,trace=None):
    """Select by true ranking provenance; trace uses fixed-cardinality optimization."""
    sizes=widths(model,family);scores=scores if scores is not None else magnitude(model,family)
    kept={g:list(range(w)) for g,w in sizes.items()}
    for group in groups:
        count=max(1,sizes[group]-max(1,round(sizes[group]*fraction)))
        if trace is not None:
            kept[group]=trace_select(*trace[group],count)
        else:
            values=scores[group]
            if len(values)!=sizes[group] or any(not math.isfinite(v) for v in values):raise ValueError('Ranking width/values differ')
            kept[group]=sorted(sorted(range(sizes[group]),key=lambda i:(-values[i],i))[:count])
    child=rebuild(model,family,kept)
    if sum(p.numel() for p in child.parameters())>=sum(p.numel() for p in model.parameters()):raise ValueError('No physical reduction')
    return child,kept


def trace_select(between,within,keep):
    """CATRO fixed-cardinality diagonal trace ratio (Alg.1), deterministic start.

    Sort b-lambda*w instead of exp(b-lambda*w): exp is monotone and would overflow.
    Full feature-map spatial dimensions are retained in scatter estimates.
    Architecture allocation uses measured CPU latency instead of CATRO's FLOPs.
    """
    b=torch.as_tensor(between,dtype=torch.float64);w=torch.as_tensor(within,dtype=torch.float64)
    if b.ndim!=1 or b.shape!=w.shape or not 1<=keep<=len(b) or not torch.isfinite(b).all() or not torch.isfinite(w).all():
        raise ValueError('Invalid trace vectors')
    if (b<0).any() or (w<0).any():raise ValueError('Scatter diagonals must be nonnegative')
    ids=list(range(keep));best=float(b[ids].sum()/w[ids].sum().clamp_min(1e-12))
    for _ in range(100):
        score=b-best*w;new=sorted(sorted(range(len(b)),key=lambda i:(-float(score[i]),i))[:keep])
        ratio=float(b[new].sum()/w[new].sum().clamp_min(1e-12))
        if ratio<best-1e-8:raise ValueError('Trace-ratio optimization decreased')
        ids=new
        if ratio-best<=1e-9:return ids
        best=ratio
    raise ValueError('Trace-ratio optimization failed to converge')


def rank_gradients(model,family,x,y,batch,weighted=False):
    """Squared BN-gate Taylor contribution, averaged across calibration minibatches.

    Matches Molchanov et al. gate expression (gamma*dL/dgamma+beta*dL/dbeta)^2.
    Coupled residual producers are summed before squaring, explicitly adapted
    to our shared channel-removal dependency groups; no EMA across iterations.
    """
    model.eval();result={g:torch.zeros(w) for g,w in widths(model,family).items()};batches=0
    for start in range(0,len(x),batch):
        model.zero_grad(set_to_none=True)
        output=model(x[start:start+batch].to('cuda'));target=y[start:start+batch].to('cuda')
        weight=output.new_tensor([1.,2.]) if weighted else None
        torch.nn.functional.cross_entropy(output,target,weight=weight).backward()
        for group,members in graph(model,family).items():
            gate=sum((model.get_submodule(bn).weight.detach()*model.get_submodule(bn).weight.grad.detach()
                      +model.get_submodule(bn).bias.detach()*model.get_submodule(bn).bias.grad.detach()) for conv,bn in members)
            result[group]+=gate.square().cpu()
        batches+=1
    model.zero_grad(set_to_none=True)
    if any(not torch.isfinite(v).all() for v in result.values()):raise ValueError('Nonfinite Taylor score')
    return {g:(v/batches).tolist() for g,v in result.items()}


def trace_statistics(model,family,x,y,batch):
    """Exact full-spatial scatter diagonals, bounded streaming accumulation."""
    model.eval();statistics={};handles=[];targets=None
    def capture(name):
        def hook(module,inputs,output):
            value=output.detach().double()
            entry=statistics.setdefault(name,dict(total=torch.zeros_like(value[0]),classes=[torch.zeros_like(value[0]) for _ in range(2)],
                square=torch.zeros(value.shape[1],device=value.device,dtype=torch.float64),counts=[0,0]))
            entry['total']+=value.sum(0);entry['square']+=value.square().sum((0,2,3))
            for label in (0,1):
                entry['classes'][label]+=value[targets==label].sum(0);entry['counts'][label]+=int((targets==label).sum())
        return hook
    for group,members in graph(model,family).items():
        for conv,bn in members:handles.append(model.get_submodule(bn).register_forward_hook(capture(bn)))
    try:
        with torch.inference_mode():
            for start in range(0,len(x),batch):
                targets=y[start:start+batch].to('cuda');model(x[start:start+batch].to('cuda'))
    finally:
        for handle in handles:handle.remove()
    result={}
    for group,members in graph(model,family).items():
        between=[];within=[]
        for conv,bn in members:
            entry=statistics[bn]
            if min(entry['counts'])<1:raise ValueError('Trace score requires both classes')
            class_square=sum(total.square()/count for total,count in zip(entry['classes'],entry['counts'])).sum((1,2))
            between.append((class_square-entry['total'].square().sum((1,2))/sum(entry['counts'])).clamp_min(0).cpu())
            within.append((entry['square']-class_square).clamp_min(0).cpu())
        result[group]=(torch.stack(between).sum(0).tolist(),torch.stack(within).sum(0).tolist())
    return result


class StudyData:
    def __init__(self,parent):
        import json
        manifest=json.loads(Path(parent['manifest']).read_text(encoding='utf-8'))
        rows=[r for r in manifest['rows'] if r['source']=='cancer_binary']
        self.train_rows=[r for r in rows if r['split']=='train'];self.rows=[r for r in rows if r['split']=='validation']
        test={r['group_id'] for r in rows if r['split']=='test'}
        if test&{r['group_id'] for r in self.train_rows+self.rows}:raise ValueError('Final groups overlap')
        buckets=defaultdict(list)
        for row in self.train_rows:buckets[(row['group_id'],row['magnification'])].append(row)
        calibration=[];adaptation=[]
        for key,items in sorted(buckets.items()):
            ordered=sorted(items,key=lambda r:hashlib.sha256(('404'+r['path']).encode()).hexdigest())
            calibration.extend(ordered[:2]);adaptation.extend(ordered[2:4])
        if not adaptation or {r['path'] for r in calibration}&{r['path'] for r in adaptation}:raise ValueError('Training subsets overlap')
        self.calibration_rows=calibration;self.adaptation_rows=adaptation
        if {r['group_id'] for r in self.train_rows}&{r['group_id'] for r in self.rows}:
            raise ValueError('Training/validation group overlap')
        if any({r['label'] for r in subset}!={'benign','malignant'} for subset in (calibration,adaptation,self.rows)):
            raise ValueError('Both classes required in every experiment role')
        root=parent['configuration']['data']['data_root'];set_seed(404,True)
        def cache(selected,transform):
            dataset=ManifestDataset(root,selected,transform);items=[dataset[i] for i in range(len(dataset))]
            return torch.stack([x for x,y in items]),torch.tensor([y for x,y in items])
        self.cx,self.cy=cache(calibration,test_transform)
        self.ax,self.ay=cache(adaptation,train_transform)
        self.vx,self.vy=cache(self.rows,test_transform)
        self.training=ManifestDataset(root,self.train_rows,train_transform)


def adapt(model,parent,data,steps=16):
    set_seed(parent['seed']+1000,True);t=parent['configuration']['training'];batch=t['batch_size']
    optimizer=(torch.optim.Adam(model.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay']) if t['optimizer']=='adam'
               else torch.optim.SGD(model.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'],momentum=.9))
    gen=torch.Generator().manual_seed(parent['seed']+1000)
    order=torch.cat([torch.randperm(len(data.ax),generator=gen) for _ in range(math.ceil(steps*batch/len(data.ax)))])
    model.train()
    for index in range(steps):
        ids=order[index*batch:(index+1)*batch];optimizer.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(model(data.ax[ids].to('cuda')),data.ay[ids].to('cuda'))
        if not torch.isfinite(loss):raise ValueError('Nonfinite candidate loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);optimizer.step()


def predict(model,x,batch):
    model.eval();result=[]
    with torch.inference_mode():
        for start in range(0,len(x),batch):
            output=model(x[start:start+batch].to(next(model.parameters()).device))
            if not torch.isfinite(output).all():raise ValueError('Nonfinite prediction')
            result.extend(output.softmax(1).cpu().tolist())
    return result


def metrics(rows,probabilities):
    targets=[int(r['label']=='malignant') for r in rows]
    values=classification_metrics(targets,[int(p[1]>p[0]) for p in probabilities],CLASSES)
    values['loss']=sum(-math.log(max(p[t],1e-12)) for p,t in zip(probabilities,targets))/len(targets)
    groups=group_values(rows,probabilities)
    gm=classification_metrics([g['target'] for g in groups.values()],[int(g['malignant_probability']>.5) for g in groups.values()],CLASSES)
    return dict(image=values,group=gm,groups=groups)


def benchmark(model,device,repeats=30,warmup=10):
    import statistics
    previous=next(model.parameters()).device;model=model.to(device).eval()
    generator=torch.Generator().manual_seed(202);x=torch.randn((1,3,224,224),generator=generator).to(device)
    times=[]
    with torch.inference_mode():
        for _ in range(warmup):model(x)
        if device=='cuda':torch.cuda.synchronize()
        for _ in range(repeats):
            if device=='cuda':
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();model(x);b.record();b.synchronize();times.append(a.elapsed_time(b))
            else:
                start=time.perf_counter();model(x);times.append((time.perf_counter()-start)*1000)
    model.to(previous)
    return dict(device=device,batch_size=1,input_shape=[1,3,224,224],input_seed=202,warmup=warmup,repeats=repeats,
        median_ms=statistics.median(times),p95_ms=sorted(times)[min(len(times)-1,math.ceil(.95*len(times))-1)],
        protocol='resident forward, float32; loading and preprocessing excluded',samples_ms=times)


def model_payload(model,family,metadata):
    return dict(format='m4-physical-v1',family=family,channels=topology(model,family),
        state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        lineage=copy.deepcopy(getattr(model,'m4_lineage',{g:list(range(w)) for g,w in widths(model,family).items()})),
        metadata=metadata)


def from_payload(payload,device='cuda'):
    if payload.get('format')!='m4-physical-v1':raise ValueError('Not an M4 physical checkpoint')
    model=create_model(payload['family'],channels=payload['channels']);model.load_state_dict(payload['state_dict'],strict=True)
    model.m4_lineage=copy.deepcopy(payload['lineage'])
    return model.to(device)
