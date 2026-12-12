"""Bounded M4 experiment: iterative surgery, comparisons, repeats, ablations, review.

python -B -u tools/run_m4.py --all
Only development data is used. Completed candidates and committed recovery epochs
are reused on restart. Eight-hour sessions have one-hour rests.
"""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from breakhis import experiments as e,experiment_io as io,study_execution as accounting
from breakhis.checkpoints import load_checkpoint,cpu_state,capture_random_state,restore_random_state
from tools.organize_experiments import write_text
from tools import m4_engine as engine
from tools.m4_candidates import select_candidate,protection_score
from tools.m3_analysis import group_values,damage,summarize,mean

OUT=ROOT.parent/'experiment/m4-comparison-20261206'
FOUNDATION=ROOT.parent/'experiment/m4-method-20261206'
REGISTRY=ROOT/'artifacts/baselines/baseline-confirmed-20261201/development/retained_baselines.json'
BRANCHES=('AB','C','D','E','F','D_mean','D_image','D_uniform','D_fixed')
VARIANTS=('A','B','C','D','E','F','D_mean','D_image','D_uniform','D_fixed')
FIELDS=('config.json','implementation.json','pilot.json','search.json','recovery.json','review.json')


def now():return datetime.now(timezone.utc).isoformat()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
def read(name):return e.read_json(OUT/name)
def save(name,value):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    write_text(path,json.dumps(value,indent=2,allow_nan=False)+'\n')
def frozen(name,value):
    if (OUT/name).exists():
        if read(name)!=value:raise ValueError('Frozen M4 experiment differs: '+name)
    else:save(name,value)
def status(stage,**extra):
    save('progress.json',dict(stage=stage,updated_at=now(),pid=os.getpid(),**extra))
def proof(step,files,checks):
    save(f'verification/M4_{step}.json',dict(status='verified',at=now(),checks=checks,
         outputs={name:e.digest(OUT/name) for name in files}))
    print(f'M4.{step} VERIFIED '+str(checks),flush=True)
def require(step):
    record=read(f'verification/M4_{step}.json')
    if record['status']!='verified':raise ValueError('Prior step not verified')
    for name,sha in record['outputs'].items():
        if e.digest(OUT/name)!=sha:raise ValueError('Changed M4 output '+name)


def save_model(path,payload):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    descriptor,temporary=tempfile.mkstemp(dir=path.parent,suffix='.tmp');os.close(descriptor)
    temporary=Path(temporary)
    try:
        torch.save(payload,temporary)
        for attempt in range(8):
            try:temporary.replace(path);break
            except PermissionError as error:
                if getattr(error,'winerror',None) not in (32,33) or attempt==7:raise
                time.sleep(min(2,.1*2**attempt))
    finally:temporary.unlink(missing_ok=True)


class Session:
    def __init__(self):
        self.start=time.time();self.records=read('sessions.json') if (OUT/'sessions.json').exists() else []
        self.records.append(dict(started_at=now()));save('sessions.json',self.records)
    def headroom(self,seconds=120):
        if (OUT/'PAUSE').exists():raise InterruptedError('M4 paused at committed work boundary')
        if time.time()+seconds-self.start<8*3600:return
        self.records[-1].update(ended_at=now(),status='resting');save('sessions.json',self.records)
        status('resting',resume_after_seconds=3600)
        end=time.time()+3600
        while time.time()<end:
            if (OUT/'PAUSE').exists():raise InterruptedError('M4 paused during rest')
            time.sleep(min(30,end-time.time()))
        self.start=time.time();self.records.append(dict(started_at=now()));save('sessions.json',self.records)


def prepare():
    registry=e.read_json(REGISTRY)['models'];parents=[]
    foundation=e.read_json(FOUNDATION/'verification/M4_1.json')
    for name,sha in foundation['outputs'].items():
        if e.digest(FOUNDATION/name)!=sha:raise ValueError('M4.1 changed')
    for family in ('resnet18','vgg'):
        selected=registry[family]
        for seed,entry in [(102,selected),(103,selected['confirmation'])]:
            run=e.RUNS/entry['run_id'];config=e.read_json(run/'config.json')
            parents.append(dict(model=family,seed=seed,run_id=entry['run_id'],checkpoint=entry['checkpoint'],
                checkpoint_sha256=entry['checkpoint_sha256'],configuration=config,manifest=str(run/'manifest.json'),
                manifest_sha256=e.digest(run/'manifest.json')))
    config=dict(study_id=OUT.name,parents=parents,phase='development',split='validation',final_test_inference=False,
        branches=list(BRANCHES),variants=list(VARIANTS),iterations=2,candidates_per_iteration=4,candidate_budget=8,
        fractions=[.125,.25],adaptation_steps=16,recovery_epochs=10,shortlist_per_variant=1,
        latency_targets=[.05,.15,.25],progress_minimum_speedup=.005,
        sensitivity_margin=.01,specificity_margin=.02,group_constraints=True,
        calibration_seed=404,tail_fraction=.25,session_hours=8,rest_hours=1,
        training='Fresh parent optimizer for each candidate; fixed-LR 16 steps; recovery parent recipe with cosine over 10 full epochs',
        damage_reference='Matching 16-step no-ablation adaptation of the same current checkpoint; shared sham per current source hash',
        selection='A/B share identical candidate pool. Other branches get the same maximum eight evaluations; early stops and no feasible targets are explicit.',
        full_selection='Best validation-accuracy epoch satisfying class constraints if any; otherwise best accuracy with infeasibility recorded. A has no class constraints.',
        F='CATRO fixed-cardinality trace-ratio selection on full spatial BN features; deterministic initialization; residual producer diagonals summed; CPU-latency greedy allocation replaces published FLOPs allocation',
        E='Squared post-BN gate Taylor criterion; minibatch-mean gradient squared then averaged; coupled producer gate contributions summed. Greedy latency candidate allocation; no cross-iteration EMA.',
        D_fixed='Freeze initial magnitude channel order via original-channel lineage; still measure current candidate damage. Isolates fixed versus recomputed channel ranking, not a stale damage surrogate.',
        D_uniform='Uniform allocation across all four sites, four fractions per iteration; equal evaluation budget, compare by measured latency rather than pruning percentage',
        additional_controls='Inherited versus scratch training is already measured in the frozen updated M2 matrix; included by reference with source hashes',
        sources=[dict(url='https://arxiv.org/pdf/1906.10771',criterion='Gate Taylor equations 7/9 and post-BN identity'),
                 dict(url='https://arxiv.org/html/2110.10921v2',criterion='CATRO equations 7/9/13 and Algorithm 1'),
                 dict(url='https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Tien-Ju_Yang_NetAdapt_Platform-Aware_Neural_ECCV_2018_paper.php',criterion='Measured-resource candidate allocation, adapted')],
        scope='Bounded local adaptations; no claim of bit-identical original algorithms, external replication, final-test performance or established novelty')
    frozen('config.json',config)
    frozen('implementation.json',dict(controller=e.digest(Path(__file__)),engine=e.digest(ROOT/'tools/m4_engine.py'),
        reviewer=e.digest(ROOT/'tools/review_m4.py'),
        rules=e.digest(ROOT/'tools/m4_candidates.py'),core=e.revision()['source_sha256'],registry=e.digest(REGISTRY),
        foundation=e.digest(FOUNDATION/'verification/M4_1.json'),m2=e.digest(ROOT/'artifacts/baselines/m2-updated-controls-20261201/development/m3_handoff.json')))
    for parent in parents:
        if e.digest(Path(parent['checkpoint']))!=parent['checkpoint_sha256']:raise ValueError('Changed dense baseline')
    return config


def parent_dir(parent):return 'parents/'+parent['model']+'-s'+str(parent['seed'])


def initialize(parent,data):
    import torch
    directory=parent_dir(parent);file=OUT/directory/'dense.pth';meta=directory+'/reference.json'
    if (OUT/meta).exists():
        record=read(meta)
        if e.digest(file)!=record['model_sha256']:raise ValueError('Changed dense M4 reference')
        return record
    model,payload=load_checkpoint(parent['checkpoint'],'cuda');model.eval()
    full=engine.predict(model,data.vx,parent['configuration']['training']['batch_size'])
    calibration=engine.predict(model,data.cx,parent['configuration']['training']['batch_size'])
    result=dict(parent=parent,validation_predictions=full,calibration_predictions=calibration,
        metrics=engine.metrics(data.rows,full),cpu=engine.benchmark(model,'cpu'),gpu=engine.benchmark(model,'cuda'),
        original_scores=engine.magnitude(model,parent['model']),
        data=dict(calibration=[r['path'] for r in data.calibration_rows],adaptation=[r['path'] for r in data.adaptation_rows],
                  validation=[r['path'] for r in data.rows],training_images=len(data.train_rows)),
        dense_parameters=sum(p.numel() for p in model.parameters()))
    save_model(file,engine.model_payload(model,parent['model'],dict(parent=parent['run_id'])))
    result['model_sha256']=e.digest(file);save(meta,result)
    del model,payload;torch.cuda.empty_cache()
    return result


def measurement(record):
    return dict(id=record['id'],accuracy=record['metrics']['image']['accuracy'],
        sensitivity=record['metrics']['image']['sensitivity'],specificity=record['metrics']['image']['specificity'],
        latency_ms=record['cpu']['median_ms'],training_group_damage=record['training_group_damage'])


def feasible_groups(record,reference):
    for key,margin in [('sensitivity',.01),('specificity',.02)]:
        if record['metrics']['group'][key]<reference['metrics']['group'][key]-margin:return False
    return True


def image_damage(rows,before,after):
    changes={}
    for index,(row,a,b) in enumerate(zip(rows,before,after)):
        target=int(row['label']=='malignant')
        changes[str(index)]=dict(target=target,images=1,loss_delta=-math.log(max(b[target],1e-12))+math.log(max(a[target],1e-12)),
            malignant_probability_delta=b[1]-a[1],margin_delta=(b[target]-b[1-target])-(a[target]-a[1-target]),
            correct_to_incorrect=int(a[1]>a[0])==target and int(b[1]>b[0])!=target,
            incorrect_to_correct=int(a[1]>a[0])!=target and int(b[1]>b[0])==target)
    return summarize(changes)


def evaluate_candidate(parent,data,current_path,groups,fraction,ranking,scores,trace,baseline,session):
    import torch
    source=e.digest(current_path);key=digest(dict(parent=parent['run_id'],source=source,groups=groups,fraction=fraction,ranking=ranking,
        retained_score_sha=digest(scores) if scores is not None else None,trace_sha=digest(trace) if trace is not None else None))[:16]
    name='candidates/'+parent['model']+'-s'+str(parent['seed'])+'-'+key
    if (OUT/(name+'.json')).exists():
        record=read(name+'.json')
        if e.digest(OUT/record['checkpoint'])!=record['checkpoint_sha256']:raise ValueError('Changed completed candidate')
        return record
    session.headroom(120);status('candidate',parent=parent['run_id'],candidate=key)
    tick=time.perf_counter();source_payload=torch.load(current_path,map_location='cpu',weights_only=False)
    current=engine.from_payload(source_payload)
    sham_name='shams/'+parent['model']+f'-s{parent["seed"]}-'+source[:16]+'.json'
    if (OUT/sham_name).exists():
        sham=read(sham_name)
        if sham['source_sha256']!=source:raise ValueError('Sham source differs')
    else:
        sham_model=engine.from_payload(source_payload)
        sham_start=time.perf_counter();engine.adapt(sham_model,parent,data)
        sham=dict(source_sha256=source,adaptation_steps=16,
                  calibration_predictions=engine.predict(sham_model,data.cx,parent['configuration']['training']['batch_size']),
                  seconds=time.perf_counter()-sham_start)
        save(sham_name,sham);del sham_model;torch.cuda.empty_cache()
    child,retained=engine.prune(current,parent['model'],groups,fraction,scores=scores,trace=trace)
    engine.adapt(child,parent,data)
    probs=engine.predict(child,data.vx,parent['configuration']['training']['batch_size'])
    calibration=engine.predict(child,data.cx,parent['configuration']['training']['batch_size'])
    gd=summarize(damage(group_values(data.calibration_rows,sham['calibration_predictions']),group_values(data.calibration_rows,calibration)))
    record=dict(id=key,parent=parent['run_id'],source_checkpoint=str(current_path),source_sha256=source,groups=groups,fraction=fraction,
        ranking=ranking,retained_indices=retained,metrics=engine.metrics(data.rows,probs),validation_predictions=probs,
        calibration_predictions=calibration,training_group_damage=gd,
        training_image_damage=image_damage(data.calibration_rows,sham['calibration_predictions'],calibration),
        sham_reference=sham_name,
        cpu=engine.benchmark(child,'cpu'),gpu=engine.benchmark(child,'cuda'),physical_parameters=sum(p.numel() for p in child.parameters()),
        checkpoint=name+'.pth',adaptation_steps=16,ancestor_adaptation_steps=source_payload['metadata'].get('ancestor_adaptation_steps',0)+16)
    save_model(OUT/record['checkpoint'],engine.model_payload(child,parent['model'],dict(case=key,parent=parent['run_id'],ranking=ranking,
        ancestor_adaptation_steps=record['ancestor_adaptation_steps'])))
    record.update(checkpoint_sha256=e.digest(OUT/record['checkpoint']),seconds=time.perf_counter()-tick)
    save(name+'.json',record);del child,current,source_payload;torch.cuda.empty_cache()
    print('M4 CANDIDATE '+parent['model']+f" s{parent['seed']} {key} accuracy={record['metrics']['image']['accuracy']:.2f}%",flush=True)
    return record


def choose(records,variant,reference,minimum=.05,current_latency=None):
    candidates=[r for r in records if variant=='A' or feasible_groups(r,reference)]
    measurements=[]
    for record in candidates:
        item=measurement(record)
        if variant=='D_image':item['training_group_damage']=record['training_image_damage']
        measurements.append(item)
    name='D' if variant in ('D_image','D_uniform','D_fixed') else 'B' if variant=='F' else variant
    base=dict(latency_ms=current_latency if current_latency is not None else reference['cpu']['median_ms'],
              sensitivity=reference['metrics']['image']['sensitivity'],specificity=reference['metrics']['image']['specificity'])
    choice=select_candidate(measurements,name,base,min_speedup=minimum)
    return next((r for r in records if choice and r['id']==choice['id']),None)


def branch(parent,data,reference,name,session):
    import torch
    file='search/'+parent['model']+f"-s{parent['seed']}-{name}.json"
    if (OUT/file).exists():return read(file)
    family=parent['model'];sites=([f'backbone.conv{i}' for i in (1,3,5,7)] if family=='vgg' else [f'stage{i}' for i in range(1,5)])
    current=OUT/parent_dir(parent)/'dense.pth';current_latency=reference['cpu']['median_ms'];records=[];accepted=[]
    for iteration,fraction in enumerate((.125,.25)):
        session.headroom(180)
        model=engine.from_payload(torch.load(current,map_location='cpu',weights_only=False))
        ranking='magnitude';scores=None;trace=None
        if name in ('C','E'):
            ranking='malignant-weighted-BN-Taylor' if name=='C' else 'BN-gate-Taylor'
            scores=engine.rank_gradients(model,family,data.cx,data.cy,parent['configuration']['training']['batch_size'],weighted=name=='C')
        elif name=='F':
            ranking='CATRO-trace-adaptation';trace=engine.trace_statistics(model,family,data.cx,data.cy,parent['configuration']['training']['batch_size'])
        elif name=='D_fixed':
            ranking='fixed-magnitude'
            scores={g:[reference['original_scores'][g][i] for i in model.m4_lineage[g]] for g in engine.widths(model,family)}
        del model;torch.cuda.empty_cache()
        proposed=([(sites,ratio) for ratio in ((.03125,.0625,.09375,.125) if iteration==0 else (.0625,.125,.1875,.25))]
                  if name=='D_uniform' else [([site],fraction) for site in sites])
        evaluated=[]
        for groups,ratio in proposed:
            evaluated.append(evaluate_candidate(parent,data,current,groups,ratio,ranking,scores,trace,reference,session))
        records.extend(evaluated)
        variant='A' if name=='AB' else name
        selected=choose(evaluated,variant,reference,minimum=.005,current_latency=current_latency)
        if selected is None:break
        accepted.append(selected['id']);current=OUT/selected['checkpoint'];current_latency=selected['cpu']['median_ms']
    result=dict(parent=parent['run_id'],branch=name,records=[r['id'] for r in records],accepted_path=accepted,
        candidates=len(records),candidate_budget=8,stop_reason='budget exhausted' if len(records)==8 else 'no feasible positive latency-progress candidate')
    save(file,result)
    return result


def lookup(parent,identifiers):
    result={}
    for path in (OUT/'candidates').glob(parent['model']+f"-s{parent['seed']}-*.json"):
        record=e.read_json(path)
        if record['id'] in identifiers:result[record['id']]=record
    if set(result)!=set(identifiers):raise ValueError('Missing registered candidate')
    return [result[key] for key in identifiers]


def full_recovery(parent,data,reference,variant,selected,session):
    import torch
    from torch.utils.data import DataLoader
    from breakhis.reporting import convolution_linear_macs
    directory='results/'+parent['model']+f'-s{parent["seed"]}-'+variant
    config=dict(parent=parent,variant=variant,selected_candidate=selected['id'] if selected else None,
                recovery_epochs=10,training_recipe=parent['configuration']['training'],checkpoint_criterion='validation accuracy with variant class constraints',phase='development')
    frozen(directory+'/config.json',config)
    if (OUT/(directory+'/results.json')).exists():
        result=read(directory+'/results.json')
        if result.get('model_path') and e.digest(Path(result['model_path']))!=result['model_sha256']:raise ValueError('Changed recovered model')
        return result
    if selected is None:
        result=dict(parent=parent['run_id'],model=parent['model'],seed=parent['seed'],variant=variant,status='no feasible candidate',
            reason='No short-adapted candidate satisfied the declared latency target and applicable image/group class constraints; dense reference retained without full recovery',metrics=reference['metrics'])
        save(directory+'/results.json',result);return result
    source=OUT/selected['checkpoint'];key=digest(config)[:10]
    source_payload=torch.load(source,map_location='cpu',weights_only=False)
    model=engine.from_payload(source_payload);t=parent['configuration']['training'];engine.set_seed(parent['seed']+2000,True)
    optimizer=(torch.optim.Adam(model.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay']) if t['optimizer']=='adam'
               else torch.optim.SGD(model.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'],momentum=.9))
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=10)
    history=[];start_epoch=0;best=None;best_score=None
    last=OUT/directory/'recovery-last.pth';best_file=OUT/directory/'selected-recovery.pth'
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        if saved['config']!=config:raise ValueError('Recovery resume config differs')
        model.load_state_dict(saved['model']['state_dict']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if isinstance(v,torch.Tensor):state[k]=v.to('cuda')
        history=saved['history'];start_epoch=saved['epoch'];best=saved['best'];best_score=tuple(saved['best_score'])
        restore_random_state(saved['rng'])
    tick=time.perf_counter();loader=DataLoader(data.training,batch_size=t['batch_size'],shuffle=True,num_workers=0,pin_memory=True)
    for epoch in range(start_epoch,10):
        session.headroom(180);status('full_recovery',parent=parent['run_id'],variant=variant,epoch=epoch+1,total_epochs=10)
        epoch_start=time.perf_counter()
        model.train();loss_sum=0.;count=0
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True);x=x.to('cuda');y=y.to('cuda')
            loss=torch.nn.functional.cross_entropy(model(x),y)
            if not torch.isfinite(loss):raise ValueError('Nonfinite recovery loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);optimizer.step()
            loss_sum+=loss.item()*len(y);count+=len(y)
        scheduler.step();probabilities=engine.predict(model,data.vx,t['batch_size']);measured=engine.metrics(data.rows,probabilities)
        im=measured['image'];eligible=(variant=='A' or (im['sensitivity']>=reference['metrics']['image']['sensitivity']-.01
            and im['specificity']>=reference['metrics']['image']['specificity']-.02
            and all(measured['group'][k]>=reference['metrics']['group'][k]-margin for k,margin in [('sensitivity',.01),('specificity',.02)])))
        score=(int(eligible),im['accuracy'],-im['loss'])
        history.append(dict(epoch=epoch+1,training_loss=loss_sum/count,metrics=measured,eligible=eligible,
            optimizer_steps=len(loader),training_images=count,seconds=time.perf_counter()-epoch_start))
        if best_score is None or score>best_score:
            best_score=score;best=dict(epoch=epoch+1,metrics=measured,predictions=probabilities,eligible=eligible)
            save_model(best_file,engine.model_payload(model,parent['model'],dict(config=config,epoch=epoch+1)))
        save_model(last,dict(config=config,epoch=epoch+1,model=engine.model_payload(model,parent['model'],dict(config=config)),
            optimizer=cpu_state(optimizer.state_dict()),scheduler=cpu_state(scheduler.state_dict()),rng=capture_random_state(),history=history,best=best,best_score=best_score))
        save(directory+'/history.json',history)
        print(f'M4 RECOVERY {parent["model"]} s{parent["seed"]} {variant} {epoch+1}/10 accuracy={im["accuracy"]:.2f}%',flush=True)
    del model;torch.cuda.empty_cache()
    model=engine.from_payload(torch.load(best_file,map_location='cpu',weights_only=False))
    counts=sum(engine.widths(model,parent['model']).values());dense_counts=sum(len(v) for v in reference['original_scores'].values())
    removed=1-counts/dense_counts
    encoded=f'bh-bin-all-{parent["model"]}-{variant}-p{round(10000*removed):04d}bp-s{parent["seed"]}-c{key}--retrained.pth'
    destination=OUT/directory/'models'/encoded;destination.parent.mkdir(exist_ok=True)
    if not destination.exists():os.link(best_file,destination)
    if e.digest(destination)!=e.digest(best_file):raise ValueError('Encoded checkpoint differs')
    model=model.to('cpu').eval()
    macs=convolution_linear_macs(model,torch.zeros(1,3,224,224))
    result=dict(parent=parent['run_id'],model=parent['model'],seed=parent['seed'],variant=variant,status='recovered',
        candidate=selected['id'],selected_epoch=best['epoch'],executed_epochs=10,metrics=best['metrics'],validation_predictions=best['predictions'],
        cpu=engine.benchmark(model,'cpu',repeats=200,warmup=50),gpu=engine.benchmark(model,'cuda',repeats=200,warmup=50),
        physical_parameters=sum(p.numel() for p in model.parameters()),dense_parameters=reference['dense_parameters'],
        dependency_channel_removal_fraction=removed,conv_linear_macs=macs,
        model_path=str(destination),model_sha256=e.digest(destination),model_bytes=destination.stat().st_size,
        configuration_path=str(OUT/directory/'config.json'),history_path=str(OUT/directory/'history.json'),
        ancestor_adaptation_steps=selected['ancestor_adaptation_steps'],seconds_this_recovery_attempt=time.perf_counter()-tick,
        eligible_class_constraints=best['eligible'],latency_targets={})
    save(directory+'/results.json',result);del model;torch.cuda.empty_cache()
    return result


def run(config,session):
    all_search=[];all_results=[];pilot=[]
    for parent in config['parents']:
        session.headroom(120);status('loading_training_and_validation',parent=parent['run_id'])
        data=engine.StudyData(parent);reference=initialize(parent,data)
        branches={}
        for name in BRANCHES:
            branches[name]=branch(parent,data,reference,name,session);all_search.append(branches[name])
            if not (OUT/'pilot.json').exists():
                records=lookup(parent,branches[name]['records'])
                elapsed=sum(r['seconds'] for r in records)
                pilot=dict(parent=parent['run_id'],branch=name,candidates=len(records),seconds=elapsed,
                    mean_candidate_seconds=elapsed/max(1,len(records)),calibration_images=len(data.cx),adaptation_images=len(data.ax),
                    training_images=len(data.train_rows),validation_images=len(data.rows),
                    disjoint_training_scoring_adaptation=True,max_search_candidates=4*len(BRANCHES)*8,
                    max_recovery_fits=4*len(VARIANTS),epochs_per_fit=10,session_hours=8,rest_hours=1,
                    capacity_note='Measured search cost; full-recovery epoch cost measured in first recovery and logged. No wall-time guarantee.')
                save('pilot.json',pilot);proof(2,['config.json','implementation.json','pilot.json'],dict(iterative_candidates=True,training_subsets_disjoint=True,measured_pilot=True))
        # Use the same reference timing for every final model in this family/seed.
        if not (OUT/(parent_dir(parent)+'/final_reference.json')).exists():
            import torch
            dense=engine.from_payload(torch.load(OUT/parent_dir(parent)/'dense.pth',map_location='cpu',weights_only=False))
            save(parent_dir(parent)+'/final_reference.json',dict(cpu=engine.benchmark(dense,'cpu',repeats=200,warmup=50),gpu=engine.benchmark(dense,'cuda',repeats=200,warmup=50)))
            del dense;torch.cuda.empty_cache()
        for variant in VARIANTS:
            name='AB' if variant in ('A','B') else variant
            records=lookup(parent,branches[name]['records'])
            selected=choose(records,variant,reference)
            result=full_recovery(parent,data,reference,variant,selected,session);all_results.append(result)
        del data
    save('search.json',all_search);save('recovery.json',all_results)
    proof(3,['search.json','recovery.json'],dict(variants=list(VARIANTS),matched_max_candidate_budget=8,full_recovery_epochs=10))
    proof(4,['search.json','recovery.json'],dict(backbones=['vgg','resnet18'],seeds=[102,103],parent_variant_cells=len(all_results)))
    proof(5,['search.json','recovery.json'],dict(ablations=['group versus image','mean versus tail','uniform versus adaptive','fixed versus recomputed channel ranking','accuracy versus constrained selection','short adaptation versus full recovery'],
        inherited_scratch_controls='Reused immutable updated M2 matrix; no claim of retraining every selected M4 topology from scratch'))


def review(config):
    from tools.review_m4 import review as build
    require(5);build(OUT,config)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--all',action='store_true');parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    if not args.all and not args.verify_only:parser.error('Select --all or --verify-only')
    OUT.mkdir(parents=True,exist_ok=True)
    with accounting.lease(OUT):
        config=prepare()
        if args.verify_only:
            for step in range(2,7):require(step)
            review(config);return
        import torch
        if not torch.cuda.is_available():raise ValueError('M4 bounded study requires CUDA')
        torch.set_num_threads(2);engine.set_seed(404,True)
        session=Session();run(config,session);review(config)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        if OUT.exists():status('failed',error_type=type(error).__name__,error=str(error))
        raise
