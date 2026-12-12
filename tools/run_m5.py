"""Sequential frozen M5 final evaluation. Each step requires verified prior outputs.

python -B -u tools/run_m5.py --step 1   # freeze before any test-image access
python -B -u tools/run_m5.py --step 2   # explicit final inference
python -B -u tools/run_m5.py --step 3   # paired group uncertainty
python -B -u tools/run_m5.py --step 4   # independent timing sessions
python -B -u tools/run_m5.py --step 5   # existing-seed/subgroup robustness
python -B -u tools/run_m5.py --step 6   # final report
python -B -u tools/run_m5.py --verify-only
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from breakhis import experiments as e
from tools.organize_experiments import write_text
from tools import m4_engine as engine,m5_analysis as analysis
from tools.run_m4 import OUT as M4,REGISTRY

OUT=ROOT.parent/'experiment/m5-final-20261207'
M2=ROOT/'artifacts/baselines/m2-updated-controls-20261201/development/m3_handoff.json'


def now():return datetime.now(timezone.utc).isoformat()
def read(name):return e.read_json(OUT/name)
def save(name,value):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    write_text(path,json.dumps(value,indent=2,allow_nan=False)+'\n')
def status(step,stage,**extra):save('progress.json',dict(step=step,stage=stage,at=now(),pid=os.getpid(),**extra))
def proof(step,files,checks):
    save(f'verification/M5_{step}.json',dict(status='verified',at=now(),outputs={n:e.digest(OUT/n) for n in files},checks=checks))
    print(f'M5.{step} VERIFIED {checks}',flush=True)
def require(step):
    record=read(f'verification/M5_{step}.json')
    if record['status']!='verified':raise ValueError('Step not verified')
    for name,sha in record['outputs'].items():
        if e.digest(OUT/name)!=sha:raise ValueError('Changed verified output: '+name)
def bound(path):return dict(path=str(path),sha256=e.digest(Path(path)))
def frozen(name,value):
    if (OUT/name).exists():
        if read(name)!=value:raise ValueError('Frozen M5 input changed: '+name)
    else:save(name,value)


def code_signature():
    return {str(p.relative_to(ROOT)):e.digest(p) for p in [Path(__file__),ROOT/'tools/m5_analysis.py',ROOT/'tools/build_m5_report.py',ROOT/'tools/m4_engine.py',ROOT/'tools/m3_analysis.py',*sorted((ROOT/'breakhis').rglob('*.py'))]}


def verify_bindings():
    plan=read('plan.json')
    if plan['source_hashes']!=code_signature():raise ValueError('Frozen execution/analysis source differs')
    for binding in [plan['manifest'],*plan['sources'].values()]:
        if e.digest(Path(binding['path']))!=binding['sha256']:raise ValueError('Changed frozen source')
    for model in plan['models']:
        for key in ('checkpoint','configuration'):
            b=model[key]
            if e.digest(Path(b['path']))!=b['sha256']:raise ValueError('Changed model/config '+model['id'])
    return plan


def freeze():
    if (OUT/'plan.json').exists():
        verify_bindings();require(1);return
    completion=e.read_json(M4/'completion.json')
    if not completion['completed']:raise ValueError('M4 incomplete')
    for n in range(2,7):
        record=e.read_json(M4/f'verification/M4_{n}.json')
        if record['status']!='verified' or any(e.digest(M4/k)!=v for k,v in record['outputs'].items()):raise ValueError('M4 verification failed')
    registry=e.read_json(REGISTRY)['models'];m4plan=e.read_json(M4/'config.json');handoff=e.read_json(M4/'m5_handoff.json');m2=e.read_json(M2)
    models=[]
    for family,retained in registry.items():
        for seed,entry in [(102,retained),(103,retained['confirmation'])]:
            run=ROOT/'artifacts/experiments'/entry['run_id'];config=run/'config.json'
            models.append(dict(id=f'{family}-s{seed}-dense',family=family,seed=seed,method='dense',role='Dense reference' if family!='mobilenet_v3_small' else 'Compact architecture reference',
                source_run=entry['run_id'],parent=None,checkpoint=bound(Path(entry['checkpoint'])),configuration=bound(config),format='standard'))
    for choice in handoff['choices']:
        r=next(x for x in m4plan['parents'] if x['run_id']==choice['parent'])
        models.append(dict(id=f"{r['model']}-s{r['seed']}-{choice['variant']}",family=r['model'],seed=r['seed'],method=choice['variant'],
            role='M4 recovered',source_run=choice['parent'],parent=f"{r['model']}-s{r['seed']}-dense",
            checkpoint=bound(Path(choice['checkpoint'])),configuration=bound(Path(choice['configuration'])),format='m4',
            development_targets=choice['targets']))
    # Fixed representative M2 controls, not selected using test outcomes.
    for run,r in m2['runs'].items():
        if r['model'] not in ('vgg','resnet18') or r['seed']!=102:continue
        if not (r['kind']=='dense_continue' or (r['kind'] in ('l1_channel','narrow_scratch') and r['ratio']==.5)):continue
        role='finetuned' if 'finetuned' in r['roles'] else 'dense';binding=r['roles'][role];cp=binding['checkpoint']
        path=Path(binding['checkpoint_roots'][cp['root']])/cp['path']
        if e.digest(path)!=cp['sha256']:raise ValueError('M2 control hash differs')
        models.append(dict(id=f"{r['model']}-s102-m2-{r['kind']}",family=r['model'],seed=102,method='m2-'+r['kind'],role='M2 contextual control',
            source_run=run,parent=f"{r['model']}-s102-dense",checkpoint=bound(path),configuration=bound(ROOT/'artifacts/experiments'/run/'config.json'),format='standard'))
    manifest=Path(m4plan['parents'][0]['manifest']);all_rows=e.read_json(manifest)['rows'];rows=[r for r in all_rows if r['source']=='cancer_binary']
    splits={s:{r['group_id'] for r in rows if r['split']==s} for s in ('train','validation','test')}
    if any(splits[a]&splits[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):raise ValueError('Group leakage')
    for key in ('sha256','pixel_sha256','patient_id'):
        support={s:{r[key] for r in rows if r['split']==s} for s in splits}
        if any(support[a]&support[b] for a,b in [('train','test'),('validation','test')]):raise ValueError('Test overlap: '+key)
    canonical={r['path']:r for r in rows}
    for model in models:
        cfg=e.read_json(Path(model['configuration']['path']))
        data=cfg['parent']['configuration']['data'] if model['format']=='m4' else cfg['data']
        candidate=e.read_json(Path(data['manifest']))['rows']
        relevant={r['path']:r for r in candidate if r['source']=='cancer_binary'}
        if relevant!=canonical:raise ValueError('Model split differs '+model['id'])
    primary=[dict(left='resnet18-s103-D',right='resnet18-s103-B',kind='Proposed versus constrained magnitude')]
    comparisons=primary+[dict(left=m['id'],right=m['parent'],kind='Pruned/control versus matched dense') for m in models if m['parent']]
    plan=dict(study='m5-final-20261207',frozen_at=now(),phase='final',split='test',models=models,manifest=bound(manifest),
        data_root=m4plan['parents'][0]['configuration']['data']['data_root'],
        sources=dict(m4_review=bound(M4/'review.json'),m4_handoff=bound(M4/'m5_handoff.json'),m2_handoff=bound(M2),registry=bound(REGISTRY)),
        source_hashes=code_signature(),git=e.revision(),threshold=.5,tie_break='benign',
        preprocessing='Existing deterministic test_transform: resize256/center-crop224/ImageNet normalization',
        group_aggregation='Equal mean within magnification, then equal mean across available magnifications; one prediction per filename/duplicate group',
        comparisons=comparisons,bootstrap_repeats=5000,bootstrap_seed=505,
        bootstrap='Class-stratified group bootstrap; preserve paired models; report each seed separately, never duplicate groups as independent seed observations',
        decision='Primary descriptive comparison: D versus B, ResNet18 seed103. Report 95% paired CIs; no multiplicity-adjusted confirmatory superiority claim. Preservation requires lower CI >= -0.01 sensitivity and >= -0.02 specificity; latency target >=5%.',
        benchmarks=dict(sessions=3,repeats=100,warmup=30,order_seed=505,batch_size=1,cpu_threads=2,precision='float32',input=[1,3,224,224],
            separation='Fresh separately invoked processes; randomized order; same host, no power-cycle/device reset. End-to-end includes hash-verified decode, transform, transfer, inference and group aggregation.'),
        robustness='Existing seed102/103 fits, paired seed summaries, per-magnification and subtype support/errors. No new training after final-test access.',
        replication_scope='One BreaKHis grouped split only. Additional folds/new seeds/external dataset not performed; no cross-dataset generalization claim.',
        no_test_tuning=True,test_support=dict(images=sum(r['split']=='test' for r in rows),groups=len(splits['test']),
            labels=dict(Counter(r['label'] for r in rows if r['split']=='test'))))
    if len(models)!=22 or len({m['id'] for m in models})!=22:raise ValueError('Unexpected frozen matrix')
    frozen('plan.json',plan);verify_bindings()
    proof(1,['plan.json'],dict(models=len(models),group_and_duplicate_isolation=True,threshold_locked=True,test_pixels_accessed=False,comparisons_locked=True))


def load_model(entry,device='cpu'):
    import torch
    if entry['format']=='m4':return engine.from_payload(torch.load(entry['checkpoint']['path'],map_location='cpu',weights_only=False),device)
    from breakhis.checkpoints import load_checkpoint
    return load_checkpoint(entry['checkpoint']['path'],device)[0]


def test_rows(plan):
    return [r for r in e.read_json(Path(plan['manifest']['path']))['rows'] if r['source']=='cancer_binary' and r['split']=='test']


def final_inference(plan):
    require(1)
    import torch
    from breakhis.data import ManifestDataset,test_transform
    from breakhis.reporting import convolution_linear_macs
    rows=test_rows(plan);dataset=ManifestDataset(plan['data_root'],rows,test_transform)
    x=torch.stack([dataset[i][0] for i in range(len(dataset))]);records=[]
    save('test_rows.json',rows)
    for i,entry in enumerate(plan['models']):
        name='results/'+entry['id']+'/test.json';status(2,'inference',model=entry['id'],index=i+1,total=len(plan['models']))
        if (OUT/name).exists():
            result=read(name)
            if result['checkpoint']!=entry['checkpoint'] or result['metrics']!=analysis.evaluate(rows,result['probabilities']):raise ValueError('Cached test result differs')
        else:
            model=load_model(entry,'cuda');t=time.perf_counter();probabilities=engine.predict(model,x,32 if entry['family']!='vgg' else 16)
            torch.cuda.synchronize();seconds=time.perf_counter()-t
            model=model.to('cpu').eval()
            with torch.inference_mode():macs=convolution_linear_macs(model,torch.zeros(1,3,224,224))
            # Portable original format without optimizer/RNG state; never overwrite source.
            payload=torch.load(entry['checkpoint']['path'],map_location='cpu',weights_only=False)
            for key in ('training_state','optimizer','scheduler','rng'):payload.pop(key,None)
            artifact=OUT/'results'/entry['id']/'models'/('bh-bin-all-'+entry['id']+'--frozen.pth');artifact.parent.mkdir(parents=True,exist_ok=True)
            torch.save(payload,artifact)
            result=dict(id=entry['id'],checkpoint=entry['checkpoint'],configuration=entry['configuration'],phase='final',split='test',threshold=.5,
                row_paths=[r['path'] for r in rows],probabilities=probabilities,metrics=analysis.evaluate(rows,probabilities),
                parameters=sum(p.numel() for p in model.parameters()),conv_linear_macs=macs,inference_seconds=seconds,
                inference_artifact=bound(artifact),inference_artifact_bytes=artifact.stat().st_size,optimizer_removed=True)
            # Verify inference-only export reproduces the exact source state.
            copy_entry=dict(entry,checkpoint=dict(path=str(artifact)));restored=load_model(copy_entry)
            if any(not torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items()):raise ValueError('Export weight mismatch')
            save(name,result);del model,restored,payload;torch.cuda.empty_cache()
        records.append(dict(id=entry['id'],file=name,sha256=e.digest(OUT/name)))
        print(f"M5 TEST {i+1}/{len(plan['models'])} {entry['id']} accuracy={result['metrics']['image']['accuracy']:.2f}%",flush=True)
    save('inference.json',records);audit_inference(plan)
    proof(2,['inference.json','test_rows.json',*[r['file'] for r in records]],dict(models=len(records),identical_test_rows=True,metrics_recomputed=True,exports_verified=True,no_training=True))


def audit_inference(plan):
    rows=test_rows(plan)
    if read('test_rows.json')!=rows:raise ValueError('Changed row alignment')
    records=read('inference.json')
    if {r['id'] for r in records}!={m['id'] for m in plan['models']}:raise ValueError('Incomplete final matrix')
    for binding in records:
        r=read(binding['file'])
        if e.digest(OUT/binding['file'])!=binding['sha256'] or r['row_paths']!=[x['path'] for x in rows] or r['metrics']!=analysis.evaluate(rows,r['probabilities']):raise ValueError('Invalid final predictions')
        if e.digest(Path(r['inference_artifact']['path']))!=r['inference_artifact']['sha256']:raise ValueError('Export changed')


def results():return {r['id']:read(r['file']) for r in read('inference.json')}


def uncertainty(plan):
    require(2);rows=read('test_rows.json');all_results=results();first=next(iter(all_results.values()))
    ordered,targets,draws=analysis.draws_for(first['metrics']['groups'],plan['bootstrap_repeats'],plan['bootstrap_seed'])
    samples={key:analysis.bootstrap_values(rows,r['probabilities'],ordered,targets,draws) for key,r in all_results.items()}
    intervals={key:{metric:analysis.interval(values) for metric,values in sample.items()} for key,sample in samples.items()}
    paired=[]
    for comparison in plan['comparisons']:
        left,right=comparison['left'],comparison['right']
        diff={k:analysis.interval(samples[left][k]-samples[right][k]) for k in samples[left]}
        point=dict(group_sensitivity=all_results[left]['metrics']['group']['sensitivity']-all_results[right]['metrics']['group']['sensitivity'],
            group_specificity=all_results[left]['metrics']['group']['specificity']-all_results[right]['metrics']['group']['specificity'],
            group_balanced_accuracy=all_results[left]['metrics']['group']['balanced_accuracy']-all_results[right]['metrics']['group']['balanced_accuracy'],
            image_accuracy=(all_results[left]['metrics']['image']['accuracy']-all_results[right]['metrics']['image']['accuracy'])/100)
        paired.append(dict(comparison,point_difference=point,intervals=diff,
            preservation_supported=diff['group_sensitivity']['low']>=-.01 and diff['group_specificity']['low']>=-.02,
            sensitivity_improvement_supported=diff['group_sensitivity']['low']>0 and diff['group_specificity']['low']>=0))
    save('uncertainty.json',dict(intervals=intervals,paired=paired,repeats=len(draws),groups=ordered,
        class_groups=dict(Counter(int(t) for t in targets)),seed=plan['bootstrap_seed'],
        limits='Conditional on fitted models and this single split. Small-group and ceiling bootstrap intervals can be degenerate; zero observed errors do not prove population-perfect performance. No seed pooling or confirmatory multiplicity-adjusted claim.'))
    if len(paired)!=len(plan['comparisons']) or any(not math.isfinite(v[k]) for row in intervals.values() for v in row.values() for k in ('low','high')):raise ValueError('Uncertainty incomplete')
    proof(3,['uncertainty.json'],dict(paired_comparisons=len(paired),bootstrap_repeats=len(draws),class_stratified_groups=True,seed_observations_not_duplicated=True))


def timing_session(plan,number):
    require(3)
    import torch
    import psutil
    from breakhis.data import ManifestDataset,test_transform
    from breakhis.reporting import runtime_report
    protocol=plan['benchmarks'];order=list(plan['models']);random.Random(protocol['order_seed']+number).shuffle(order)
    rows=test_rows(plan)
    # Fixed spread across magnifications; timing subset chosen without consulting predictions.
    selected=[next(r for r in rows if r['magnification']==mag) for mag in sorted({r['magnification'] for r in rows})]
    hardware=dict(runtime_report(torch.device('cuda')),ram_bytes=psutil.virtual_memory().total,
        process_id=os.getpid(),power_mode='Not controlled/queried; same host session',
        nvidia_smi=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,pstate,power.limit','--format=csv,noheader'],capture_output=True,text=True).stdout.strip())
    records=[]
    for index,entry in enumerate(order):
        name=f"timing/session{number}/{entry['id']}.json";status(4,'timing',session=number,model=entry['id'],index=index+1,total=len(order))
        if (OUT/name).exists():records.append(name);continue
        model=load_model(entry,'cpu').eval();profiles={};e2e={};memory={}
        for device,label in [('cpu','cpu'),('cuda','gpu')]:
            model=model.to(device)
            if device=='cuda':
                torch.cuda.empty_cache();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();baseline=torch.cuda.memory_allocated()
            profiles[label]=engine.benchmark(model,device,repeats=protocol['repeats'],warmup=protocol['warmup'])
            if device=='cuda':memory=dict(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                cuda_baseline_allocated_bytes=baseline,scope='Allocator peak since reset for resident batch-one profile; includes resident model, excludes other processes')
            times=[];dataset=ManifestDataset(plan['data_root'],selected,test_transform)
            with torch.inference_mode():
                for repeat in range(3):
                    if device=='cuda':torch.cuda.synchronize()
                    tick=time.perf_counter();probabilities=[]
                    for i in range(len(dataset)):
                        x,y=dataset[i];p=model(x.unsqueeze(0).to(device)).softmax(1).cpu().tolist()[0];probabilities.append(p)
                    engine.metrics(selected,probabilities)
                    if device=='cuda':torch.cuda.synchronize()
                    times.append((time.perf_counter()-tick)*1000)
            e2e[label]=dict(samples_total_ms=times,images_per_repeat=len(dataset),median_ms_per_image=statistics.median(times)/len(dataset),
                throughput_images_per_second=1000*len(dataset)/statistics.median(times),
                scope='Sequential batch-one hash-verified read/decode/transform + transfer + inference + subset aggregation; OS filesystem cache uncontrolled; four fixed images, not full-test throughput')
        save(name,dict(id=entry['id'],session=number,checkpoint=entry['checkpoint'],profiles=profiles,end_to_end=e2e,memory=memory,
            cpu_rss_snapshot_bytes=psutil.Process().memory_info().rss,cpu_rss_scope='Point-in-time RSS after profiling, not peak inference memory',hardware=hardware))
        records.append(name);del model;torch.cuda.empty_cache()
        print(f'M5 TIMING session {number} {index+1}/{len(order)} {entry["id"]}',flush=True)
    save(f'timing/session{number}.json',dict(session=number,order=[m['id'] for m in order],files={n:e.digest(OUT/n) for n in records},hardware=hardware))


def summarize_timing(plan):
    files=[];summaries={};sessions=[read(f'timing/session{n}.json') for n in range(1,4)]
    if len({s['hardware']['process_id'] for s in sessions})!=3:raise ValueError('Timing sessions must be separate processes')
    for session in sessions:
        if set(session['order'])!={m['id'] for m in plan['models']}:raise ValueError('Incomplete timing session')
        for name,sha in session['files'].items():
            if e.digest(OUT/name)!=sha:raise ValueError('Changed timing sample')
            files.append(name)
    for entry in plan['models']:
        records=[read(f'timing/session{n}/{entry["id"]}.json') for n in range(1,4)];summary={}
        for device in ('cpu','gpu'):
            profiles=[r['profiles'][device] for r in records]
            if any(len(p['samples_ms'])!=plan['benchmarks']['repeats'] or p['warmup']!=plan['benchmarks']['warmup'] or any(not math.isfinite(t) or t<=0 for t in p['samples_ms']) for p in profiles):raise ValueError('Invalid timing profile')
            medians=[p['median_ms'] for p in profiles]
            summary[device]=dict(session_medians_ms=medians,median_of_session_medians_ms=statistics.median(medians),
                session_p95_ms=[p['p95_ms'] for p in profiles],min_median_ms=min(medians),max_median_ms=max(medians),
                median_end_to_end_ms_per_image=statistics.median(r['end_to_end'][device]['median_ms_per_image'] for r in records))
        summaries[entry['id']]=summary
    paired=[]
    for comparison in plan['comparisons']:
        a,b=comparison['left'],comparison['right']
        values={device:[1-x/y for x,y in zip(summaries[a][device]['session_medians_ms'],summaries[b][device]['session_medians_ms'])] for device in ('cpu','gpu')}
        paired.append(dict(comparison,speedup_fractions=values,cpu_target_5_percent_all_sessions=all(v>=.05 for v in values['cpu'])))
    save('timing.json',dict(models=summaries,paired=paired,sessions=3,scope='Three separate randomized-order processes on one host; iteration timing variation is not independent device replication'))
    proof(4,['timing.json',*[f'timing/session{n}.json' for n in range(1,4)],*files],dict(models=len(summaries),sessions=3,cpu_gpu_separate=True,raw_samples_saved=True,end_to_end_measured=True))


def robustness(plan):
    require(4);all_results=results();groups={};repeats=[]
    for entry in plan['models']:groups.setdefault((entry['family'],entry['method']),{})[entry['seed']]=entry['id']
    for (family,method),seeds in sorted(groups.items()):
        if set(seeds)=={102,103}:
            records=[all_results[seeds[s]]['metrics'] for s in (102,103)]
            repeats.append(dict(family=family,method=method,seeds=seeds,
                image_accuracy=[r['image']['accuracy'] for r in records],group_sensitivity=[r['group']['sensitivity'] for r in records],
                group_specificity=[r['group']['specificity'] for r in records],
                image_accuracy_range_pp=abs(records[0]['image']['accuracy']-records[1]['image']['accuracy'])))
    support={}
    for field in ('magnification','subtype'):
        support[field]={value:dict(images=sum(r[field]==value for r in read('test_rows.json')),groups=len({r['group_id'] for r in read('test_rows.json') if r[field]==value})) for value in sorted({r[field] for r in read('test_rows.json')})}
    subgroups={key:dict(by_magnification=r['metrics']['by_magnification'],by_subtype=r['metrics']['by_subtype']) for key,r in all_results.items()}
    save('robustness.json',dict(existing_seed_repeats=repeats,support=support,subgroups=subgroups,
        proposed_repeatability='D had a recovered candidate in only one of four parent/seed cells in M4; no two-seed proposed-method replication is available.',
        additional_training=False,additional_grouped_folds=False,external_dataset=False,
        scope='Feasible single-split robustness assessment complete; subgroups exploratory, absent subtypes not evaluated. No extra fits or selection after seeing test results.'))
    if len(repeats)!=5 or len(subgroups)!=len(plan['models']):raise ValueError('Robustness matrix incomplete')
    proof(5,['robustness.json'],dict(existing_two_seed_comparisons=len(repeats),subgroup_support_recorded=True,no_post_test_tuning=True,external_replication_not_claimed=True))


def report(plan):
    require(5)
    from tools.build_m5_report import build
    build(plan)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--step',type=int,choices=range(1,7));parser.add_argument('--timing-session',type=int,choices=(1,2,3));parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(2);engine.set_seed(505,True)
    try:
        if args.verify_only:
            plan=verify_bindings()
            for step in range(1,7):require(step)
            audit_inference(plan);print('M5 ALL STEPS VERIFIED',flush=True);return
        if args.step==1:status(1,'freezing');freeze();status(1,'complete');return
        plan=verify_bindings()
        if args.timing_session:require(3);timing_session(plan,args.timing_session);return
        if args.step is None:parser.error('Choose --step or --verify-only')
        for step in range(1,args.step):require(step)
        status(args.step,'running')
        if args.step==2:final_inference(plan)
        elif args.step==3:uncertainty(plan)
        elif args.step==4:summarize_timing(plan)
        elif args.step==5:robustness(plan)
        elif args.step==6:report(plan)
        status(args.step,'complete')
    except BaseException as error:
        status(args.step or 4,'failed',error_type=type(error).__name__,error=str(error));raise


if __name__=='__main__':main()
