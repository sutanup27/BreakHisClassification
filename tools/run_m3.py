"""Sequential M3 pilot: frozen inputs, reset probes, group damage, ranking and stability.

python -B -u tools/run_m3.py --all
Each step verifies its outputs before advancing. Uses no final-test images.
"""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from breakhis import experiments as e,experiment_io as io,phase_artifacts as artifacts
from breakhis import study_execution as accounting,experiment_setup as setup
from breakhis.baseline_init import reference_roots
from tools.m3_analysis import group_values,damage,summarize,correlation,top_groups,mean

STUDY='m3-vulnerability-20261206'
OUT=ROOT.parent/'experiment'/STUDY
M2=ROOT/'artifacts/baselines/m2-updated-controls-20261201'
CONFIRM=ROOT/'artifacts/baselines/baseline-confirmed-20261201'
SITES={'vgg':[(f'backbone.relu{i}',f'backbone.conv{i}') for i in (1,3,5,7)],
       'resnet18':[(f'layer{i}.1',f'layer{i}.1.conv2') for i in range(1,5)]}


def now():return datetime.now(timezone.utc).isoformat()


def save(name,value):
    io.write_json(OUT/name,value,root=OUT)


def read(name):return e.read_json(OUT/name)


def frozen(name,value):
    if (OUT/name).exists():
        if read(name)!=value:raise ValueError('Frozen M3 input changed: '+name)
    else:save(name,value)


def progress(step,status,**extra):
    save('progress.json',dict(step=step,status=status,updated_at=now(),**extra))


def commit_step(step,names,checks):
    for name in names:
        if not (OUT/name).is_file():raise ValueError('Missing step output: '+name)
    report=dict(step=step,status='verified',verified_at=now(),checks=checks,
        outputs={name:e.digest(OUT/name) for name in names})
    save(f'verification/step{step}.json',report)
    print(f'M3.{step} VERIFIED: '+str(checks),flush=True)


def require(step):
    proof=read(f'verification/step{step}.json')
    if proof['status']!='verified':raise ValueError('Prior step not verified')
    for name,digest in proof['outputs'].items():
        if e.digest(OUT/name)!=digest:raise ValueError('Changed verified output: '+name)


def step1():
    completed=e.read_json(M2/'development/m2_review_completion.json')
    if not completed['completed'] or completed['required_cases']!=36:raise ValueError('M2 incomplete')
    for item in completed['outputs'].values():
        if e.digest(Path(item['path']))!=item['sha256']:raise ValueError('Changed M2 output')
    registry=e.read_json(CONFIRM/'development/retained_baselines.json')['models']
    parents=[]
    for model in ('resnet18','vgg'):
        for seed,key in [(102,registry[model]['run_id']),(103,registry[model]['confirmation']['run_id'])]:
            run=e.RUNS/key
            config,_,inputs,selection=artifacts.development(run)
            if config['training']['seed']!=seed or config['data']['magnification']!='all':raise ValueError('Parent scope differs')
            binding=selection['roles']['dense']['checkpoint']
            checkpoint=setup.verify_reference(binding,roots=reference_roots(run,inputs))
            manifest=e.read_json(run/'manifest.json')
            rows=[r for r in manifest['rows'] if r['source']=='cancer_binary']
            split_groups={s:{r['group_id'] for r in rows if r['split']==s} for s in ('train','validation','test')}
            if any(split_groups[a]&split_groups[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):
                raise ValueError('Cross-split group leakage')
            parents.append(dict(model=model,seed=seed,run_id=key,checkpoint=str(checkpoint),checkpoint_sha256=e.digest(checkpoint),
                configuration=config,manifest=str(run/'manifest.json'),manifest_sha256=e.digest(run/'manifest.json'),
                validation_groups=len(split_groups['validation'])))
    plan=dict(study_id=STUDY,phase='development',split='validation',parents=parents,sites=SITES,
        fractions=[.0625,.125],rankings=['magnitude','taylor','random'],ranking_seed=202,
        calibration_images_per_group_magnification=2,adaptation_steps=16,tail_fraction=.25,
        budget=dict(maximum_probes=96,session_hours=8,rest_hours=1),
        candidate_reset='Original parent before each probe; same adaptation seed and cached training views/order per parent',
        adaptation='Parent optimizer, LR, decay and batch; fixed LR for 16 steps; matching no-ablation sham control',
        grouping='Filename group; equal magnification within group then equal group within class',
        perturbation='VGG post-ReLU or ResNet last-block output masking; no physical shape changes',
        latency='CUDA resident batch-one hooked-forward diagnostic only; M2 physical timings remain deployment evidence',
        selection='Small bounded exploratory probe grid fixed before results; no final test access')
    # JSON normalizes tuples to arrays before immutable comparison on resume.
    plan=json.loads(json.dumps(plan))
    frozen('config.json',plan)
    frozen('implementation.json',dict(controller=e.digest(Path(__file__)),analysis=e.digest(ROOT/'tools/m3_analysis.py'),
        core=e.revision()['source_sha256'],m2_review=e.digest(M2/'development/m2_review_completion.json')))
    cases=[]
    for p in parents:
        for site,producer in SITES[p['model']]:
            for fraction in plan['fractions']:
                for ranking in plan['rankings']:
                    case=dict(parent=p['run_id'],model=p['model'],seed=p['seed'],site=site,producer=producer,
                              fraction=fraction,ranking=ranking)
                    case['id']=p['model']+f"-s{p['seed']}-"+hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()[:12]
                    cases.append(case)
    frozen('cases.json',cases)
    if len(cases)!=96 or len({c['id'] for c in cases})!=96:raise ValueError('Probe grid differs')
    commit_step(1,['config.json','implementation.json','cases.json'],dict(parents=4,probes=96,group_overlap=0,final_test_inference=False))


def mask_hook(module,channels):
    """Zero an output coordinate without mutating shared activation storage in place."""
    def hook(_module,_inputs,output):
        mask=output.new_ones((1,output.shape[1],1,1))
        mask[:,channels]=0
        return output*mask
    return module.register_forward_hook(hook)


def prepared_data(parent,plan):
    import torch
    from breakhis.data import ManifestDataset,train_transform,test_transform,set_seed
    payload=e.read_json(Path(parent['manifest']))
    rows=[r for r in payload['rows'] if r['source']=='cancer_binary']
    validation=[r for r in rows if r['split']=='validation']
    train=[r for r in rows if r['split']=='train']
    # Stable group/magnification coverage, with no validation samples in scoring/adaptation.
    from collections import defaultdict
    buckets=defaultdict(list)
    for row in train:buckets[(row['group_id'],row['magnification'])].append(row)
    chosen=[]
    for key,items in sorted(buckets.items()):
        chosen.extend(sorted(items,key=lambda r:hashlib.sha256((str(plan['ranking_seed'])+r['path']).encode()).hexdigest())[:2])
    if {r['group_id'] for r in chosen}&{r['group_id'] for r in validation}:raise ValueError('Calibration leaks into validation')
    root=Path(parent['configuration']['data']['data_root'])
    set_seed(plan['ranking_seed'],True)
    def cache(selected,transform):
        dataset=ManifestDataset(root,selected,transform)
        pairs=[dataset[i] for i in range(len(dataset))]
        return torch.stack([p[0] for p in pairs]),torch.tensor([p[1] for p in pairs])
    tx,ty=cache(chosen,train_transform);vx,vy=cache(validation,test_transform)
    return chosen,validation,tx,ty,vx,vy


def predictions(model,x,batch):
    import torch
    model.eval();result=[]
    with torch.inference_mode():
        for offset in range(0,len(x),batch):
            output=model(x[offset:offset+batch].to('cuda'))
            if not torch.isfinite(output).all():raise ValueError('Nonfinite predictions')
            result.extend(output.softmax(1).cpu().tolist())
    return result


def adapt(model,parent,x,y,steps):
    import torch
    from breakhis.data import set_seed
    set_seed(1000+parent['seed'],True)
    t=parent['configuration']['training'];batch=t['batch_size']
    opt=(torch.optim.Adam(model.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'])
         if t['optimizer']=='adam' else torch.optim.SGD(model.parameters(),lr=t['learning_rate'],momentum=.9,weight_decay=t['weight_decay']))
    gen=torch.Generator().manual_seed(1000+parent['seed'])
    order=torch.cat([torch.randperm(len(x),generator=gen) for _ in range(math.ceil(steps*batch/len(x)))])
    model.train()
    for index in range(steps):
        ids=order[index*batch:(index+1)*batch]
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(model(x[ids].to('cuda')),y[ids].to('cuda'))
        if not torch.isfinite(loss):raise ValueError('Nonfinite adaptation loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()


def scores(model,parent,rows,x,y,plan):
    import torch
    from collections import Counter
    model.eval();model.zero_grad(set_to_none=True)
    support=Counter((r['group_id'],r['magnification']) for r in rows)
    magnifications=Counter(g for g,mag in support)
    groups=len(magnifications)
    weights=torch.tensor([1/(groups*magnifications[r['group_id']]*support[(r['group_id'],r['magnification'])]) for r in rows])
    batch=parent['configuration']['training']['batch_size']
    for start in range(0,len(x),batch):
        loss=torch.nn.functional.cross_entropy(model(x[start:start+batch].to('cuda')),y[start:start+batch].to('cuda'),reduction='none')
        (loss*weights[start:start+batch].to('cuda')).sum().backward()
    result={}
    for site,producer in SITES[parent['model']]:
        module=model.get_submodule(producer);weight=module.weight
        if module.weight.grad is None:raise ValueError('Missing Taylor gradient')
        magnitude=weight.detach().abs().flatten(1).mean(1).cpu()
        taylor=(weight.detach()*weight.grad.detach()).flatten(1).sum(1).abs().cpu()
        if not torch.isfinite(taylor).all():raise ValueError('Nonfinite importance')
        result[site]=dict(magnitude=magnitude.tolist(),taylor=taylor.tolist())
    model.zero_grad(set_to_none=True)
    return result


def latency(model):
    import torch
    model.eval();generator=torch.Generator().manual_seed(202)
    x=torch.randn((1,3,224,224),generator=generator).to('cuda')
    with torch.inference_mode():
        for _ in range(8):model(x)
        torch.cuda.synchronize();times=[]
        for _ in range(20):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record();model(x);end.record();end.synchronize();times.append(start.elapsed_time(end))
    import statistics
    return dict(device='cuda',median_ms=statistics.median(times),batch=1,warmup=8,repeats=20,
        protocol='Hooked dense output-ablation diagnostic; NOT physical compact-model latency')


def step2():
    require(1)
    import torch
    from breakhis.checkpoints import load_checkpoint
    from breakhis.data import set_seed
    if not torch.cuda.is_available():raise ValueError('CUDA required for bounded M3 pilot')
    torch.set_num_threads(2)
    plan=read('config.json');cases=read('cases.json');files=[]
    start=time.time()
    for parent in plan['parents']:
        if e.digest(Path(parent['checkpoint']))!=parent['checkpoint_sha256']:raise ValueError('Changed dense parent')
        selected=[c for c in cases if c['parent']==parent['run_id']]
        parent_file='parents/'+parent['run_id']+'.json'
        expected=['probes/'+c['id']+'.json' for c in selected]
        if (OUT/parent_file).exists() and all((OUT/n).exists() for n in expected):
            files.extend([parent_file,*expected]);continue
        calibration,rows,tx,ty,vx,vy=prepared_data(parent,plan)
        set_seed(parent['seed'],True)
        model,payload=load_checkpoint(parent['checkpoint'],'cuda')
        state={k:v.detach().clone() for k,v in model.state_dict().items()}
        fingerprint=e.digest(Path(parent['checkpoint']))
        baseline=predictions(model,vx,parent['configuration']['training']['batch_size'])
        importance=scores(model,parent,calibration,tx,ty,plan)
        model.load_state_dict(state);adapt(model,parent,tx,ty,plan['adaptation_steps'])
        sham=predictions(model,vx,parent['configuration']['training']['batch_size'])
        parent_result=dict(parent=parent['run_id'],checkpoint_sha256=fingerprint,rows=rows,baseline=baseline,sham=sham,
            calibration_rows=[dict(path=r['path'],group_id=r['group_id'],magnification=r['magnification']) for r in calibration],
            importance=importance,adaptation_steps=plan['adaptation_steps'])
        if (OUT/parent_file).exists():
            old=read(parent_file)
            if old!=parent_result:raise ValueError('Parent probe preparation is not reproducible')
        else:save(parent_file,parent_result)
        files.append(parent_file)
        for case in selected:
            name='probes/'+case['id']+'.json'
            if (OUT/name).exists():
                if read(name)['case']!=case:raise ValueError('Saved probe identity differs')
                files.append(name);continue
            if (OUT/'PAUSE').exists():raise InterruptedError('M3 paused at probe boundary')
            if time.time()-start>8*3600:
                progress(2,'resting',resume_after_seconds=3600)
                until=time.time()+3600
                while time.time()<until:time.sleep(min(30,until-time.time()))
                start=time.time()
            model.load_state_dict(state)
            values=importance[case['site']];width=len(values['magnitude']);count=max(1,round(width*case['fraction']))
            if case['ranking']=='random':
                gen=torch.Generator().manual_seed(plan['ranking_seed'])
                ids=torch.randperm(width,generator=gen)[:count].sort().values.tolist()
            else:ids=sorted(sorted(range(width),key=lambda i:(values[case['ranking']][i],i))[:count])
            handle=mask_hook(model.get_submodule(case['site']),ids)
            tick=time.perf_counter()
            try:
                before=predictions(model,vx,parent['configuration']['training']['batch_size'])
                adapt(model,parent,tx,ty,plan['adaptation_steps'])
                after=predictions(model,vx,parent['configuration']['training']['batch_size'])
                timing=latency(model)
            finally:handle.remove()
            save(name,dict(case=case,checkpoint_sha256=fingerprint,removed_channels=ids,original_width=width,
                retained_width=width-len(ids),removed_score_mean={k:mean([v[i] for i in ids]) for k,v in values.items()},
                before=before,after=after,adaptation_steps=plan['adaptation_steps'],timing=timing,seconds=time.perf_counter()-tick))
            files.append(name)
            progress(2,'running',last_probe=case['id'],completed_probes=len(list((OUT/'probes').glob('*.json'))),total_probes=96)
            print('PROBE COMPLETE '+case['id'],flush=True)
        del model,payload,state,tx,ty,vx,vy
        torch.cuda.empty_cache()
    # Exhaustively verify saved probabilities, support and exact removed-channel counts.
    for case in cases:
        p=read('probes/'+case['id']+'.json');ref=read('parents/'+case['parent']+'.json')
        if p['case']!=case or p['checkpoint_sha256']!=ref['checkpoint_sha256']:raise ValueError('Probe binding differs')
        if len(set(p['removed_channels']))!=max(1,round(p['original_width']*case['fraction'])):raise ValueError('Removal count differs')
        for phase in ('before','after'):group_values(ref['rows'],p[phase])
    commit_step(2,files,dict(completed_probes=96,adaptation_steps=16,reset_per_probe=True,final_test_inference=False))


def step3():
    require(2);records=[]
    for case in read('cases.json'):
        probe=read('probes/'+case['id']+'.json');parent=read('parents/'+case['parent']+'.json')
        rows=parent['rows']
        phases={phase:group_values(rows,pred) for phase,pred in [('baseline',parent['baseline']),('sham',parent['sham']),('before',probe['before']),('after',probe['after'])]}
        records.append(dict(case=case,groups=phases,before=damage(phases['baseline'],phases['before']),after=damage(phases['sham'],phases['after'])))
    save('group_damage.json',records)
    commit_step(3,['group_damage.json'],dict(probes=len(records),signed_damage=True,post_reference='equal-budget no-ablation sham'))


def step4():
    require(3);records=[]
    for item in read('group_damage.json'):
        records.append(dict(case=item['case'],**{phase:summarize(item[phase]) for phase in ('before','after')}))
    save('balanced_summaries.json',records)
    commit_step(4,['balanced_summaries.json'],dict(probes=len(records),aggregation='equal magnification then equal group',tail_fraction=.25))


def step5():
    require(4);items=read('balanced_summaries.json');results=[]
    for parent in read('config.json')['parents']:
        for site,_ in SITES[parent['model']]:
            selected=[r for r in items if r['case']['parent']==parent['run_id'] and r['case']['site']==site]
            for phase in ('before','after'):
                for score in ('magnitude','taylor'):
                    values=[read('probes/'+r['case']['id']+'.json')['removed_score_mean'][score] for r in selected]
                    results.append(dict(parent=parent['run_id'],site=site,phase=phase,importance=score,probes=len(selected),
                        mean_damage_rho=correlation(values,[r[phase]['malignant']['mean_loss_delta'] for r in selected]),
                        tail_damage_rho=correlation(values,[r[phase]['malignant']['tail_mean_loss_delta'] for r in selected])))
    save('importance_analysis.json',results)
    commit_step(5,['importance_analysis.json'],dict(comparisons=len(results),within_parent_and_site=True,correlation='descriptive Spearman; no significance claim'))


def step6():
    require(5);items=read('group_damage.json');index={(r['case']['model'],r['case']['seed'],r['case']['site'],r['case']['fraction'],r['case']['ranking']):r for r in items}
    results=[]
    for key,left in index.items():
        model,seed,site,fraction,ranking=key
        if seed!=102:continue
        right=index[(model,103,site,fraction,ranking)]
        for phase in ('before','after'):
            groups=sorted(g for g,v in left[phase].items() if v['target']==1)
            if set(groups)!={g for g,v in right[phase].items() if v['target']==1}:raise ValueError('Seed group support differs')
            a,b=top_groups(left[phase]),top_groups(right[phase])
            results.append(dict(model=model,site=site,fraction=fraction,ranking=ranking,phase=phase,
                malignant_groups=len(groups),loss_rank_rho=correlation([left[phase][g]['loss_delta'] for g in groups],[right[phase][g]['loss_delta'] for g in groups]),
                vulnerable_tail_jaccard=len(a&b)/len(a|b),seed102_top=sorted(a),seed103_top=sorted(b)))
    magnifications=[]
    for case in read('cases.json'):
        parent=read('parents/'+case['parent']+'.json');probe=read('probes/'+case['id']+'.json')
        for mag in sorted({r['magnification'] for r in parent['rows']}):
            indices=[i for i,r in enumerate(parent['rows']) if r['magnification']==mag];rows=[parent['rows'][i] for i in indices]
            for phase,reference in [('before','baseline'),('after','sham')]:
                d=damage(group_values(rows,[parent[reference][i] for i in indices]),group_values(rows,[probe[phase][i] for i in indices]))
                magnifications.append(dict(case=case,magnification=mag,phase=phase,summary=summarize(d)))
    save('seed_stability.json',results);save('magnification_analysis.json',magnifications)
    commit_step(6,['seed_stability.json','magnification_analysis.json'],dict(seed_comparisons=len(results),magnification_comparisons=len(magnifications),biological_interpretation=False))


def step7():
    require(6)
    records=read('balanced_summaries.json');stability=read('seed_stability.json')
    text=['# M3 — malignant-group vulnerability pilot', '',
        'Development-only, pooled BreaKHis; four frozen dense parents, 96 output-channel ablation probes. No final test inference.', '',
        'Each candidate resets its parent. Post-adaptation damage is relative to a matching 16-step no-ablation control. '
        'Loss is averaged within magnification, then filename group, then class. Positive loss delta means harm; negative values remain in all outputs.', '',
        '| Model | Phase | Probes | Mean malignant loss delta | Mean worst-quarter loss delta | Mean benign loss delta | Correct-to-incorrect malignant group events |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for model in ('vgg','resnet18'):
        for phase in ('before','after'):
            selected=[r for r in records if r['case']['model']==model]
            text.append(f"| {model} | {phase} | {len(selected)} | {mean([r[phase]['malignant']['mean_loss_delta'] for r in selected]):.6f} | {mean([r[phase]['malignant']['tail_mean_loss_delta'] for r in selected]):.6f} | {mean([r[phase]['benign']['mean_loss_delta'] for r in selected]):.6f} | {sum(r[phase]['malignant']['correct_to_incorrect'] for r in selected)} |")
    text+=['', 'Group-flip events repeat across probes and are not independent patients. Correlations use six candidates per parent/site; interpret descriptively.',
        '', '## Repeatability', '']
    for model in ('vgg','resnet18'):
        selected=[r for r in stability if r['model']==model and r['phase']=='before']
        rhos=[r['loss_rank_rho'] for r in selected if r['loss_rank_rho'] is not None]
        text.append(f"- {model}: mean pre-adaptation seed rank correlation {mean(rhos) if rhos else 'undefined'}; mean worst-quarter overlap {mean([r['vulnerable_tail_jaccard'] for r in selected]):.3f}.")
    text+=['', '## Interpretation and M4 handoff', '',
        'These measurements describe whether and where small output ablations concentrate damage. '
        'A larger tail than mean alone does not establish a new finding; inspect its absolute size, group flips and cross-seed stability. '
        'Mixed or weak repeatability is a negative/limited finding, not evidence for a successful protective method.', '',
        'M4 should test group-tail-aware channel selection against magnitude, gradient and malignant-class weighting under identical budgets. '
        'Do not tune a method solely to these thirteen validation filename groups. Use training-group probes for method scores and development data for selection.', '',
        'Limitations: four sites per backbone; two fractions (6.25%, 12.5%); output masking rather than physical surgery; '
        'first-order weight Taylor proxy; one random ranking per site; only two seeds; short 16-step adaptation; '
        'filename groups rather than independently verified clinical identities. No statistical significance, pathology mechanism, or deployment speedup is claimed.', '',
        '[Configuration](config.json) · [Group damage](group_damage.json) · [Importance analysis](importance_analysis.json) · [Seed stability](seed_stability.json) · [Magnification analysis](magnification_analysis.json)']
    content='\n'.join(text)+'\n'
    io.publish(OUT/'RESULTS.md',content.encode(),root=OUT)
    save('m4_handoff.json',dict(study_id=STUDY,status='exploratory_measurements_complete',
        source_config_sha256=e.digest(OUT/'config.json'),outputs={n:str(OUT/n) for n in ('group_damage.json','balanced_summaries.json','importance_analysis.json','seed_stability.json','magnification_analysis.json')},
        inference='Method benefit remains untested; no novelty claim established'))
    commit_step(7,['RESULTS.md','m4_handoff.json'],dict(report=True,limitations_disclosed=True,final_test_inference=False))
    progress(7,'complete',report=str(OUT/'RESULTS.md'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--all',action='store_true');parser.add_argument('--step',type=int,choices=range(1,8));args=parser.parse_args()
    if not args.all and args.step is None:parser.error('Select --all or --step')
    OUT.mkdir(parents=True,exist_ok=True)
    with accounting.lease(OUT):
        for step in (range(1,8) if args.all else [args.step]):
            if step>1:
                implementation=read('implementation.json')
                if implementation['controller']!=e.digest(Path(__file__)) or implementation['analysis']!=e.digest(ROOT/'tools/m3_analysis.py'):
                    raise ValueError('Frozen M3 implementation changed')
            progress(step,'running')
            globals()['step'+str(step)]()


if __name__=='__main__':
    try:main()
    except BaseException as error:
        if OUT.exists():progress(None,'failed',error_type=type(error).__name__,error=str(error))
        raise
