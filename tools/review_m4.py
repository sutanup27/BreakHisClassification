"""Verify saved M4 results, export comparisons and update completion documents."""
from pathlib import Path
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from breakhis import experiments as e
from tools.m4_engine import metrics

LABELS={'A':'Magnitude / accuracy selection','B':'Magnitude / constrained selection',
        'C':'Malignant-weighted gate Taylor','D':'Group mean + tail candidate',
        'E':'Gate Taylor / latency adaptation','F':'CATRO trace / latency adaptation',
        'D_mean':'Group mean without tail','D_image':'Image-weighted mean + tail',
        'D_uniform':'Uniform allocation','D_fixed':'Fixed initial channel ranking'}


def review(out,config):
    from tools.run_m4 import save,read,proof,require,status,choose
    import torch
    from breakhis.checkpoints import create_model
    torch.set_num_threads(2)
    searches=read('search.json');results=read('recovery.json')
    expected={(p['run_id'],variant) for p in config['parents'] for variant in config['variants']}
    if {(r['parent'],r['variant']) for r in results}!=expected or len(results)!=len(expected):
        raise ValueError('Missing or duplicate parent/variant cells')
    expected_search={(p['run_id'],b) for p in config['parents'] for b in config['branches']}
    if {(r['parent'],r['branch']) for r in searches}!=expected_search:raise ValueError('Missing search branches')
    if any(not 1<=r['candidates']<=8 or len(r['records'])!=r['candidates'] for r in searches):raise ValueError('Search budget mismatch')
    references={};rows_by_parent={};candidate_ids=set()
    for parent in config['parents']:
        if e.digest(Path(parent['checkpoint']))!=parent['checkpoint_sha256'] or e.digest(Path(parent['manifest']))!=parent['manifest_sha256']:
            raise ValueError('Changed frozen parent or split')
        base=f"parents/{parent['model']}-s{parent['seed']}"
        reference=read(base+'/reference.json');reference['final']=read(base+'/final_reference.json');references[parent['run_id']]=reference
        if e.digest(out/base/'dense.pth')!=reference['model_sha256']:raise ValueError('Changed M4 dense reference')
        manifest=e.read_json(Path(parent['manifest']))
        rows=[r for r in manifest['rows'] if r['source']=='cancer_binary' and r['split']=='validation']
        rows_by_parent[parent['run_id']]=rows
        train={r['path'] for r in manifest['rows'] if r['source']=='cancer_binary' and r['split']=='train'}
        roles=reference['data'];calibration=set(roles['calibration']);adaptation=set(roles['adaptation'])
        if calibration&adaptation or not calibration<=train or not adaptation<=train or set(roles['validation'])!={r['path'] for r in rows}:
            raise ValueError('M4 scoring/adaptation/validation roles differ')
        if metrics(rows,reference['validation_predictions'])!=reference['metrics']:raise ValueError('Dense saved metrics differ')
    for search in searches:
        for key in search['records']:
            candidate_ids.add((search['parent'],key))
    candidates={}
    for path in (out/'candidates').glob('*.json'):
        candidate=e.read_json(path);key=(candidate['parent'],candidate['id'])
        if key not in candidate_ids:continue
        if e.digest(out/candidate['checkpoint'])!=candidate['checkpoint_sha256']:raise ValueError('Changed candidate model')
        if candidate['adaptation_steps']!=16 or candidate['ancestor_adaptation_steps'] not in (16,32):raise ValueError('Unmatched adaptation budget')
        if e.digest(Path(candidate['source_checkpoint']))!=candidate['source_sha256']:raise ValueError('Changed candidate reset source')
        if metrics(rows_by_parent[candidate['parent']],candidate['validation_predictions'])!=candidate['metrics']:
            raise ValueError('Candidate saved metrics differ')
        candidates[key]=candidate
    if set(candidates)!=candidate_ids:raise ValueError('Missing verified candidate')
    rows=[];handoff=[]
    for result in results:
        reference=references[result['parent']];rows_for_parent=rows_by_parent[result['parent']]
        branch='AB' if result['variant'] in ('A','B') else result['variant']
        search=next(s for s in searches if s['parent']==result['parent'] and s['branch']==branch)
        expected_choice=choose([candidates[(result['parent'],key)] for key in search['records']],result['variant'],reference)
        if (result['status']=='recovered')!=(expected_choice is not None):raise ValueError('Shortlist feasibility was bypassed')
        if expected_choice is not None and result['candidate']!=expected_choice['id']:raise ValueError('Frozen shortlist selection differs')
        row=dict(result,label=LABELS[result['variant']],targets={})
        if result['status']=='recovered':
            if e.digest(Path(result['model_path']))!=result['model_sha256']:raise ValueError('Changed final M4 model')
            payload=torch.load(result['model_path'],map_location='cpu',weights_only=False)
            saved_config=e.read_json(Path(result['configuration_path']))
            if (payload['metadata']['config']!=saved_config or payload['metadata']['epoch']!=result['selected_epoch']
                    or saved_config['variant']!=result['variant'] or saved_config['parent']['run_id']!=result['parent']):
                raise ValueError('Model/configuration/selected-epoch binding differs')
            with torch.device('meta'):
                expected_state=create_model(payload['family'],channels=payload['channels']).state_dict()
            if set(expected_state)!=set(payload['state_dict']) or any(expected_state[k].shape!=v.shape or not torch.isfinite(v).all() for k,v in payload['state_dict'].items()):
                raise ValueError('Recovered topology/state mismatch')
            if sum(v.numel() for k,v in payload['state_dict'].items() if k.endswith('weight') or k.endswith('bias'))!=result['physical_parameters']:
                raise ValueError('Physical parameter count differs')
            if metrics(rows_for_parent,result['validation_predictions'])!=result['metrics']:raise ValueError('Recovered metrics differ')
            history=e.read_json(Path(result['history_path']))
            if len(history)!=10 or result['executed_epochs']!=10 or history[result['selected_epoch']-1]['metrics']!=result['metrics']:
                raise ValueError('Recovery history/selection differs')
            batch=saved_config['training_recipe']['batch_size'];images=reference['data']['training_images']
            if any(h['training_images']!=images or h['optimizer_steps']!=math.ceil(images/batch) for h in history):
                raise ValueError('Unmatched recovery image/step budget')
            for device in ('cpu','gpu'):
                profile=result[device]
                if profile['repeats']!=200 or profile['warmup']!=50 or profile['median_ms']<=0 or not math.isfinite(profile['median_ms']):
                    raise ValueError('Incomplete device profile')
            row['cpu_speedup']=1-result['cpu']['median_ms']/reference['final']['cpu']['median_ms']
            row['gpu_speedup']=1-result['gpu']['median_ms']/reference['final']['gpu']['median_ms']
            class_ok=result['variant']=='A' or all(result['metrics'][level][key]>=reference['metrics'][level][key]-margin
                for level in ('image','group') for key,margin in [('sensitivity',.01),('specificity',.02)])
            for target in config['latency_targets']:
                row['targets'][str(target)]=dict(feasible=row['cpu_speedup']>=target and class_ok,
                    latency_met=row['cpu_speedup']>=target,class_constraints_met=class_ok)
            handoff.append(dict(parent=result['parent'],variant=result['variant'],checkpoint=result['model_path'],sha256=result['model_sha256'],
                configuration=result['configuration_path'],targets=row['targets'],selected_epoch=result['selected_epoch']))
            save(f"results/{result['model']}-s{result['seed']}-{result['variant']}/evaluation.json",row)
        else:
            row['cpu_speedup']=0;row['gpu_speedup']=0
            row['targets']={str(t):dict(feasible=False,reason=result['reason']) for t in config['latency_targets']}
        rows.append(row)
    comparisons=[]
    for parent in config['parents']:
        subset={r['variant']:r for r in rows if r['parent']==parent['run_id']}
        proposed=subset['D']
        for other in ('B','C','E','F','D_mean','D_image','D_uniform','D_fixed'):
            reference=subset[other]
            for target in config['latency_targets']:
                comparable=proposed['targets'][str(target)]['feasible'] and reference['targets'][str(target)]['feasible']
                comparisons.append(dict(model=parent['model'],seed=parent['seed'],comparison='D versus '+other,target=target,
                    both_feasible=comparable,
                    image_accuracy_delta=proposed['metrics']['image']['accuracy']-reference['metrics']['image']['accuracy'] if comparable else None,
                    group_sensitivity_delta=proposed['metrics']['group']['sensitivity']-reference['metrics']['group']['sensitivity'] if comparable else None,
                    group_specificity_delta=proposed['metrics']['group']['specificity']-reference['metrics']['group']['specificity'] if comparable else None,
                    note='Same measured latency ceiling; not identical achieved latency. Descriptive development comparison, not paired significance.'))
    review=dict(completed=True,parent_variant_cells=len(rows),search_branches=len(searches),unique_candidates=len(candidates),
        recovered_models=sum(r['status']=='recovered' for r in rows),logical_candidate_evaluations=sum(s['candidates'] for s in searches),
        rows=rows,comparisons=comparisons,
        limits=['Development-selected; final test untouched','Only two seeds and thirteen validation filename groups',
            'Eight-candidate/two-iteration bounded search, one recovered shortlist member; no optimality claim',
            'Short-stage infeasible candidates are not given full recovery; infeasibility does not prove irrecoverable predictive harm',
            'CPU/CUDA profiles are separate resident forward measurements, not end-to-end throughput or repeated-session uncertainty',
            'Taylor and CATRO criteria are explicitly adapted: residual dependencies and latency allocation differ from original algorithms',
            'CATRO uses full spatial BN-feature trace ratios, exact fixed-cardinality iteration; replaces published FLOPs architecture allocation',
            'M2 inherited/scratch controls are contextual; not every selected M4 topology is retrained from initialization',
            'M3 did not establish persistent patient-specific vulnerability; no novelty or clinical claim follows automatically'])
    save('review.json',review)
    save('m5_handoff.json',dict(stage='development',choices=handoff,source_config_sha256=e.digest(out/'config.json'),
        final_test_inference=False,metrics_source=str(out/'review.json'),
        m2_context=str(ROOT/'artifacts/baselines/m2-updated-controls-20261201/development/m3_handoff.json')))
    lines=['# M4 — trained candidate-method comparisons', '',
        f"Completed {len(rows)} parent/variant cells, {len(searches)} searches, {len(candidates)} unique short-adaptation candidates and {review['recovered_models']} full-recovery fits.", '',
        'All results are development/validation results. CPU and GPU timings are separate. The final test remains untouched.', '',
        '| Model | Seed | Variant | Accuracy | Group sensitivity | Group specificity | CPU median | GPU median | CPU speedup | Meets 5% target + applicable constraints |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for r in rows:
        im=r['metrics']['image'];gm=r['metrics']['group']
        cpu=f"{r['cpu']['median_ms']:.2f} ms" if r['status']=='recovered' else 'Dense retained'
        gpu=f"{r['gpu']['median_ms']:.2f} ms" if r['status']=='recovered' else 'Dense retained'
        lines.append(f"| {r['model']} | {r['seed']} | {r['variant']} — {r['label']} | {im['accuracy']:.2f}% | {100*gm['sensitivity']:.2f}% | {100*gm['specificity']:.2f}% | {cpu} | {gpu} | {100*r['cpu_speedup']:.1f}% | {r['targets']['0.05']['feasible']} |")
    comparable=[c for c in comparisons if c['both_feasible'] and c['target']==.05 and c['comparison'] in ('D versus B','D versus C','D versus E','D versus F')]
    wins=sum(c['group_sensitivity_delta']>0 and c['group_specificity_delta']>=0 for c in comparable)
    lines+=['', '## Interpretation', '',
        f"At the 5% CPU target, {len(comparable)} proposed-versus-main-comparator cells are jointly feasible; {wins} show a positive group-sensitivity difference without a group-specificity loss. These are descriptive counts, not independent statistical tests.",
        'A lack of repeatable incremental benefit is a negative finding. Group-level ties do not imply identical image accuracy or loss. Inspect both seeds, both backbones, achieved latency, and the ablations before making a mechanism claim.', '',
        '## Comparator fidelity', '',
        'E preserves the squared post-BN gate Taylor expression and averages scores across training minibatches. It uses dependency-group gates and bounded latency-driven allocation, omitting the original cross-iteration EMA. '
        'F preserves CATRO graph-scatter trace ratios on full spatial features and fixed-cardinality iterative selection. BN feature locations, residual-group summation, deterministic initialization and measured-latency allocation are disclosed adaptations. Neither is presented as a bit-identical full original-paper reproduction.', '',
        '[Taylor primary paper](https://arxiv.org/pdf/1906.10771) · [CATRO primary paper](https://arxiv.org/html/2110.10921v2)', '',
        '## Limits', '',*['- '+limit for limit in review['limits']], '',
        '[Exact configuration](config.json) · [All metrics and comparisons](review.json) · [M5 handoff](m5_handoff.json)']
    from tools.organize_experiments import write_text
    write_text(out/'RESULTS.md','\n'.join(lines)+'\n')
    proof(6,['review.json','m5_handoff.json','RESULTS.md'],dict(parent_variant_cells=len(rows),all_expected_cells=True,
        recomputed_saved_metrics=True,device_profiles_complete=True,checkpoints_and_topologies_verified=True,final_test_inference=False))
    for step in range(2,7):require(step)
    # Completion metadata is published only after the exhaustive saved-result audit.
    save('completion.json',dict(completed=True,verified_steps=[1,2,3,4,5,6],M4_1=str(FOUNDATION_FILE()),
        parent_variant_cells=len(rows),unique_candidates=len(candidates),final_test_inference=False,
        report=str(out/'RESULTS.md'),claim='Bounded local experiment complete; superiority and novelty are not presumed'))
    path=ROOT/'docs/research/M4_RESULTS_REVIEW.md'
    doc='\n'.join(lines)+'\n'
    for name in ('config.json','review.json','m5_handoff.json'):
        doc=doc.replace('('+name+')','(../../../experiment/'+out.name+'/'+name+')')
    write_text(path,doc)
    tracker=ROOT/'docs/research/MILESTONE_TRACKER.md';text=tracker.read_text(encoding='utf-8');parts=text.splitlines()
    for i,line in enumerate(parts):
        if line.startswith('| 4. Proposed method and decisive comparisons'):
            fields=line.split('|');fields[2]=' Complete bounded study; M4.1-M4.6 verified ';fields[3]=f' {len(rows)} parent/variant cells, both backbones/seeds, matched budgets and verified CPU/CUDA profiles ';fields[5]=' Freeze M5 final-evaluation choices ';parts[i]='|'.join(fields)
    text='\n'.join(parts)+'\n';start=text.index('## Current step');end=text.index('\n\n',start+len('## Current step')+2)
    text=text[:start]+'## Current step\n\n**M4 bounded comparisons are complete and verified. Review M4 results and freeze the M5 final-evaluation choices. Final test remains untouched.**'+text[end:]
    write_text(tracker,text)
    progress_doc=ROOT/'docs/research/M4_PROGRESS.md';text=progress_doc.read_text(encoding='utf-8')
    text=text.replace('M4 is in progress. **M4.1 is verified; trained method comparisons have not started.**','M4 bounded local study is complete. **M4.1-M4.6 and saved-result checks are verified.**')
    for step in range(2,7):text=text.replace(f'- [ ] **M4.{step}',f'- [x] **M4.{step}')
    if '## Completed trained study' not in text:
        text+='\n## Completed trained study\n\n[M4 results review](M4_RESULTS_REVIEW.md) contains actual outcomes, infeasible targets, comparator adaptations and all limitations. Preparatory proposals above are superseded by the executed configuration linked in that report.\n'
    write_text(progress_doc,text)
    status('complete',report=str(out/'RESULTS.md'),parent_variant_cells=len(rows),unique_candidates=len(candidates))
    print('M4 COMPLETE: all cells and saved artifacts verified',flush=True)


def FOUNDATION_FILE():
    return ROOT.parent/'experiment/m4-method-20261206/verification/M4_1.json'
