"""Review verified saved M2 development artifacts; never fit or infer.

python tools/review_m2.py --study-directory artifacts/baselines/m2-model-tuning-20261109
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from breakhis import experiments as e, phase_artifacts as artifacts
from breakhis import experiment_io as io
from breakhis.baseline_init import reference_roots
from breakhis import experiment_setup as setup
from breakhis.checkpoints import read_checkpoint


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def protocol(config, inputs, selection, report):
    """Recipes may differ contextually; data and measurement policies may not."""
    b = report['benchmark']
    return dict(manifest=inputs['identity']['manifest_sha256'], data=config['data']['source'],
                magnification=config['data']['magnification'], preprocessing=selection['preprocessing'],
                classes=selection['classes'], labels=selection['class_to_idx'],
                aggregation=selection['aggregation'], threshold=selection['threshold'],
                evaluation=config['evaluation'], benchmark={k: b[k] for k in
                ('protocol', 'input_shape', 'dtype', 'input_seed', 'input_sha256', 'warmup',
                 'repeats', 'timing_method', 'excludes', 'includes', 'runtime')})


def frontier(rows):
    """Three objectives; retain ties, identities and explicit invalid diagnostics."""
    valid, diagnostics = [], []
    for row in rows:
        values = [row.get(k) for k in ('sensitivity', 'specificity', 'cpu_median_ms')]
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                or not 0 <= values[0] <= 1 or not 0 <= values[1] <= 1 or values[2] <= 0
                or row.get('benign_support', 0) <= 0 or row.get('malignant_support', 0) <= 0):
            diagnostics.append(dict(id=row['id'], reason='Missing class support or invalid objective'))
        else:
            valid.append(row)
    def dominates(a, b):
        left = (a['sensitivity'], a['specificity'], -a['cpu_median_ms'])
        right = (b['sensitivity'], b['specificity'], -b['cpu_median_ms'])
        return all(x >= y for x, y in zip(left, right)) and any(x > y for x, y in zip(left, right))
    return [r['id'] for r in valid if not any(dominates(o, r) for o in valid)], diagnostics


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=e.digest(path), bytes=path.stat().st_size)


def validate_device_profile(profile, report):
    for key in ('phase','split','run_id','model_role','config_sha256','manifest_sha256','checkpoint_sha256','preprocessing','aggregation','threshold'):
        if profile.get(key) != report.get(key): raise ValueError('Device profile binding differs: '+key)
    if not str(profile['benchmark']['runtime']['device']).startswith('cuda'):
        raise ValueError('Secondary profile is not CUDA')
    for key in ('protocol','input_shape','dtype','input_seed','input_sha256','warmup','repeats','timing_method','excludes','includes'):
        if profile['benchmark'][key] != report['benchmark'][key]: raise ValueError('Device profile measurement differs: '+key)


def verified(run, record):
    config, state, inputs, selection = artifacts.development(run)
    result = e.read_json(run/'development/results.json')
    reports = {role: artifacts.validate_report(run, config, inputs, selection, role, 'development')[0]
               for role in selection['roles']}
    if (e.digest(run/'development/results.json') != record['results_sha256']
            or result['config'] != config or result['identity'] != inputs['identity']
            or result['phase'] != 'development' or result['split'] != 'validation'
            or result['designated_role'] != selection['designated_role']
            or result['designated_metrics'] != reports[selection['designated_role']]
            or record.get('metrics') != reports[selection['designated_role']]):
        raise ValueError('Changed or inconsistent saved result: '+run.name)
    return config, state, inputs, selection, reports


def curve(run, selection):
    command = 'finetune' if selection['designated_role'] == 'finetuned' else 'train'
    history = e.read_json(run/(command+'.history.json'))['epochs']
    epoch = selection['roles'][selection['designated_role']]['epoch']
    chosen = next(r for r in history if r['epoch'] == epoch)
    return dict(command=command, executed_epochs=len(history), selected_epoch=epoch,
                selected_training_loss=chosen['training_loss'], selected_validation_loss=chosen['validation_loss'],
                last_training_loss=history[-1]['training_loss'], last_validation_loss=history[-1]['validation_loss'],
                last_validation_accuracy=history[-1]['validation_accuracy_percent'],
                late_selection=epoch >= .8*len(history), history=history)


def build(root):
    root = Path(root).resolve()
    policy = e.read_json(root/'policy.json'); ledger = e.read_json(root/'execution/ledger.json')
    jobs = {j['job_id']: j for j in e.read_json(root/'jobs.json')['fit_jobs']}
    def seeds(model):
        return policy.get('model_seeds', {}).get(model, [policy['primary_seed'], policy['repeat_seed']])
    expected = {(m, s, k, ratio) for m in ('vgg', 'resnet18')
                for s, ratios in ((seeds(m)[0], policy['ratios']), (seeds(m)[1], [policy['repeat_ratio']]))
                for ratio in ratios for k in ('l1_channel', 'random_channel', 'l1_mask', 'narrow_scratch')}
    expected |= {(m, s, 'dense_continue', None) for m in ('vgg', 'resnet18') for s in seeds(m)}
    rows, diagnostics, handoff, curves, cache, gpu = [], [], {}, {}, {}, []
    common = None; completed = set()
    def load(key):
        if key not in cache:
            record = ledger['jobs'][key]
            cache[key] = verified(Path(record['run']), record)
        return cache[key]
    by_run = {str(Path(r['run']).resolve()): k for k, r in ledger['jobs'].items() if r.get('run')}
    for key, record in ledger['jobs'].items():
        job = jobs[key]
        if record['status'] != 'completed':
            diagnostics.append(dict(run_id=key, status=record['status'], reason=record.get('reason') or record.get('error')))
            continue
        config, state, inputs, selection, reports = load(key)
        run = Path(record['run']); t = config['training']; parent = config.get('baseline', {}).get('parent_selection')
        if (t['model']!=job['model'] or t['seed']!=job['seed'] or config['data']['source']!='cancer_binary' or config['data']['magnification']!='all'):
            raise ValueError('Job metadata/main scope differs')
        parent_key = by_run.get(str(Path(parent).parent.parent.resolve())) if parent else None
        if parent and parent_key is None: raise ValueError('Parent absent from cohort')
        recipe = {k:v for k,v in t.items() if k not in ('model','seed','epochs','pretrained')}
        kind = job['kind']; case = (job['model'],job['seed'],kind,job.get('ratio'))
        if case in expected:
            if case in completed: raise ValueError('Duplicate required control')
            completed.add(case)
            choice = ledger['choices'][job['model']]['recipe']
            for k in ('optimizer','learning_rate','weight_decay','scheduler'):
                if t[k] != choice[k]: raise ValueError('Hidden control recipe difference: '+k)
            B = choice['epochs']; F = policy['recovery_epochs'][job['model']]
            planned = B+F if kind=='narrow_scratch' else F if kind=='dense_continue' else B
            if t['epochs'] != planned or config['pruning'] and config['pruning']['finetune_epochs'] != F:
                raise ValueError('Control budget mismatch')
            pc = load(parent_key)[0]
            parent_inputs=load(parent_key)[2]
            if any(inputs['identity'][k]!=parent_inputs['identity'][k] for k in ('runtime','resolved_device')):
                raise ValueError('Parent/control training runtime differs')
            if pc['training']['model'] != t['model'] or pc['training']['seed'] != t['seed']:
                raise ValueError('Different parent model or seed')
            if {k:v for k,v in pc['training'].items() if k not in ('model','seed','epochs','pretrained')} != recipe:
                raise ValueError('Parent/control recipe differs')
        curves[key] = curve(run, selection)
        cost = record['cost']
        if cost.get('unknown_work'): raise ValueError('Unresolved unknown work: '+key)
        dependencies = {key}
        if parent_key: dependencies.add(parent_key)
        topology = config.get('baseline',{}).get('topology_checkpoint')
        topology_key = None
        if topology:
            topology_key = next((k for k,r in ledger['jobs'].items() if k in Path(topology).parts), None)
            if topology_key is None: raise ValueError('Missing topology discovery cost')
            dependencies.add(topology_key)
        lifecycle_steps = sum(ledger['jobs'][k]['cost']['actual_optimizer_steps'] for k in dependencies)
        lifecycle_wall = sum(ledger['jobs'][k]['cost']['child_wall_seconds'] for k in dependencies)
        initialization = inputs.get('initialization',{})
        handoff[key] = dict(model=t['model'],seed=t['seed'],kind=kind,ratio=job.get('ratio'),
            parent_run=parent_key, topology_discovery_run=topology_key, selection=ref(run/'development/selection.json'),
            manifest=ref(run/'manifest.json'), inputs=ref(run/'inputs.json'), initialization=ref(run/'initialization.json'),
            channels=initialization.get('channels'), topology=topology, cost=cost,
            full_lifecycle_dependencies=sorted(dependencies), roles={})
        for role in dict.fromkeys([selection['designated_role'], *(['pruned'] if config['pruning'] else [])]):
            report = reports[role]; p = protocol(config,inputs,selection,report)
            if common is None: common=p
            if p != common: raise ValueError('Mixed data/measurement/phase protocol: '+key)
            if not str(report['benchmark']['runtime']['device']).startswith('cpu'):
                raise ValueError('CPU frontier requires a CPU profile')
            im=report['image_metrics']; group=report['group_metrics']; b=report['benchmark']
            parent_latency=load(parent_key)[4][load(parent_key)[3]['designated_role']]['benchmark']['latency_ms']['median'] if parent_key else b['latency_ms']['median']
            point=dict(id=key+':'+role,run_id=key,model=t['model'],seed=t['seed'],kind=kind,ratio=job.get('ratio'),
                role=role,phase='development',split='validation',selected_parent=any(c['run_id']==key for c in ledger['choices'].values()),
                parent_run=parent_key,recipe=recipe,planned_epochs=t['epochs'],recovery_epochs=(config.get('pruning') or {}).get('finetune_epochs'),
                selected_epoch=selection['roles'][role]['epoch'],executed_epochs=curves[key]['executed_epochs'],
                accuracy=im['accuracy'],balanced_accuracy=im['balanced_accuracy'],sensitivity=im['sensitivity'],specificity=im['specificity'],
                group_balanced_accuracy=group['balanced_accuracy'],benign_support=im['per_class']['benign']['support'],malignant_support=im['per_class']['malignant']['support'],
                cpu_median_ms=b['latency_ms']['median'],speedup_vs_parent=parent_latency/b['latency_ms']['median'],
                parameters=report['size']['logical_parameters'],macs=b['conv_linear_macs_per_image'],
                checkpoint_sha256=report['checkpoint_sha256'],incremental_steps=cost['actual_optimizer_steps'],
                incremental_wall_seconds=cost['child_wall_seconds'],parent_shared_steps=ledger['jobs'][parent_key]['cost']['actual_optimizer_steps'] if parent_key else 0,
                incremental_image_presentations=cost['image_presentations'],
                lifecycle_image_presentations=sum(ledger['jobs'][k]['cost']['image_presentations'] for k in dependencies),
                parent_selected_epoch=ledger['jobs'][parent_key]['selected_epoch'] if parent_key else None,
                parent_executed_epochs=ledger['jobs'][parent_key]['executed_epochs'] if parent_key else None,
                lifecycle_steps=lifecycle_steps,lifecycle_wall_seconds=lifecycle_wall,topology_discovery_run=topology_key,
                budget_note='Costs belong to the full run, not each role; lifecycle dependencies deduplicated',
                matched_stratum=f"{t['model']}/s{t['seed']}/"+fingerprint(recipe)[:12],quality=record['quality'])
            rows.append(point)
            saved_profile=record.get('cuda_profiles',{}).get(role)
            if saved_profile is None and role==selection['designated_role']:
                saved_profile=record.get('cuda_profile')
            if saved_profile:
                profile_path=Path(saved_profile['path'])
                if saved_profile.get('sha256') != e.digest(profile_path): raise ValueError('Changed CUDA profile')
                profile=e.read_json(profile_path);validate_device_profile(profile,report)
                gpu.append(dict(id=point['id'],profile=ref(profile_path),median_ms=profile['benchmark']['latency_ms']['median'],runtime=profile['benchmark']['runtime'],seconds=saved_profile.get('seconds',0)))
            handoff[key]['roles'][role]=dict(checkpoint=selection['roles'][role]['checkpoint'],
                checkpoint_roots=initialization.get('roots',{}) | {'run':str(run),'checkpoint':inputs['checkpoint_directory']},
                selected_epoch=selection['roles'][role]['epoch'],metrics=ref(run/'development'/f'{role}.metrics.json'),
                predictions=ref(run/'development'/f'{role}.predictions.json'))
        if config['pruning']:
            checkpoint_path=setup.verify_reference(selection['roles']['pruned']['checkpoint'],roots=reference_roots(run,inputs))
            payload=read_checkpoint(checkpoint_path)
            handoff[key]['selected_channels']=payload['pruning']
            handoff[key]['architecture_config']=payload['architecture_config']
            del payload
        # Preserve pruning indices/topology without unpickling or creating a model.
        checkpoint = Path(inputs['checkpoint_directory'])
        handoff[key]['pruning_metadata']=[ref(p) for p in sorted(checkpoint.glob('prune*.json'))]
    missing=expected-completed
    if missing: raise ValueError('Incomplete required matrix: '+str(sorted(missing,key=str)))
    if set(ledger['choices']) != {'vgg','resnet18','mobilenet_v3_small'} or not all(c['quality']['passed'] for c in ledger['choices'].values()):
        raise ValueError('Unresolved selected baseline quality')
    strata={}
    for row in rows: strata.setdefault(row['matched_stratum'],[]).append(row)
    frontiers={k:dict(ids=frontier(v)[0],diagnostics=frontier(v)[1],comparison='Within family/seed/recipe; budgets and topology differences disclosed') for k,v in strata.items()}
    contextual={str(seed):frontier([r for r in rows if r['seed']==seed and (r['parent_run'] or r['selected_parent'] or r['kind']=='repeat_parent')])[0]
                for seed in (policy['primary_seed'],policy['repeat_seed'])}
    totals={k:sum(r['cost'][k] for r in ledger['jobs'].values() if r['status']=='completed')
            for k in ('actual_optimizer_steps','image_presentations','child_wall_seconds','training_seconds','validation_seconds','replayed_optimizer_steps')}
    earlier=e.read_json(root.parent/policy['reference_study']/'execution/ledger.json')
    earlier_only={k:r for k,r in earlier['jobs'].items() if k not in ledger['jobs'] and r.get('attempts')}
    historical_wall=sum(sum(a.get('seconds',0) for a in r['attempts']) for r in earlier_only.values())
    result=dict(schema_version=1,phase='development',split='validation',study_id=root.name,protocol=common,
                rows=rows,diagnostics=diagnostics,matched_frontiers=frontiers,contextual_frontiers=contextual,
                contextual_note='Different families and declared recipes/budgets; descriptive, not equal-compute comparisons',
                required_cases=len(completed),choices=ledger['choices'],unique_run_cost_totals=totals,
                gpu_profile_wall_seconds=sum(g['seconds'] for g in gpu),
                total_known_wall_seconds=totals['child_wall_seconds']+historical_wall+sum(g['seconds'] for g in gpu),
                earlier_only_attempt_wall_seconds=historical_wall,combined_unique_attempt_wall_seconds=totals['child_wall_seconds']+historical_wall,
                totals_scope='Current ledger includes reused references once. Earlier pilots/abandoned cohort are separate sunk work; see reference study ledger.',
                gpu_profile_status='Complete separate CUDA profiles' if len(gpu)==len(rows) else 'Partial CUDA profiles',
                limits=['Validation-selected, not held-out test performance','Only 13 validation filename groups',
                        'Repeat seed at 50% only; no significance claim','Single CPU timing profile per candidate; no repeated-session uncertainty',
                        'Finite recipe search; early selected checkpoints do not prove convergence',
                        'Scratch controls share the family recipe without independent hyperparameter tuning',
                        'Costs cover local experiments; source ImageNet pretraining is external'])
    out=root/'development'
    for name,payload in [('baselines.json',result),('frontier.json',dict(matched=frontiers,contextual=contextual,all_points=rows,diagnostics=diagnostics)),
                         ('gpu_profiles.json',dict(status=result['gpu_profile_status'],profiles=gpu,missing=[r['id'] for r in rows if r['id'] not in {g['id'] for g in gpu}])),
                         ('m3_handoff.json',dict(schema_version=1,phase='development',runs=handoff,curves=curves,choices=ledger['choices'],source_protocol=common))]:
        io.write_json(out/name,payload,root=root)
    stream=StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
    writer.writerows({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)
    io.publish(out/'baselines.csv',stream.getvalue().encode(),root=root)
    plot(out,rows,contextual,root)
    write_review(out,result,curves,root)
    io.write_json(out/'m2_review_completion.json',dict(completed=True,at=datetime.now(timezone.utc).isoformat(),
                  required_cases=len(completed),verified_runs=len(cache),report_rows=len(rows),
                  outputs={name:ref(out/name) for name in ('baselines.json','baselines.csv','frontier.json','frontier.svg','gpu_profiles.json','quality_review.md','m3_handoff.json')},
                  limitations=result['limits']),root=root)
    return result


def plot(out, rows, frontiers, root):
    """Export the CPU detection/latency figure with specificity and support."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    import xml.etree.ElementTree as ET

    markers = {'vgg': 'o', 'resnet18': '^', 'mobilenet_v3_small': 's'}
    labels = {'vgg': 'VGG', 'resnet18': 'ResNet18', 'mobilenet_v3_small': 'MobileNetV3 Small'}
    seeds = sorted(frontiers, key=int)
    norm = Normalize(0, 1)
    cmap = plt.get_cmap('viridis')
    fig, axes = plt.subplots(1, len(seeds), figsize=(12, 5), sharey=True, squeeze=False,
                             layout='constrained')
    titles = {}
    for axis, seed in zip(axes[0], seeds):
        for row in rows:
            if str(row['seed']) != seed:
                continue
            on_front = row['id'] in frontiers[seed]
            point = axis.scatter(row['cpu_median_ms'], row['sensitivity'],
                color=cmap(norm(row['specificity'])), marker=markers[row['model']],
                s=65 if on_front else 35, edgecolor='black' if on_front else 'white',
                linewidth=1.2 if on_front else .4)
            identity = 'point-' + fingerprint(row['id'])[:16]
            point.set_gid(identity)
            titles[identity] = (row['id'] + f" | sensitivity {row['sensitivity']:.3f}"
                + f" | specificity {row['specificity']:.3f} | CPU {row['cpu_median_ms']:.2f} ms")
        axis.set_xscale('log')
        axis.set_ylim(0, 1.03)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title('Seed ' + seed)
        axis.set_xlabel('CPU median latency (ms, logarithmic scale)')
        axis.grid(True, alpha=.2)
    axes[0][0].set_ylabel('Malignant sensitivity')
    handles = [Line2D([], [], color='gray', marker=marker, linestyle='', label=labels[model])
               for model, marker in markers.items()]
    handles.append(Line2D([], [], color='black', marker='o', markerfacecolor='white',
                          linestyle='', label='Contextual frontier'))
    axes[0][0].legend(handles=handles, loc='lower left', fontsize=8)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=list(axes[0]),
                 label='Benign specificity', format=PercentFormatter(1), shrink=.8)
    fig.suptitle('M2 validation detection and CPU latency')
    support = rows[0]
    fig.supxlabel(f"Validation support: {support['benign_support']} benign / {support['malignant_support']} malignant images", fontsize=9)
    stream = StringIO()
    with matplotlib.rc_context({'svg.hashsalt': 'm2-frontier'}):
        fig.savefig(stream, format='svg', metadata={'Date': None})
    plt.close(fig)
    tree = ET.fromstring(stream.getvalue())
    for identity, title in titles.items():
        group = tree.find(".//*[@id='" + identity + "']")
        if group is not None:
            element = ET.Element('{http://www.w3.org/2000/svg}title')
            element.text = title
            group.insert(0, element)
    io.publish(out/'frontier.svg', ET.tostring(tree, encoding='utf-8'), root=root)


def write_review(out,result,curves,root):
    rows=result['rows'];primary=[r for r in rows if r['selected_parent']]
    text=['# M2 baseline quality and frontier review','',
          'Real validation-only review. All 36 required controls verified. This completes the bounded CPU-primary M2 study; final test, vulnerability findings, proposed-method claims and repeated timing uncertainty belong to later milestones.','',
          '## Selected baselines','', '| Model | Accuracy | Balanced | Sensitivity | Specificity | CPU ms | Selected / executed epoch |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in primary:
        text.append(f"| {r['model']} | {r['accuracy']:.2f}% | {r['balanced_accuracy']*100:.2f}% | {r['sensitivity']*100:.2f}% | {r['specificity']*100:.2f}% | {r['cpu_median_ms']:.2f} | {r['selected_epoch']} / {r['executed_epochs']} |")
    repeats=[r for r in rows if r['kind']=='repeat_parent']
    text += ['', '## Repeat parents', '', '| Model | Seed | Accuracy | Balanced | Change from primary accuracy |',
             '| --- | ---: | ---: | ---: | ---: |']
    for r in repeats:
        parent=next(p for p in primary if p['model']==r['model'])
        text.append(f"| {r['model']} | {r['seed']} | {r['accuracy']:.2f}% | {r['balanced_accuracy']*100:.2f}% | {r['accuracy']-parent['accuracy']:+.2f} percentage points |")
    text += ['', 'Selected primary parents meet the registered baseline acceptance policy. Their complete recipes and class rates are retained in baselines.json. Pruned models are evaluated against their own frozen parent.', '',
             '## Curves and stability','', 'Early selected checkpoints and later validation-loss increases indicate overfitting/selection sensitivity. Executing the full allowance is not evidence of convergence. The complete selected/last losses and per-epoch curves are in m3_handoff.json.','',
             '| Model | Selected train / validation loss | Last train / validation loss |', '| --- | ---: | ---: |']
    for r in primary+repeats:
        c=curves[r['run_id']];text.append(f"| {r['model']} seed {r['seed']} | {c['selected_training_loss']:.4f} / {c['selected_validation_loss']:.4f} | {c['last_training_loss']:.4f} / {c['last_validation_loss']:.4f} |")
    text += ['', '## Complete control results','', '| Model | Seed | Method | Ratio | Stage | Accuracy | Balanced | Sensitivity | Specificity | CPU ms | Speedup |', '| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        if r['parent_run']:
            text.append(f"| {r['model']} | {r['seed']} | {r['kind']} | {r['ratio']} | {r['role']} | {r['accuracy']:.2f}% | {r['balanced_accuracy']*100:.2f}% | {r['sensitivity']*100:.2f}% | {r['specificity']*100:.2f}% | {r['cpu_median_ms']:.2f} | {r['speedup_vs_parent']:.2f}x |")
    text += ['', '## Observed primary-seed comparisons', '']
    for parent in primary:
        candidates=[r for r in rows if r['parent_run']==parent['run_id'] and r['role']=='finetuned' and r['kind'] in ('l1_channel','random_channel')]
        if not candidates:continue
        ratios=sorted({r['ratio'] for r in candidates})
        improvements=[]
        for ratio in ratios:
            l1=next(r for r in candidates if r['ratio']==ratio and r['kind']=='l1_channel')
            random=next(r for r in candidates if r['ratio']==ratio and r['kind']=='random_channel')
            improvements.append(random['accuracy']-l1['accuracy'])
        fastest=min(candidates,key=lambda r:r['cpu_median_ms'])
        text.append(f"- {parent['model']} seed {parent['seed']}: random channel selection exceeded L1 image accuracy at {sum(d>1e-9 for d in improvements)}/{len(improvements)} ratios and tied at {sum(abs(d)<=1e-9 for d in improvements)}/{len(improvements)}. The fastest recovered channel candidate used {fastest['kind']} at {fastest['ratio']*100:g}%, with {fastest['accuracy']:.2f}% accuracy, {fastest['specificity']*100:.2f}% specificity and {fastest['speedup_vs_parent']:.2f}x observed CPU speedup.")
    text += ['', 'Compare every method and ratio using the table above. Image accuracy, sensitivity and specificity can move in different directions. Fifty-percent repeats quantify seed variation on the same validation groups.','',
             '## Fairness, cost and frontier','', 'Within-family/seed/recipe strata preserve shared parents, preprocessing, evaluation runtime and timing policy. Pruning and continuation receive F=10; scratch receives B+F. Scratch topology-discovery dependencies are included explicitly in lifecycle costs. Cross-family results have differing optimizers, budgets and capacities and are contextual only. Parent work is shared, not multiplied into study totals; repeated role rows do not add fits. Cost scope includes reused references once; original pilots and earlier paused controls remain separate sunk work.','',
             'Dominance maximizes malignant sensitivity and benign specificity while minimizing CPU median latency. Ties retain both identities. frontier.json retains all candidates, invalid diagnostics, matched fronts and contextual fronts; frontier.svg visualizes both seeds. Negative/zero gains are retained. Physical channel pruning reduces CPU latency; masks retain dense dimensions and can be slower. Measurements are resident synthetic batch-one forwards, excluding loading/preprocessing.','',
             '## Limitations and M3 handoff','']
    text += ['- '+x for x in result['limits']]
    text += ['- GPU measurement coverage: '+result['gpu_profile_status']+'. CPU remains the primary deployment measurement.','',
             'm3_handoff.json binds immutable selected parent checkpoints, selected epochs, seeds, prediction envelopes, filename groups/subtypes/components, manifest, initialization/topology references, pruning metadata and per-run/lifecycle costs. File hashes allow M3 to verify inputs before use. No copied weights or image data are created. M3 must compute new perturbation damage and stability; this review does not establish that hypothesis.','',
             'Machine-readable tables: baselines.json / baselines.csv. Completed/failed/unneeded recipe opportunities are all retained. The older F=5 cohort is not mixed into this F=10 comparison.']
    io.publish(out/'quality_review.md','\n'.join(text).encode(),root=root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-directory',type=Path,required=True)
    args=parser.parse_args();result=build(args.study_directory)
    print(f"M2 review verified {result['required_cases']} controls, {len(result['rows'])} saved evaluation points; no fitting/inference")


if __name__=='__main__': main()
