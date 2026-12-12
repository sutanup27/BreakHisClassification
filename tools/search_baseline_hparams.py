"""Bounded validation-only pretrained baseline improvement, with rest/resume.

No pruning and no test inference. Previous studies remain immutable.
"""
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from breakhis import experiments as e,experiment_io as io,phase_artifacts as a,study_execution as costs

STUDY='baseline96-hparams-20261130'
# Only optimizer, LR, batch size and epochs vary. Decay and cosine stay fixed.
RECIPES={
    'resnet18':[('adam',3e-5,16,40),('adam',3e-5,64,40),('adam',3e-4,64,40),('sgd',.01,32,60),('sgd',.003,64,60),('sgd',.0003,16,40)],
    'mobilenet_v3_small':[('adam',3e-4,16,40),('adam',3e-4,64,40),('adam',.001,64,40),('sgd',.01,32,60),('sgd',.003,64,60),('sgd',.0003,16,40)],
    'vgg':[('adam',1e-5,16,40),('adam',1e-5,64,40),('adam',1e-4,64,40),('sgd',.01,32,60),('sgd',.003,64,60),('sgd',.0003,16,40)]}


def now():return datetime.now(timezone.utc).isoformat()
def passed(metrics):
    m=metrics['image_metrics']
    return m['accuracy']>=96 and m['balanced_accuracy']>=.85 and min(m['sensitivity'],m['specificity'])>=.8


def configure(root,model,index,seed):
    retained = ROOT/'artifacts/baselines/m2-baseline-improvement-20261110/configs/m2b90-resnet18-r1-s103.json'
    original = ROOT/'configs/experiments/vgg_baseline.json'
    cfg=e.read_json(retained if retained.exists() else original)
    cfg['schema_version']=2
    cfg['baseline']=dict(kind='standard',parent_selection=None,channels=None,topology_checkpoint=None,ranking=None,ranking_seed=None)
    opt,lr,batch,epochs=RECIPES[model][index]
    cfg.update(name=f'pretrained-{model}-r{index+1}-s{seed}',pruning=None)
    cfg['training'].update(model=model,pretrained=True,seed=seed,epochs=epochs,optimizer=opt,learning_rate=lr,
        batch_size=batch,weight_decay=.0001,scheduler='cosine',selection_metric='accuracy')
    # Same accepted source/split/preprocessing, fresh new numerical state and ID.
    return cfg


def publish(root,ledger):
    jobs=[];rows=[]
    for key,r in ledger['jobs'].items():
        c=r['config'];t=c['training'];m=r.get('metrics',{}).get('image_metrics',{});g=r.get('metrics',{}).get('group_metrics',{})
        jobs.append(dict(job_id=key,model=t['model'],kind='recipe_trial',scope='main',seed=t['seed'],ratio=None))
        rows.append(dict(run_id=key,model=t['model'],situation='recipe_trial',status=r['status'],seed=t['seed'],magnification='all',
            optimizer=t['optimizer'],learning_rate=t['learning_rate'],weight_decay=t['weight_decay'],scheduler=t['scheduler'],
            epochs_planned=t['epochs'],epochs_executed=r.get('executed_epochs'),selected_epoch=r.get('selected_epoch'),
            image_accuracy=m.get('accuracy'),image_balanced_accuracy=m.get('balanced_accuracy'),sensitivity=m.get('sensitivity'),
            specificity=m.get('specificity'),group_balanced_accuracy=g.get('balanced_accuracy'),quality_passed=r.get('passed'),
            phase='development',split='validation',decision_reason=r.get('error')))
        if r.get('metrics') and not r.get('passed'):rows[-1]['decision_reason']='At-least-96% / balanced / class-rate target not met; retain outcome and advance recipe'
    io.write_json(root/'jobs.json',dict(fit_jobs=jobs),root=root)
    io.write_json(root/'execution/ledger.json',ledger,root=root)
    io.write_json(root/'development/configuration_tracker.json',dict(rows=rows,choices=ledger['choices'],policy=e.read_json(root/'policy.json')),root=root)
    summary=['# Baseline LR / batch / optimizer / epoch search', '', 'Validation only; same frozen split. Target: at least 96% image accuracy.',
        '', '| Model | Best completed run | Accuracy | Exact config | Model |', '| --- | --- | ---: | --- | --- |']
    for model in RECIPES:
        completed=[(key,r) for key,r in ledger['jobs'].items() if r['config']['training']['model']==model and r['status']=='completed']
        if not completed:continue
        key,r=max(completed,key=lambda item:(item[1]['metrics']['image_metrics']['accuracy'],item[1]['metrics']['image_metrics']['balanced_accuracy']))
        selection=a.development(Path(r['run']))[3]
        binding=selection['roles']['dense']['checkpoint']
        inputs=e.read_json(Path(r['run'])/'inputs.json')
        r['selected_model']=dict(path=str(Path(inputs['checkpoint_directory'])/binding['path']),sha256=binding['sha256'],epoch=selection['roles']['dense']['epoch'])
        summary.append(f"| {model} | {key} | {r['metrics']['image_metrics']['accuracy']:.2f}% | {root/'configs'/(key+'.json')} | {r['selected_model']['path']} |")
    (root/'development/RESULTS.md').write_text('\n'.join(summary)+'\n',encoding='utf-8')
    io.write_json(root/'execution/ledger.json',ledger,root=root)
    with (root/'execution/dashboard.log').open('w',encoding='utf-8') as out:
        subprocess.run([sys.executable,str(ROOT/'tools/build_results.py')],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)


def prepare(root):
    weights=e.read_json(ROOT/'artifacts/pretrained/imagenet_sources_20261110.json')
    for source in weights:
        if e.digest(Path(source['path']))!=source['sha256']:raise ValueError('Changed downloaded ImageNet weights')
    root.mkdir(parents=True,exist_ok=False)
    archive=ROOT/'artifacts/archive/before-baseline96-hparams-20261130'
    archive.mkdir(parents=True,exist_ok=False)
    import shutil
    for source in [ROOT/'artifacts/baselines/active_study.json',ROOT/'docs/results.html',ROOT/'docs/training_configurations.csv',ROOT/'docs/research/BASELINE_RESULTS.md']:
        if source.exists():shutil.copy2(source,archive/source.name)
    # Original run/checkpoint trees and the organized experiment directories remain immutable.
    io.write_json(archive/'preserved.json',dict(previous_study=e.read_json(ROOT/'artifacts/baselines/active_study.json'),
        experiment_index=str(ROOT.parent/'experiment/INDEX.md'),note='Previous source runs and checkpoints preserved in place; snapshots stored here.'),root=ROOT)
    policy=dict(study_id=STUDY,phase='development',split='validation',minimum_image_accuracy_inclusive=96,
        minimum_balanced_accuracy=.85,minimum_sensitivity=.8,minimum_specificity=.8,maximum_trials_per_model=6,
        primary_seed=102,repeat_seed=103,session_hours=8,rest_hours=1,total_compute_hours=48,
        recipes=RECIPES,recipe_fields=['optimizer','learning_rate','batch_size','epochs'],fixed_weight_decay=.0001,fixed_scheduler='cosine',selection='Validation image accuracy, then balanced accuracy, then lower loss; no held-out test feedback',
        initialization='ImageNet1K_V1; VGG feature adapter preserves custom pooling and fresh classifier',
        archive=str(ROOT/'artifacts/archive/before-baseline96-hparams-20261130'),
        note='Finite search, no guaranteed 96% outcome. All attempted results retained; no pruning rerun until parents accepted.')
    io.write_json(root/'policy.json',policy,root=root)
    io.write_json(root/'pretrained_sources.json',weights,root=root)
    io.write_json(root/'inputs.json',dict(core=e.revision()['source_sha256'],controller=e.digest(Path(__file__)),policy=e.digest(root/'policy.json'),
        weights=e.digest(root/'pretrained_sources.json'),
        template=e.digest(ROOT/'artifacts/baselines/m2-baseline-improvement-20261110/configs/m2b90-resnet18-r1-s103.json'),manifest=e.digest(Path(configure(root,'vgg',0,102)['data']['manifest']))),root=root)
    ledger=dict(jobs={},choices={},sessions=[],status='prepared')
    io.write_json(ROOT/'artifacts/baselines/active_study.json',dict(study_id=STUDY,archive=policy['archive'],target='At least 96% validation image accuracy on both seeds'),root=ROOT)
    publish(root,ledger)


def run(root):
    if (root/'development/retained_baselines.json').exists():
        raise ValueError('Campaign closed. Use a retained configuration with a new run ID to reproduce a baseline.')
    signature=e.read_json(root/'inputs.json')
    if signature['core']!=e.revision()['source_sha256'] or signature['controller']!=e.digest(Path(__file__)) or signature['policy']!=e.digest(root/'policy.json'):
        raise ValueError('Frozen source/controller changed; restore source or use a new study ID')
    if signature['template']!=e.digest(ROOT/'artifacts/baselines/m2-baseline-improvement-20261110/configs/m2b90-resnet18-r1-s103.json'):raise ValueError('Changed fixed configuration template')
    if signature['manifest']!=e.digest(Path(configure(root,'vgg',0,102)['data']['manifest'])):raise ValueError('Changed split manifest')
    if signature['weights']!=e.digest(root/'pretrained_sources.json'):raise ValueError('Changed weight provenance')
    for source in e.read_json(root/'pretrained_sources.json'):
        if e.digest(Path(source['path']))!=source['sha256']:raise ValueError('Changed cached ImageNet weights')
    policy=e.read_json(root/'policy.json');ledger=e.read_json(root/'execution/ledger.json')
    started=time.time();deadline=started+policy['session_hours']*3600
    session=dict(started_at=now());ledger['sessions'].append(session)
    def status(value,**fields):
        ledger['status']=value
        io.write_json(root/'execution/live_status.json',dict(status=value,pid=__import__('os').getpid(),updated_at=now(),**fields),root=root)
        io.write_json(root/'execution/ledger.json',ledger,root=root)
    def headroom(model,epochs):
        nonlocal deadline,session
        if (root/'execution/PAUSE').exists():status('paused_by_request');raise InterruptedError('Manual PAUSE request')
        spent=sum(sum(a.get('seconds',0) for a in r.get('attempts',[])) for r in ledger['jobs'].values())
        estimate=(70 if model=='vgg' else 25)*epochs+600
        if spent+estimate>policy['total_compute_hours']*3600:status('budget_exhausted');raise InterruptedError('Compute allocation exhausted')
        if time.time()+estimate>deadline:
            session['ended_at']=now();session['status']='resting';status('resting',resume_at=datetime.fromtimestamp(time.time()+3600,timezone.utc).isoformat())
            until=time.time()+3600
            while time.time()<until:
                if (root/'execution/PAUSE').exists():status('paused_by_request');raise InterruptedError('Manual PAUSE request')
                time.sleep(min(30,until-time.time()))
            session=dict(started_at=now());ledger['sessions'].append(session);deadline=time.time()+8*3600
    def fit(model,index,seed):
        cfg=configure(root,model,index,seed);key=f'b96hp-{model.replace("_v3_small","")}-r{index+1}-s{seed}'
        old=ledger['jobs'].get(key)
        if old and old['status']=='completed':a.development(Path(old['run']));return old
        if old and old['status']=='failed':return old
        headroom(model,cfg['training']['epochs'])
        file=root/'configs'/(key+'.json');file.parent.mkdir(exist_ok=True)
        if file.exists() and e.read_json(file)!=cfg:raise ValueError('Frozen trial config changed')
        if not file.exists():io.write_json(file,cfg,root=root,overwrite=False)
        e.load_config(file)
        record=old or dict(config=cfg,run=str(e.RUNS/key),attempts=[])
        ledger['jobs'][key]=record;record['status']='running';attempt=dict(started_at=now());record['attempts'].append(attempt)
        publish(root,ledger);status('training',active_run=key,model=model,recipe=index+1)
        tick=time.perf_counter();print('TRAIN '+key,flush=True)
        try:
            e.run_experiment(file,run_id=key,resume=Path(record['run']).exists())
            c,state,inputs,selection=a.development(Path(record['run']))
            metrics=e.read_json(Path(record['run'])/'development/dense.metrics.json')
            record.update(status='completed',metrics=metrics,passed=passed(metrics),
                selected_epoch=selection['roles']['dense']['epoch'],executed_epochs=cfg['training']['epochs'],
                results_sha256=e.digest(Path(record['run'])/'development/results.json'))
        except Exception as error:
            record.update(status='failed',error=str(error));print('FAILED '+key+': '+str(error),flush=True)
        except BaseException:
            record['status']='interrupted';raise
        finally:
            attempt.update(seconds=time.perf_counter()-tick,ended_at=now())
            record['cost']=costs.job_cost(Path(record['run']),record['attempts']);publish(root,ledger)
        return record
    with costs.lease(root):
        for model,recipes in RECIPES.items():
            for index in range(len(recipes)):
                primary=fit(model,index,102)
                if primary.get('passed'):
                    repeat=fit(model,index,103)
                    if repeat.get('passed'):
                        t=primary['config']['training'];ledger['choices'][model]=dict(run_id=Path(primary['run']).name,
                            repeat_run_id=Path(repeat['run']).name,recipe={k:t[k] for k in ('optimizer','learning_rate','weight_decay','scheduler','batch_size','epochs')},
                            selected_epoch=primary['selected_epoch'],quality=dict(passed=True),accuracy=primary['metrics']['image_metrics']['accuracy'])
                        publish(root,ledger);break
            else:print('TARGET NOT MET: '+model,flush=True)
        complete=len(ledger['choices'])==3
        session['ended_at']=now();session['status']='complete'
        status('baseline_targets_met' if complete else 'search_exhausted_needs_review',selected_models=list(ledger['choices']))
        io.write_json(root/'development/completion.json',dict(at=now(),all_models_at_least_96_both_seeds=complete,choices=ledger['choices'],
            note='Validation only. Stronger-parent pruning comparisons and final test remain pending.'),root=root)
        publish(root,ledger)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    root=ROOT/'artifacts/baselines'/STUDY
    if args.prepare:prepare(root);print('Prepared '+str(root))
    else:run(root)


if __name__=='__main__':main()
