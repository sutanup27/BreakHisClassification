"""Finish saved recipe search, confirm frozen winners, and rerun matched M2 controls.

Development/validation only. Existing searches and old parent/control studies stay intact.
Run with: python -u tools/refresh_baselines.py
"""
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from breakhis import experiments as e, experiment_io as io, phase_artifacts as artifacts
from breakhis import study_execution as accounting, experiment_setup as setup
from breakhis.baseline_init import reference_roots
from tools.complete_m2 import RetainedStudy
from tools.model_recipe_study import RecipeStudy, SessionBoundary, quality

SEARCHES = ('baseline96-20261130', 'baseline96-hparams-20261130')
CONFIRM = 'baseline-confirmed-20261201'
CONTROLS = 'm2-updated-controls-20261201'
MODELS = ('resnet18', 'vgg', 'mobilenet_v3_small')
RECIPE_FIELDS = ('optimizer', 'learning_rate', 'batch_size', 'epochs', 'weight_decay', 'scheduler')


def now():
    return datetime.now(timezone.utc).isoformat()


def choose(records):
    """Lock seed-102 winners before seeing confirmation results; stable tie break."""
    selected = {}
    for model in MODELS:
        candidates = [(key, r) for key, r in records.items()
                      if r['status'] == 'completed' and r['config']['training']['model'] == model
                      and r['config']['training']['seed'] == 102
                      and r['config']['pruning'] is None
                      and r['config']['baseline']['kind'] == 'standard']
        if not candidates:
            raise ValueError('No eligible primary baseline: ' + model)
        key, record = min(candidates, key=lambda item: (
            -item[1]['metrics']['image_metrics']['accuracy'],
            -item[1]['metrics']['image_metrics']['balanced_accuracy'],
            item[1]['metrics']['image_metrics']['loss'], item[0]))
        selected[model] = dict(run_id=key, configuration=copy.deepcopy(record['config']),
                               selected_epoch=record['selected_epoch'])
    return selected


def frozen_json(path, value, root):
    if path.exists():
        if e.read_json(path) != value:
            raise ValueError('Frozen artifact changed: ' + str(path))
    else:
        io.write_json(path, value, root=root, overwrite=False)


class FollowupStudy(RetainedStudy):
    """Reuse the established fit, pruning, profiling and verification implementations."""
    def __init__(self, stage, retained, parents):
        self.root = ROOT/'artifacts/baselines'/(CONFIRM if stage == 'confirmation' else CONTROLS)
        self.root.mkdir(parents=True, exist_ok=True)
        self.file = self.root/'policy.json'
        self.retained = retained
        self.parents = parents
        self.template = copy.deepcopy(retained['vgg']['configuration'])
        self.policy = dict(study_id=self.root.name, reference_study=SEARCHES[-1] if stage == 'confirmation' else CONFIRM,
            primary_seed=102, repeat_seed=103, model_seeds={'vgg':[102,103], 'resnet18':[102,103]},
            ranking_seed=202, ratios=[.25,.5,.75], repeat_ratio=.5,
            recovery_epochs={'vgg':10,'resnet18':10}, session_hours=8, rest_hours=1,
            quality=dict(minimum_image_accuracy_percent=90, minimum_image_balanced_accuracy=0,
                minimum_sensitivity=0, minimum_specificity=0, minimum_group_balanced_accuracy=0),
            acceptance='Retain validation-selected recipes; disclose second-seed accuracy and class rates. 96% remains unmet unless measured.',
            selection_policy='Highest seed-102 validation accuracy, balanced accuracy, lower loss, run ID; winner locked before seed-103 confirmation',
            stage=stage)
        frozen_json(self.file, self.policy, self.root)
        signature = dict(core=e.revision()['source_sha256'], controller=e.digest(Path(__file__)),
            executor=e.digest(ROOT/'tools/model_recipe_study.py'),
            matrix=e.digest(ROOT/'tools/complete_m2.py'), reviewer=e.digest(ROOT/'tools/review_m2.py'),
            selected=hashlib.sha256(json.dumps(retained, sort_keys=True).encode()).hexdigest())
        frozen_json(self.root/'inputs.json', signature, self.root)
        file = self.root/'execution/ledger.json'
        self.ledger = e.read_json(file) if file.exists() else dict(jobs={},choices={},sessions=[],next_order=0)
        self.jobs = e.read_json(self.root/'jobs.json')['fit_jobs'] if (self.root/'jobs.json').exists() else []
        for model, selected in retained.items():
            keys = [(selected['run_id'], 'parent')]
            if stage == 'controls':
                keys.append((selected['confirmation']['run_id'], 'repeat_parent'))
            for key, kind in keys:
                if key not in self.ledger['jobs']:
                    record = copy.deepcopy(parents[key])
                    self.jobs.append(dict(job_id=key,model=model,seed=record['config']['training']['seed'],kind=kind,scope='main'))
                    self.ledger['jobs'][key] = record
                    self.capture(key, 'selected baseline' if kind == 'parent' else 'second-seed confirmation', True)
            t = selected['configuration']['training']
            self.ledger['choices'][model] = dict(run_id=selected['run_id'],
                recipe={k:t[k] for k in RECIPE_FIELDS},
                quality=quality(self.ledger['jobs'][selected['run_id']]['metrics'],self.policy['quality']),
                selected_epoch=selected['selected_epoch'])
        self.save()

    @staticmethod
    def key(model, seed, kind, config, ratio):
        token = hashlib.sha256(json.dumps(dict(config=config,kind=kind,ratio=ratio),sort_keys=True).encode()).hexdigest()[:10]
        return f'm2u-{model.replace("_v3_small", "")}-{kind}-s{seed}-{token}'

    def run(self, model, seed, kind, config, deadline, ratio=None):
        if kind == 'repeat_parent':
            for key, record in self.ledger['jobs'].items():
                if record['status'] != 'completed':
                    continue
                saved = record['config']
                if (saved['training']['model'] == model and saved['training']['seed'] == seed
                        and saved['baseline']['kind'] == 'standard' and saved['pruning'] is None
                        and all(saved['training'][k] == config['training'][k] for k in RECIPE_FIELDS)):
                    self.verify(key)
                    return key
        return RecipeStudy.run(self, model, seed, kind, config, deadline, ratio)

    def finish_documents(self):
        source = self.root/'development/quality_review.md'
        io.publish(ROOT/'docs/research/M2_RESULTS_REVIEW.md', source.read_bytes(), root=ROOT)
        update_tracker('Complete; updated parents, 36 controls and CPU/CUDA profiles verified',
            'Updated-parent controls completed. M3 vulnerability analysis is next. Evidence: '
            + str(self.root/'development/m2_review_completion.json'))
        subprocess.run([sys.executable,str(ROOT/'tools/build_docs.py')],cwd=ROOT,check=True)


def update_tracker(status, note):
    path = ROOT/'docs/research/MILESTONE_TRACKER.md'
    text = path.read_text(encoding='utf-8')
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith('| 2. Dense and conventional pruning baselines |'):
            parts = line.split('|')
            parts[2] = ' ' + status + ' '
            parts[5] = ' Complete updated-parent comparison study before M3 ' if status.startswith('Reopened') else ' Specify M3 vulnerability analysis '
            lines[index] = '|'.join(parts)
    text = '\n'.join(lines) + '\n'
    heading = '## Updated baseline confirmation and control rerun'
    if heading in text:
        text = text[:text.index(heading)].rstrip() + '\n'
    text += '\n' + heading + '\n\n' + note + '\n'
    # Replace the top current-step statement rather than leaving contradictory guidance.
    start = text.index('## Current step')
    end = text.index('\n\n', start + len('## Current step') + 2)
    text = text[:start] + '## Current step\n\n**' + note + '**' + text[end:]
    io.publish(path, text.encode('utf-8'), root=ROOT)


def wait_for_search():
    root = ROOT/'artifacts/baselines'/SEARCHES[-1]
    while True:
        ledger = e.read_json(root/'execution/ledger.json')
        live = e.read_json(root/'execution/live_status.json')
        if live['status'] in ('baseline_targets_met', 'search_exhausted_needs_review'):
            expected = {f'b96hp-{model.replace("_v3_small", "")}-r{i}-s102' for model in MODELS for i in range(1,7)}
            if any(ledger['jobs'].get(key,{}).get('status') != 'completed' for key in expected):
                raise ValueError('Search ended without all 18 completed primary configurations')
            return ledger
        if live['status'] in ('failed','interrupted','paused_by_request','budget_exhausted'):
            raise ValueError('Search needs attention: '+live['status'])
        time.sleep(30)


def session_start(study, continuous_start=None):
    session = dict(started_at=now(),continuous_start=continuous_start or now(),status='running')
    study.ledger['sessions'].append(session)
    study.save()
    return session, datetime.fromisoformat(session['continuous_start']).timestamp()+8*3600


def rest(study, session):
    session.update(status='resting',ended_at=now(),resume_at=datetime.fromtimestamp(time.time()+3600,timezone.utc).isoformat())
    study.save()
    print('REST one hour '+str(study.root),flush=True)
    until = time.time()+3600
    while time.time() < until:
        if (study.root/'execution/PAUSE').exists():
            raise InterruptedError('Paused by request during rest')
        time.sleep(min(30,until-time.time()))
    return session_start(study)


def freeze_confirmation(study, selected, repeats):
    models = {}
    for model, entry in selected.items():
        item = copy.deepcopy(entry)
        key = item['run_id']
        config,_,inputs,selection = study.verify(key)
        binding = selection['roles']['dense']['checkpoint']
        checkpoint = setup.verify_reference(binding,roots=reference_roots(e.RUNS/key,inputs))
        repeat = study.ledger['jobs'][repeats[model]]
        _,_,ri,rs = study.verify(repeats[model])
        rb = rs['roles']['dense']['checkpoint']
        rp = setup.verify_reference(rb,roots=reference_roots(e.RUNS/repeats[model],ri))
        item.update(configuration_path=str(e.RUNS/key/'config.json'),configuration_sha256=e.digest(e.RUNS/key/'config.json'),
            checkpoint=str(checkpoint),checkpoint_sha256=e.digest(checkpoint),manifest_sha256=inputs['identity']['manifest_sha256'],
            runtime=inputs['identity']['runtime'],preprocessing=selection['preprocessing'],
            aggregation=selection['aggregation'],threshold=selection['threshold'],
            accuracy=study.ledger['jobs'][key]['metrics']['image_metrics']['accuracy'],
            confirmation=dict(run_id=repeats[model],seed=103,accuracy=repeat['metrics']['image_metrics']['accuracy'],
                checkpoint=str(rp),checkpoint_sha256=e.digest(rp),selected_epoch=rs['roles']['dense']['epoch']),
            accuracy_delta_second_seed=repeat['metrics']['image_metrics']['accuracy']-study.ledger['jobs'][key]['metrics']['image_metrics']['accuracy'])
        models[model] = item
    registry = dict(selection=study.policy['selection_policy'],phase='development',split='validation',
        source_searches=list(SEARCHES),models=models, note='Both seed outcomes reported; no claim that 96% was achieved. Final test untouched.')
    frozen_json(study.root/'development/retained_baselines.json',registry,study.root)
    return models


def write_summary(study, models):
    lines = ['# Confirmed baseline recipes', '', 'Validation results; selected seed 102 and a fixed seed-103 repeat. Final test remains untouched.',
        '', '| Model | Seed 102 accuracy | Seed 103 accuracy | LR | Optimizer | Batch | Epochs | Config | Model |',
        '| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |']
    for model,item in models.items():
        t = item['configuration']['training']
        lines.append(f"| {model} | {item['accuracy']:.2f}% | {item['confirmation']['accuracy']:.2f}% | {t['learning_rate']} | {t['optimizer']} | {t['batch_size']} | {t['epochs']} | {item['configuration_path']} | {item['checkpoint']} |")
    content = '\n'.join(lines)+'\n'
    io.publish(study.root/'development/RESULTS.md',content.encode(),root=study.root)
    io.publish(ROOT/'docs/research/BASELINE_RESULTS.md',content.encode(),root=ROOT)


def pipeline_status(status, **fields):
    root = ROOT/'artifacts/baselines'/CONFIRM
    io.write_json(root/'execution/pipeline_status.json',dict(status=status,updated_at=now(),**fields),root=root)


def execute():
    pipeline_status('waiting_for_search',search_study=SEARCHES[-1])
    update_tracker('Reopened: updated-parent confirmation and comparisons in progress',
        'Finish the 18-configuration search, confirm locked winning recipes on seed 103, freeze parents, and rerun matched M2 controls before M3. The original M2 study remains historical evidence; final test untouched.')
    last = wait_for_search()
    sources = {}
    for name in SEARCHES:
        sources.update(e.read_json(ROOT/'artifacts/baselines'/name/'execution/ledger.json')['jobs'])
    selected = choose(sources)
    root = ROOT/'artifacts/baselines'/CONFIRM
    root.mkdir(parents=True,exist_ok=True)
    frozen_json(root/'selected_before_confirmation.json',selected,root)
    pipeline_status('confirming_selected_recipes',selected_runs={m:r['run_id'] for m,r in selected.items()})
    study = FollowupStudy('confirmation',selected,sources)
    io.write_json(ROOT/'artifacts/baselines/active_study.json',dict(study_id=CONFIRM),root=ROOT)
    repeats = {}
    with accounting.lease(study.root):
        continuous = last['sessions'][-1]['started_at']
        session,deadline = session_start(study,continuous)
        for model in MODELS:
            recipe = study.ledger['choices'][model]['recipe']
            config = study.standard(model,103,recipe)
            config['training']['pretrained'] = True
            while True:
                try:
                    repeats[model] = study.run(model,103,'repeat_parent',config,deadline)
                    break
                except SessionBoundary:
                    if (study.root/'execution/PAUSE').exists():
                        raise InterruptedError('Paused by request')
                    session,deadline = rest(study,session)
        models = freeze_confirmation(study,selected,repeats)
        write_summary(study,models)
        session.update(status='confirmed_and_frozen',ended_at=now())
        study.save();study.publish()
    followup = FollowupStudy('controls',models,study.ledger['jobs'])
    pipeline_status('rerunning_matched_controls',control_study=CONTROLS)
    io.write_json(ROOT/'artifacts/baselines/active_study.json',dict(study_id=CONTROLS),root=ROOT)
    with accounting.lease(followup.root):
        session,deadline = session_start(followup,session['continuous_start'])
        while True:
            try:
                followup.matrix(deadline)
                session['status']='profiling_cuda';followup.save();followup.profiles()
                session['status']='reviewing';followup.save()
                from tools.review_m2 import build
                build(followup.root)
                followup.finish_documents()
                session.update(status='complete',ended_at=now());followup.save();followup.publish()
                print('UPDATED M2 COMPLETE '+str(followup.root),flush=True)
                pipeline_status('complete',control_study=CONTROLS,
                    baseline_registry=str(study.root/'development/retained_baselines.json'),
                    review=str(followup.root/'development/m2_review_completion.json'))
                return
            except SessionBoundary:
                if (followup.root/'execution/PAUSE').exists():
                    raise InterruptedError('Paused by request')
                session,deadline = rest(followup,session)


def main():
    controller = ROOT/'artifacts/baselines'/CONFIRM/'execution/controller'
    controller.mkdir(parents=True,exist_ok=True)
    with accounting.lease(controller):
        try:
            execute()
        except BaseException as error:
            pipeline_status('interrupted' if isinstance(error,(KeyboardInterrupt,InterruptedError)) else 'failed',
                error_type=type(error).__name__,error=str(error))
            raise


if __name__ == '__main__':
    main()
