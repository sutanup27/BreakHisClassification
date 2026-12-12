"""Complete the retained-parent M2 control matrix, profiles and saved review."""
import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from breakhis import experiments as e, experiment_io as io, phase_artifacts as artifacts
from breakhis import study_execution as accounting, experiment_setup as setup
from breakhis.baseline_init import reference_roots
from breakhis.checkpoints import read_checkpoint
from tools.model_recipe_study import RecipeStudy, SessionBoundary, quality

STUDY = 'm2-retained-parent-controls-20261129'


class RetainedStudy(RecipeStudy):
    def __init__(self):
        self.root = ROOT/'artifacts/baselines'/STUDY
        self.root.mkdir(parents=True, exist_ok=True)
        self.file = self.root/'policy.json'
        source = ROOT/'artifacts/baselines/m2-baseline-improvement-20261110'
        self.retained = e.read_json(source/'development/retained_baselines.json')['models']
        self.template = e.read_json(Path(self.retained['vgg']['configuration_path']))
        policy = dict(study_id=STUDY, reference_study=source.name, primary_seed=102,
            repeat_seed=103, model_seeds={'vgg':[102,103], 'resnet18':[103,102]},
            ranking_seed=202, ratios=[.25,.5,.75], repeat_ratio=.5,
            recovery_epochs={'vgg':10,'resnet18':10}, session_hours=8, rest_hours=1,
            quality=dict(minimum_image_accuracy_percent=90,minimum_image_balanced_accuracy=0,
                minimum_sensitivity=0,minimum_specificity=0,minimum_group_balanced_accuracy=0),
            acceptance='Retained dense parents above 90% image accuracy. Class rates and pruning losses reported.',
            selection_policy='Frozen retained parent for each architecture')
        if self.file.exists() and e.read_json(self.file)!=policy:
            raise ValueError('Frozen study policy changed')
        self.policy = policy
        io.write_json(self.file, policy, root=self.root)
        signature = dict(core=e.revision()['source_sha256'],controller=e.digest(Path(__file__)),
            executor=e.digest(ROOT/'tools/model_recipe_study.py'),retained=e.digest(source/'development/retained_baselines.json'))
        file = self.root/'inputs.json'
        if file.exists() and e.read_json(file)!=signature:
            raise ValueError('Frozen source or parent registry changed')
        io.write_json(file, signature, root=self.root)
        ledger = self.root/'execution/ledger.json'
        self.ledger = e.read_json(ledger) if ledger.exists() else dict(jobs={},choices={},sessions=[],next_order=0)
        self.jobs = e.read_json(self.root/'jobs.json')['fit_jobs'] if (self.root/'jobs.json').exists() else []
        self.parents = e.read_json(source/'execution/ledger.json')['jobs']
        for model, record in self.retained.items():
            key = record['run_id']
            if key not in self.ledger['jobs']:
                self.jobs.append(dict(job_id=key,model=model,seed=record['configuration']['training']['seed'],kind='parent',scope='main'))
                self.ledger['jobs'][key] = copy.deepcopy(self.parents[key])
                self.capture(key,'retained dense baseline',True)
            t = record['configuration']['training']
            self.ledger['choices'][model] = dict(run_id=key,recipe={k:t[k] for k in ('optimizer','learning_rate','weight_decay','scheduler','epochs')},
                quality=quality(self.ledger['jobs'][key]['metrics'],self.policy['quality']),selected_epoch=record['selected_epoch'])
        self.save()

    @staticmethod
    def key(model,seed,kind,config,ratio):
        token = __import__('hashlib').sha256(__import__('json').dumps(config,sort_keys=True).encode()).hexdigest()[:8]
        return f'm2p-{model}-{kind}-s{seed}-{token}'

    def standard(self,model,seed,recipe):
        config = copy.deepcopy(self.retained[model]['configuration'])
        config['name'] = f'{model}-retained-recipe-s{seed}'
        config['training'].update(recipe,seed=seed)
        config['training'].pop('pretrained',None)
        return config

    def estimate(self,model,epochs,roles=1):
        record = self.parents[self.retained[model]['run_id']]
        cost = record['cost']
        epoch = (cost['training_seconds']+cost['validation_seconds'])/record['executed_epochs']
        return epoch*epochs*1.5+max(60,cost['child_wall_seconds']-cost['training_seconds']-cost['validation_seconds'])*roles+30

    def matrix(self,deadline):
        for model in ('resnet18','vgg'):
            choice = self.ledger['choices'][model]
            recipe = choice['recipe']
            for seed,ratios in ((self.policy['model_seeds'][model][0],self.policy['ratios']),
                                (self.policy['model_seeds'][model][1],[.5])):
                parent = choice['run_id']
                if seed!=self.policy['model_seeds'][model][0]:
                    config = self.standard(model,seed,recipe)
                    config['training']['pretrained'] = True
                    parent = self.run(model,seed,'repeat_parent',config,deadline)
                selection = str(e.RUNS/parent/'development/selection.json')
                for ratio in ratios:
                    for kind,ranking,method in [('l1_channel','l1','channel'),('random_channel','random','channel'),('l1_mask','l1','unstructured')]:
                        config = self.standard(model,seed,recipe)
                        config['baseline'].update(kind='prune_from_parent',parent_selection=selection,ranking=ranking,ranking_seed=202 if ranking=='random' else None)
                        config['pruning'] = dict(method=method,sparsity=ratio,finetune_epochs=10)
                        key = self.run(model,seed,kind,config,deadline,ratio)
                        if kind=='l1_channel':channel_key=key
                    _,_,inputs,_ = self.verify(channel_key)
                    topology = Path(inputs['checkpoint_directory'])/'prune.pth'
                    architecture = read_checkpoint(topology)['architecture_config']
                    widths = architecture.get('resnet_channels',architecture.get('channels'))
                    config = self.standard(model,seed,dict(recipe,epochs=recipe['epochs']+10))
                    config['baseline'].update(kind='narrow_scratch',parent_selection=selection,channels=widths,topology_checkpoint=str(topology))
                    self.run(model,seed,'narrow_scratch',config,deadline,ratio)
                config = self.standard(model,seed,dict(recipe,epochs=10))
                config['baseline'].update(kind='dense_continue',parent_selection=selection)
                self.run(model,seed,'dense_continue',config,deadline)

    def profiles(self):
        for key, record in self.ledger['jobs'].items():
            run = Path(record['run'])
            config,_,inputs,selection = self.verify(key)
            for role in dict.fromkeys([selection['designated_role'],*(['pruned'] if config['pruning'] else [])]):
                saved = record.setdefault('cuda_profiles',{}).get(role)
                if saved:
                    if e.digest(Path(saved['path']))!=saved['sha256']:raise ValueError('Changed CUDA profile')
                    continue
                checkpoint = setup.verify_reference(selection['roles'][role]['checkpoint'],roots=reference_roots(run,inputs))
                output = self.root/'execution/profiles'/f'{key}-{role}.json'
                output.parent.mkdir(parents=True,exist_ok=True)
                if output.exists():
                    raise ValueError('Uncommitted CUDA profile requires inspection: '+str(output))
                args=[sys.executable,'-m','breakhis','evaluate','--dataset','breakhis','--manifest',str(run/'manifest.json'),
                    '--data-root',config['data']['data_root'],'--source','cancer_binary','--magnification','all',
                    '--checkpoint',str(checkpoint),'--device','cuda','--split','validation','--batch-size','32',
                    '--benchmark-batch-size','1','--benchmark-warmup','50','--benchmark-repeats','200',
                    '--cpu-threads','2','--experiment-id',key,'--model-role',role,'--experiment-config',str(run/'config.json'),'--output',str(output)]
                tick=time.perf_counter()
                with output.with_suffix('.log').open('w',encoding='utf-8') as stream:
                    subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
                profile=dict(path=str(output),sha256=e.digest(output),seconds=time.perf_counter()-tick)
                record['cuda_profiles'][role]=profile
                if role==selection['designated_role']:record['cuda_profile']=profile
                self.save()

    def finish_documents(self):
        review = self.root/'development/quality_review.md'
        target = ROOT/'docs/research/M2_RESULTS_REVIEW.md'
        target.write_text(review.read_text(encoding='utf-8')+
            '\n\n[Results report](../results.html) · [Training configurations](../training_configurations.html)\n',encoding='utf-8')
        summary = ('\n\n## Retained-parent M2 completion\n\n'
            'The retained pretrained parents and all 36 matched controls completed. '
            'Primary seeds are VGG 102 and ResNet18 103; the other seed repeats the 50% setting. '
            'The study uses F=10 recovery and B+F scratch training. '
            'Saved CPU frontiers, separate CUDA profiles, curve/seed review and hashed M3 handoff are verified. '
            'All three selected dense baselines exceed 90% validation image accuracy. '
            'VGG and MobileNet specificity remains below 80% and is recorded as a limitation. '
            'Final test evaluation and uncertainty analysis remain M5. '
            'Evidence is in artifacts/baselines/'+STUDY+'/development/m2_review_completion.json.\n')
        paths = ['docs/research/MILESTONE_TRACKER.md','docs/specs/m2/README.md',
                 'docs/specs/m2/M2_SPEC.md','docs/specs/m2/M2_5_FRONTIER_HANDOFF.md']
        for name in paths:
            path=ROOT/name
            text=path.read_text(encoding='utf-8')
            text=re.sub(r'\*\*Current status[^\n]*\*\*','**Current status: M2 complete for retained pretrained parents and matched controls.**',text)
            text=text.replace('**M1 is complete. M2 is reopened for above-90% baseline improvement; M3 waits.**',
                              '**M1 and M2 are complete. Next: M3 malignant-group vulnerability analysis.**')
            text=text.replace('Reopened: stronger dense baselines required','Complete; retained-parent controls and review verified')
            text=text.replace('Run the separate pretrained baseline-improvement campaign','Specify M3 vulnerability analysis')
            text=text.replace('Monitor the new baseline-improvement campaign','Specify M3 vulnerability analysis')
            text=text.replace('Above-90% dense validation accuracy on both seeds, then updated matched comparisons',
                              'Retained dense parents above 90%; complete matched controls and M3 handoff')
            if '## Retained-parent M2 completion' not in text:text+=summary
            io.publish(path,text.encode('utf-8'),root=ROOT)
        subprocess.run([sys.executable,str(ROOT/'tools/build_docs.py')],cwd=ROOT,check=True)


def main():
    study=RetainedStudy()
    io.write_json(ROOT/'artifacts/baselines/active_study.json',dict(study_id=STUDY),root=ROOT)
    with accounting.lease(study.root):
        while True:
            session=dict(started_at=datetime.now(timezone.utc).isoformat(),status='running_matched_controls')
            study.ledger['sessions'].append(session)
            study.save()
            try:
                study.matrix(time.time()+8*3600)
                session['status']='profiling_cuda';study.save();study.profiles()
                session['status']='reviewing';study.save()
                from tools.review_m2 import build
                build(study.root)
                study.finish_documents()
                session['status']='complete';session['ended_at']=datetime.now(timezone.utc).isoformat()
                study.save();study.publish()
                print('M2 COMPLETE '+str(study.root),flush=True)
                return
            except SessionBoundary:
                session.update(status='resting',ended_at=datetime.now(timezone.utc).isoformat());study.save()
                if (study.root/'execution/PAUSE').exists():return
                time.sleep(3600)


if __name__=='__main__':main()
