"""Bounded model-specific recipe search and a complete revised M2 control cohort.

Uses unchanged M1 training/checkpoint code. No test inference or automatic downloads.
"""
import argparse
import copy
import csv
from datetime import datetime,timezone,timedelta
import hashlib
from io import StringIO
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from breakhis import experiments as e,experiment_io as io,phase_artifacts as a,study_execution as costs
from breakhis.baseline_init import reference_roots
from breakhis import experiment_setup as setup

MODELS=('vgg','resnet18','mobilenet_v3_small')
RECIPE=('optimizer','learning_rate','weight_decay','scheduler','epochs')


def digest_object(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()


def quality(metrics,policy):
    image=metrics['image_metrics'];group=metrics['group_metrics']
    tests=dict(image_accuracy=policy['minimum_image_accuracy_percent'] is None or image['accuracy']>=policy['minimum_image_accuracy_percent'],
        image_balanced_accuracy=image.get('balanced_accuracy') is not None and image['balanced_accuracy']>=policy['minimum_image_balanced_accuracy'],
        sensitivity=image['sensitivity']>=policy['minimum_sensitivity'],specificity=image['specificity']>=policy['minimum_specificity'],
        group_balanced_accuracy=group.get('balanced_accuracy') is not None and group['balanced_accuracy']>=policy['minimum_group_balanced_accuracy'])
    return dict(passed=all(tests.values()),checks=tests,failed_checks=[k for k,v in tests.items() if not v])


def rank(record):
    m=record['metrics'];image=m['image_metrics'];group=m['group_metrics']
    return (not record['quality']['passed'],-group['balanced_accuracy'],-image['balanced_accuracy'],image['loss'],record['order'])


def needs_second(record):
    return not record['quality']['passed'] or record['improving_at_budget_end']


class RecipeStudy:
    def __init__(self,file):
        self.file=Path(file).resolve();self.policy=e.read_json(self.file)
        p=self.policy
        if type(p['schema_version']) is not int or p['schema_version']!=1 or set(p['trials'])!=set(MODELS) or p['maximum_new_trials_per_model']!=2:raise ValueError('Expected bounded three-model/two-trial policy')
        if any(len(v)!=2 or any(set(r)!=set(RECIPE) for r in v) for v in p['trials'].values()):raise ValueError('Each model needs two complete recipe proposals')
        if p['session_hours']<=0 or p['session_hours']>8 or p['total_wall_hours']<=0:raise ValueError('Invalid session/study budget')
        from breakhis.paths import validate_experiment_id
        validate_experiment_id(p['study_id']);validate_experiment_id(p['reference_study'])
        for key in ('primary_seed','repeat_seed','ranking_seed'):
            if type(p[key]) is not int or not 0<=p[key]<2**32:raise ValueError('Invalid seed')
        if p['primary_seed']==p['repeat_seed']:raise ValueError('Repeat seed must differ')
        if set(p['recovery_epochs'])!={'vgg','resnet18'} or any(type(v) is not int or v<1 for v in p['recovery_epochs'].values()):raise ValueError('Invalid family recovery budget')
        for key,value in p['quality'].items():
            if key=='minimum_image_accuracy_percent' and value is None:continue
            bound=100 if key=='minimum_image_accuracy_percent' else 1
            if type(value) not in (float,int) or not math.isfinite(value) or not 0<=value<=bound:raise ValueError('Invalid quality screen')
        if any(type(r) not in (float,int) or not math.isfinite(r) or not 0<r<1 for r in p['ratios']) or p['repeat_ratio'] not in p['ratios']:raise ValueError('Invalid ratio grid')
        self.reference=ROOT/'artifacts/baselines'/p['reference_study']
        self.old_plan=e.read_json(self.reference/'jobs.json');self.old=e.read_json(self.reference/'execution/ledger.json')
        self.template=copy.deepcopy(self.old_plan['template']);self.template['data']['magnification']='all'
        self.template['data']['manifest']=str(self.reference/'manifest.json')
        self.root=ROOT/'artifacts/baselines'/p['study_id'];self.root.mkdir(parents=True,exist_ok=True)
        signature=dict(controller_sha256=e.digest(Path(__file__)),policy_sha256=e.digest(self.file),core_source_sha256=e.revision()['source_sha256'],manifest_sha256=e.digest(self.reference/'manifest.json'))
        inputs=self.root/'inputs.json'
        if inputs.exists():
            if e.read_json(inputs)!=signature:raise ValueError('Frozen recipe policy/core/data changed; use a new tuning study ID')
        else:io.write_json(inputs,signature,root=self.root,overwrite=False);io.write_json(self.root/'policy.json',p,root=self.root,overwrite=False)
        self.ledger=e.read_json(self.root/'execution/ledger.json') if (self.root/'execution/ledger.json').exists() else dict(schema_version=1,jobs={},choices={},sessions=[],next_order=0)
        self.jobs=e.read_json(self.root/'jobs.json')['fit_jobs'] if (self.root/'jobs.json').exists() else []
        # Validate every proposed training configuration before fitting anything.
        for model,recipes in p['trials'].items():
            for index,recipe in enumerate(recipes):
                config=self.standard(model,p['primary_seed'],recipe)
                target=self.root/'proposals'/(model+'-'+str(index+1)+'.json')
                if not target.exists():io.write_json(target,config,root=self.root,overwrite=False)
                elif e.read_json(target)!=config:raise ValueError('Frozen proposal changed')
                e.load_config(target)
                key=self.key(model,p['primary_seed'],'recipe_trial',config,None)
                if not any(j['job_id']==key for j in self.jobs):self.jobs.append(dict(job_id=key,kind='recipe_trial',scope='main',model=model,seed=p['primary_seed'],context='model-specific recipe search'))
                self.ledger['jobs'].setdefault(key,dict(run=str(e.RUNS/key),config=config,context='recipe_trial',status='not_started',attempts=[]))
        self.save()

    def standard(self,model,seed,recipe):
        config=copy.deepcopy(self.template);config.update(name=model+'-'+recipe['optimizer']+'-lr'+format(recipe['learning_rate'],'g').replace('.','p').replace('+','')+'-e'+str(recipe['epochs'])+'-s'+str(seed),schema_version=2,baseline=dict(kind='standard',parent_selection=None,channels=None,topology_checkpoint=None,ranking=None,ranking_seed=None),pruning=None)
        config['training'].update(model=model,seed=seed,**recipe)
        return config

    def save(self):
        io.write_json(self.root/'jobs.json',dict(schema_version=1,study=self.policy,fit_jobs=self.jobs),root=self.root)
        io.write_json(self.root/'execution/ledger.json',self.ledger,root=self.root)
        session=self.ledger['sessions'][-1] if self.ledger['sessions'] else {}
        io.write_json(self.root/'execution/live_status.json',dict(pid=os.getpid(),study_id=self.policy['study_id'],status=session.get('status','registered'),session=session,active_jobs=[k for k,r in self.ledger['jobs'].items() if r['status']=='running'],completed_jobs=sum(r['status']=='completed' for r in self.ledger['jobs'].values()),choices=self.ledger['choices'],updated_at=now()),root=self.root)

    def verify(self,key):
        rec=self.ledger['jobs'][key];run=Path(rec['run']);config,state,inputs,selection=a.development(run)
        if e.digest(run/'development/results.json')!=rec['results_sha256'] or e.digest(run/'config.json')!=rec['config_sha256']:raise ValueError('Frozen trial outputs changed')
        return config,state,inputs,selection

    def capture(self,key,context,adopted=False):
        run=e.RUNS/key;config,state,inputs,selection=a.development(run)
        result=e.read_json(run/'development/results.json');m=result['designated_metrics']
        rec=self.ledger['jobs'].setdefault(key,dict(run=str(run),attempts=[]))
        rec.pop('error',None)
        rec.update(status='completed',context=context,adopted=adopted,config=config,config_sha256=e.digest(run/'config.json'),results_sha256=e.digest(run/'development/results.json'),
            metrics=m,quality=quality(m,self.policy['quality']),selected_epoch=selection['roles'][selection['designated_role']]['epoch'])
        rows=[]
        for name in ('train','finetune'):
            if (run/(name+'.history.json')).exists():rows.extend(e.read_json(run/(name+'.history.json'))['epochs'])
        rec['executed_epochs']=len(rows)
        rec['late_best_epoch']=bool(rows) and rec['selected_epoch']>=max(1,int(config['training']['epochs']*.8)) if config['pruning'] is None else False
        rec['improving_at_budget_end']=False
        if len(rows)>=6 and rec['late_best_epoch']:
            before=rows[-6:-3];after=rows[-3:]
            score_before=sum(r['selection_score_percent'] for r in before)/3;score_after=sum(r['selection_score_percent'] for r in after)/3
            rec['improving_at_budget_end']=score_after>score_before+1e-9 or abs(score_after-score_before)<=1e-9 and sum(r['validation_loss'] for r in after)<sum(r['validation_loss'] for r in before)-1e-6
        rec['training_loss_last']=rows[-1]['training_loss'] if rows else None
        rec['validation_loss_last']=rows[-1]['validation_loss'] if rows else None
        if 'order' not in rec:rec['order']=self.ledger['next_order'];self.ledger['next_order']+=1
        rec['cost']=costs.job_cost(run,rec['attempts'])
        self.save();return rec

    def adopt_references(self):
        by_id={j['job_id']:j for j in self.old_plan['fit_jobs']}
        for key,old in self.old['jobs'].items():
            job=by_id[key]
            if job['kind']!='parent' or job['scope']!='main' or old['status']!='completed':continue
            if key not in self.ledger['jobs']:
                self.jobs.append(dict(job_id=key,kind='recipe_reference',scope='main',model=job['model'],seed=job['seed'],context='previous fixed-recipe baseline',origin_study=self.policy['reference_study']))
                self.ledger['jobs'][key]=dict(run=old['run'],attempts=copy.deepcopy(old['attempts']))
                self.capture(key,'previous fixed-recipe baseline',True)
        self.save()

    def candidates(self,model,seed):
        return [(key,r) for key,r in self.ledger['jobs'].items() if r.get('status')=='completed' and r['config']['training']['model']==model and r['config']['training']['seed']==seed and r['config']['pruning'] is None and r['config']['baseline']['kind']=='standard']

    def best(self,model,seed):
        candidates=self.candidates(model,seed)
        if not candidates:raise ValueError('No completed baseline for '+model)
        return min(candidates,key=lambda pair:rank(pair[1]))

    def estimate(self,model,epochs,roles=1):
        measured=[r for key,r in self.old['jobs'].items() if r.get('status')=='completed' and next(j for j in self.old_plan['fit_jobs'] if j['job_id']==key)['kind']=='pilot' and next(j for j in self.old_plan['fit_jobs'] if j['job_id']==key)['model']==model]
        if len(measured)!=2:raise ValueError('Need both measured pilot scopes')
        epoch=max((r['training_seconds']+r['validation_seconds'])/r['committed_epochs'] for r in measured)
        fixed=max(r['child_wall_seconds']-r['training_seconds']-r['validation_seconds'] for r in measured)
        return 1.5*epoch*epochs+max(1,fixed)*max(3,roles)+30

    def capacity(self):
        seconds=sum(a.get('seconds',0) for r in self.old['jobs'].values() for a in r.get('attempts',[]))
        seconds+=sum(a.get('seconds',0) for r in self.old['jobs'].values() for a in r.get('profile_attempts',[]))
        status=self.reference/'status.json'
        if status.exists():seconds+=e.read_json(status).get('preparation_seconds',0)
        seconds+=3600 # explicit conservative preparation/report/coordination allowance
        for model in MODELS:
            seconds+=sum(self.estimate(model,r['epochs']) for r in self.policy['trials'][model])
            if model!='mobilenet_v3_small':
                B=max([r['epochs'] for r in self.policy['trials'][model]]+[r['config']['training']['epochs'] for _,r in self.candidates(model,self.policy['primary_seed'])]);F=self.policy['recovery_epochs'][model]
                seconds+=self.estimate(model,B) # fresh repeat parent, if needed
                seconds+=14*self.estimate(model,F,3)+4*self.estimate(model,B+F)
        replay_seconds=0
        for record in self.ledger['jobs'].values():
            if record.get('adopted'):continue
            attempts=record.get('attempts',[])
            extra=attempts[:-1] if record['status']=='completed' else attempts if record['status']=='failed' and record.get('context')!='recipe_trial' else []
            for attempt in extra:
                if 'seconds' in attempt:replay_seconds+=attempt['seconds']
                else:
                    cfg=record['config'];epochs=(cfg.get('pruning') or {}).get('finetune_epochs',cfg['training']['epochs'])
                    replay_seconds+=self.estimate(cfg['training']['model'],epochs,3)
        seconds+=replay_seconds
        value=dict(replay_allowance_seconds=replay_seconds,ready=seconds<=self.policy['total_wall_hours']*3600,estimated_maximum_hours=seconds/3600,allowed_hours=self.policy['total_wall_hours'],basis='Conservative dense-family measured pilot epoch/overhead bounds; six potential new trials, two repeat parents, full ratio/repeat controls, all previous recorded attempt wall. No reported ImageNet speed/accuracy substituted.')
        io.write_json(self.root/'capacity.json',value,root=self.root)
        if not value['ready']:raise ValueError('Revised maximum-plan capacity shortfall: '+str(value))
        return value

    @staticmethod
    def key(model,seed,kind,config,ratio):
        token=digest_object(dict(config=config,kind=kind,ratio=ratio))[:10]
        return ('m2t-'+model.replace('_v3_small','')+'-'+kind[:12]+'-s'+str(seed)+'-'+token)[:64]

    def run(self,model,seed,kind,config,deadline,ratio=None):
        if config['training']['model']!=model or config['training']['seed']!=seed:raise ValueError('Run name/model/seed binding differs from config')
        key=self.key(model,seed,kind,config,ratio)
        rec=self.ledger['jobs'].get(key)
        if rec and rec['status']=='completed':self.verify(key);return key
        if rec and rec['status']=='failed' and kind=='recipe_trial':return key
        epochs=config['pruning']['finetune_epochs'] if config['pruning'] else config['training']['epochs']
        estimate=self.estimate(model,epochs,3 if config['pruning'] else 1)
        if (self.root/'execution/PAUSE').exists():raise SessionBoundary('Requested rest at a job boundary')
        if time.time()+estimate>=deadline:raise SessionBoundary('Insufficient continuous-session headroom for '+key)
        if not any(j['job_id']==key for j in self.jobs):self.jobs.append(dict(job_id=key,kind=kind,scope='main',model=model,seed=seed,ratio=ratio,context='model-specific revision'))
        file=self.root/'execution/configs'/(key+'.json')
        if file.exists():
            if e.read_json(file)!=config:raise ValueError('Resolved trial config changed')
        else:io.write_json(file,config,root=self.root,overwrite=False)
        rec=self.ledger['jobs'].setdefault(key,dict(run=str(e.RUNS/key),attempts=[]));attempt=dict(started_at=now(),status='running')
        rec['attempts'].append(attempt);rec.update(status='running',config=config,context=kind);self.save();started=time.perf_counter()
        print('MODEL STUDY',key,config['training'],flush=True)
        try:
            e.run_experiment(file,run_id=key,resume=(e.RUNS/key).exists())
            attempt['status']='completed';attempt['seconds']=time.perf_counter()-started
            self.capture(key,kind)
        except BaseException as error:
            attempt.update(status='interrupted' if isinstance(error,(KeyboardInterrupt,InterruptedError)) else 'failed',seconds=time.perf_counter()-started,error=dict(type=type(error).__name__,message=str(error)))
            rec.update(status=attempt['status'],error=attempt['error']);self.save();raise
        finally:
            self.publish()
        return key

    def search(self,deadline):
        seed=self.policy['primary_seed']
        for model in MODELS:
            first_failed=False
            for index,recipe in enumerate(self.policy['trials'][model]):
                if index and not first_failed and not needs_second(self.best(model,seed)[1]):
                    skipped=self.key(model,seed,'recipe_trial',self.standard(model,seed,recipe),None)
                    self.ledger['jobs'][skipped].update(status='not_needed',reason='Best completed baseline passed the predeclared quality screen and selected before the final 20% of its budget')
                    break
                try:
                    key=self.run(model,seed,'recipe_trial',self.standard(model,seed,recipe),deadline)
                    first_failed=self.ledger['jobs'][key]['status']=='failed' if index==0 else first_failed
                except SessionBoundary:raise
                except (KeyboardInterrupt,InterruptedError):raise
                except (RuntimeError,ValueError,OSError) as error:
                    first_failed=True;print('Trial retained as failed:',error,flush=True)
            key,record=self.best(model,seed)
            existing=self.ledger['choices'].get(model)
            choice=dict(run_id=key,recipe={k:record['config']['training'][k] for k in RECIPE},quality=record['quality'],selected_epoch=record['selected_epoch'],selection_policy=self.policy['selection_policy'])
            if existing and existing!=choice:raise ValueError('Frozen chosen parent changed')
            self.ledger['choices'][model]=choice;self.save();self.publish()

    def cohort(self,deadline):
        for model in ('vgg','resnet18'):
            choice=self.ledger['choices'][model];primary=choice['run_id'];recipe=choice['recipe'];B=recipe['epochs'];F=self.policy['recovery_epochs'][model]
            for seed,ratios in ((self.policy['primary_seed'],self.policy['ratios']),(self.policy['repeat_seed'],[self.policy['repeat_ratio']])):
                if seed==self.policy['primary_seed']:parent=primary
                else:
                    matched=[key for key,r in self.candidates(model,seed) if all(r['config']['training'][k]==v for k,v in recipe.items())]
                    parent=matched[0] if matched else self.run(model,seed,'repeat_parent',self.standard(model,seed,recipe),deadline)
                selection=str(e.RUNS/parent/'development/selection.json')
                for ratio in ratios:
                    l1=None
                    for kind,ranking,method in [('l1_channel','l1','channel'),('random_channel','random','channel'),('l1_mask','l1','unstructured')]:
                        config=self.standard(model,seed,recipe);config['baseline'].update(kind='prune_from_parent',parent_selection=selection,ranking=ranking,ranking_seed=self.policy['ranking_seed'] if ranking=='random' else None)
                        config['pruning']=dict(method=method,sparsity=ratio,finetune_epochs=F)
                        key=self.run(model,seed,kind,config,deadline,ratio)
                        if kind=='l1_channel':l1=key
                    pc,ps,pi,sel=self.verify(l1)
                    topology=Path(pi['checkpoint_directory'])/'prune.pth'
                    from breakhis.checkpoints import read_checkpoint
                    meta=read_checkpoint(topology);widths=meta['architecture_config'].get('resnet_channels',meta['architecture_config'].get('channels'))
                    config=self.standard(model,seed,dict(recipe,epochs=B+F));config['baseline'].update(kind='narrow_scratch',parent_selection=selection,channels=widths,topology_checkpoint=str(topology))
                    self.run(model,seed,'narrow_scratch',config,deadline,ratio)
                config=self.standard(model,seed,dict(recipe,epochs=F));config['baseline'].update(kind='dense_continue',parent_selection=selection)
                self.run(model,seed,'dense_continue',config,deadline)

    def publish(self):
        rows=[]
        for key,r in self.ledger['jobs'].items():
            if 'config' not in r:continue
            c=r['config'];t=c['training'];m=r.get('metrics',{});im=m.get('image_metrics',{});g=m.get('group_metrics',{})
            rows.append(dict(run_id=key,model=t['model'],situation=r['context'],status=r['status'],adopted=r.get('adopted',False),seed=t['seed'],magnification=c['data']['magnification'],optimizer=t['optimizer'],learning_rate=t['learning_rate'],weight_decay=t['weight_decay'],scheduler=t['scheduler'],epochs_planned=t['epochs'],recovery_epochs=(c.get('pruning') or {}).get('finetune_epochs'),epochs_executed=r.get('executed_epochs'),selected_epoch=r.get('selected_epoch'),image_accuracy=im.get('accuracy'),image_balanced_accuracy=im.get('balanced_accuracy'),sensitivity=im.get('sensitivity'),specificity=im.get('specificity'),group_balanced_accuracy=g.get('balanced_accuracy'),quality_passed=r.get('quality',{}).get('passed'),quality_failures='; '.join(r.get('quality',{}).get('failed_checks',[])),improving_at_budget_end=r.get('improving_at_budget_end'),late_best_epoch=r.get('late_best_epoch'),training_loss_last=r.get('training_loss_last'),validation_loss_last=r.get('validation_loss_last'),parent_selection=c['baseline']['parent_selection'],ratio=(c.get('pruning') or {}).get('sparsity'),ranking=c['baseline']['ranking'],ranking_seed=c['baseline']['ranking_seed'],validation_loss=im.get('loss'),error=json.dumps(r.get('error')) if r.get('error') else None))
        io.write_json(self.root/'development/configuration_tracker.json',dict(policy=self.policy,choices=self.ledger['choices'],rows=rows,note='Validation-only recipe screening; thresholds are project choices, not clinical targets. Old and revised cohorts remain distinct; failed trials retained.'),root=self.root)
        if rows:
            text=StringIO();writer=csv.DictWriter(text,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);io.publish(self.root/'development/configuration_tracker.csv',text.getvalue().encode(),root=self.root)
        subprocess.run([sys.executable,str(ROOT/'tools/build_results.py')],cwd=ROOT,check=True)


class SessionBoundary(Exception):pass


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--policy',type=Path,required=True);parser.add_argument('--continue-reference-session',action='store_true');args=parser.parse_args()
    policy=e.read_json(args.policy);root=ROOT/'artifacts/baselines'/policy['study_id'];root.mkdir(parents=True,exist_ok=True)
    with costs.lease(root):
        study=RecipeStudy(args.policy)
        start=datetime.now(timezone.utc)
        if args.continue_reference_session:start=datetime.fromisoformat(study.old['sessions'][0]['started_at'])
        deadline=(start+timedelta(hours=study.policy['session_hours'])).timestamp()
        session=dict(started_at=now(),continuous_start=start.isoformat(),deadline=datetime.fromtimestamp(deadline,timezone.utc).isoformat(),status='waiting_for_reference_boundary')
        study.ledger['sessions'].append(session);study.save()
        try:
            while True:
                previous=e.read_json(study.reference/'execution/live_status.json');old=e.read_json(study.reference/'execution/ledger.json')
                if not any(r['status']=='running' for r in old['jobs'].values()) and previous['status']!='running':break
                if time.time()>=deadline:raise SessionBoundary('Continuous session exhausted while waiting')
                time.sleep(15)
            study.old=old;study.adopt_references();study.capacity();session['status']='searching';study.save();study.publish()
            study.search(deadline);session['status']='running_revised_controls';study.save()
            study.cohort(deadline);session['status']='execution_complete';study.ledger['quality_complete']=all(v['quality']['passed'] for v in study.ledger['choices'].values());study.publish()
        except SessionBoundary as error:session.update(status='paused_session_boundary',reason=str(error))
        except BaseException as error:session.update(status='interrupted' if isinstance(error,(KeyboardInterrupt,InterruptedError)) else 'failed',error=dict(type=type(error).__name__,message=str(error)));raise
        finally:session['ended_at']=now();study.save()


if __name__=='__main__':main()
