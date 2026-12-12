"""Model-specific recipe policy, bounded selection, complete controls and immutable trials."""
import copy
import importlib.util
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch
from breakhis import experiments as e,checkpoints as c
import test_baseline_initialization as fixtures

REPO=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('model_recipes',REPO/'tools/model_recipe_study.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class ModelRecipes(unittest.TestCase):
    save=fixtures.InitializationTests.save
    model=staticmethod(fixtures.InitializationTests.model)
    child=fixtures.InitializationTests.child
    def setUp(self):
        fixtures.InitializationTests.setUp(self)
        self.policy=e.read_json(REPO/'configs/baselines/m2_model_tuning.json');self.policy['study_id']='recipe-fixture'
        self.reference=self.root/'artifacts/baselines'/self.policy['reference_study'];self.reference.mkdir(parents=True)
        (self.reference/'manifest.json').write_bytes((self.root/'manifest.json').read_bytes())
        jobs=[];records={}
        for model in m.MODELS:
            for scope in ('40X','all'):
                key=model+'-'+scope;jobs.append(dict(job_id=key,kind='pilot',scope=scope,model=model))
                records[key]=dict(status='completed',committed_epochs=1,training_seconds=.1,validation_seconds=.1,child_wall_seconds=1,attempts=[dict(seconds=1)])
        self.write(self.reference/'jobs.json',dict(template=self.config,fit_jobs=jobs))
        self.write(self.reference/'execution/ledger.json',dict(jobs=records,sessions=[dict(started_at='2026-11-08T00:00:00+00:00')]))
        self.file_policy=self.root/'recipe-policy.json';self.write(self.file_policy,self.policy)
        patch.object(m,'ROOT',self.root).start()
    @staticmethod
    def write(file,payload):file.parent.mkdir(parents=True,exist_ok=True);file.write_text(json.dumps(payload))
    def study(self):return m.RecipeStudy(self.file_policy)
    @staticmethod
    def metric(sens=.9,spec=.8,loss=.3):
        return dict(image_metrics=dict(accuracy=85,balanced_accuracy=(sens+spec)/2,sensitivity=sens,specificity=spec,loss=loss),group_metrics=dict(balanced_accuracy=1.))
    def test_bounded_family_parameters_and_quality_screen(self):
        study=self.study()
        self.assertEqual(len(study.jobs),6)
        vgg=study.standard('vgg',102,self.policy['trials']['vgg'][0]);res=study.standard('resnet18',102,self.policy['trials']['resnet18'][0])
        self.assertNotEqual(vgg['training']['optimizer'],res['training']['optimizer']);self.assertNotEqual(vgg['training']['epochs'],res['training']['epochs'])
        self.assertTrue(m.quality(self.metric(),self.policy['quality'])['passed'])
        poor=m.quality(self.metric(.99,.2),self.policy['quality']);self.assertFalse(poor['passed']);self.assertIn('specificity',poor['failed_checks'])
        self.assertTrue(study.capacity()['ready'])
    def test_selection_prefers_predeclared_balanced_screen_and_bounds_second_trial(self):
        good=dict(metrics=self.metric(),quality={'passed':True},order=1,improving_at_budget_end=False)
        bad=dict(metrics=self.metric(.99,.3,.1),quality={'passed':False},order=0,improving_at_budget_end=False)
        self.assertLess(m.rank(good),m.rank(bad));self.assertFalse(m.needs_second(good));self.assertTrue(m.needs_second(bad))
        late=dict(good,improving_at_budget_end=True);self.assertTrue(m.needs_second(late))
    def test_changed_policy_refuses_and_trial_identity_changes_with_recipe(self):
        study=self.study();config=study.standard('vgg',102,self.policy['trials']['vgg'][0]);other=copy.deepcopy(config);other['training']['learning_rate']=.001
        self.assertNotEqual(study.key('vgg',102,'recipe_trial',config,None),study.key('vgg',102,'recipe_trial',other,None))
        self.policy['quality']['minimum_specificity']=.9;self.write(self.file_policy,self.policy)
        with self.assertRaisesRegex(ValueError,'Frozen'):self.study()
    def test_full_revised_matrix_keeps_lineage_budgets_ratios_and_repeat_seed(self):
        study=self.study();captured=[]
        for model in ('vgg','resnet18'):
            study.ledger['choices'][model]=dict(run_id='primary-'+model,recipe=self.policy['trials'][model][0])
        def fake(model,seed,kind,config,deadline,ratio=None):
            key=model+'-'+str(seed)+'-'+kind+'-'+str(ratio);captured.append((model,seed,kind,copy.deepcopy(config),ratio));return key
        study.run=fake;study.candidates=lambda *args:[];study.verify=lambda key:({}, {},dict(checkpoint_directory=str(self.root/key)),{})
        def topology(path):
            cfg=dict(version=1,stage_widths=[32,64,128,256],hidden_widths=[[32,32],[64,64],[128,128],[256,256]])
            return dict(architecture_config={'resnet_channels':cfg} if 'resnet18' in str(path) else {'channels':[4]*8})
        with patch.object(c,'read_checkpoint',side_effect=topology):study.cohort(time.time()+3600)
        self.assertEqual(len(captured),38)
        for model,seed,kind,cfg,ratio in captured:
            B=self.policy['trials'][model][0]['epochs'];F=self.policy['recovery_epochs'][model]
            if kind in ('l1_channel','random_channel','l1_mask'):
                self.assertEqual(cfg['training']['epochs'],B);self.assertEqual(cfg['pruning']['finetune_epochs'],F)
                self.assertEqual(cfg['baseline']['ranking_seed'],202 if kind=='random_channel' else None)
            elif kind=='narrow_scratch':self.assertEqual(cfg['training']['epochs'],B+F)
            elif kind=='dense_continue':self.assertEqual(cfg['training']['epochs'],F)
        self.assertEqual({seed for _,seed,_,_,_ in captured},{102,103})
        self.assertEqual(sum(kind=='narrow_scratch' for _,_,kind,_,_ in captured),8)
    def test_real_child_trial_is_saved_reused_and_session_headroom_protects_new_fit(self):
        study=self.study();study.publish=lambda:None
        config=study.standard('vgg',102,dict(self.policy['trials']['vgg'][0],epochs=1))
        with patch('breakhis.development.subprocess.run',side_effect=self.child):
            key=study.run('vgg',102,'recipe_trial',config,time.time()+3600)
            with patch.object(e,'run_experiment',side_effect=AssertionError('refit completed trial')):
                self.assertEqual(study.run('vgg',102,'recipe_trial',config,time.time()+3600),key)
        self.assertEqual(study.ledger['jobs'][key]['status'],'completed');self.assertEqual(study.ledger['jobs'][key]['executed_epochs'],1)
        other=copy.deepcopy(config);other['training']['seed']=103
        with self.assertRaises(m.SessionBoundary):study.run('vgg',103,'recipe_trial',other,time.time())


if __name__=='__main__':unittest.main()
