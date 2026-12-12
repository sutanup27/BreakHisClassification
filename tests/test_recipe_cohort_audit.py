"""Independent complete-case audit and a strict stop on incomplete recipe cohorts."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from breakhis import experiment_io as io
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('recipe_audit',ROOT/'tools/audit_recipe_cohort.py');audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


class RecipeAudit(unittest.TestCase):
    def test_complete_matrix_and_missing_case_are_distinguished(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);policy=dict(primary_seed=102,repeat_seed=103,ratios=[.25,.5,.75],repeat_ratio=.5,recovery_epochs=dict(vgg=10,resnet18=10));jobs=[];records={};configs={}
            choices={m:dict(run_id='parent-'+m,recipe=dict(optimizer='adam',learning_rate=.001,weight_decay=.0001,scheduler='cosine',epochs=30),quality=dict(passed=True)) for m in ('vgg','resnet18','mobilenet_v3_small')}
            for model in ('vgg','resnet18'):
                for seed,ratios in ((102,policy['ratios']),(103,[.5])):
                    cases=[(k,r) for r in ratios for k in ('l1_channel','random_channel','l1_mask','narrow_scratch')]+[('dense_continue',None)]
                    for kind,ratio in cases:
                        key=model+'-'+str(seed)+'-'+kind+'-'+str(ratio);run=root/key;run.mkdir();file=run/'development/results.json';io.write_json(file,{},root=root)
                        records[key]=dict(status='completed',run=str(run),results_sha256=audit.e.digest(file),cost=dict(unknown_work=False))
                        jobs.append(dict(job_id=key,model=model,seed=seed,kind=kind,ratio=ratio))
                        recipe=choices[model]['recipe'];cfg=dict(training=dict(recipe,epochs=40 if kind=='narrow_scratch' else 10 if kind=='dense_continue' else 30),pruning=None if kind in ('narrow_scratch','dense_continue') else dict(finetune_epochs=10),data=dict(magnification='all',source='cancer_binary'),baseline=dict(parent_selection=str(root/(model+'-'+str(seed))/'development/selection.json')))
                        configs[str(run)]=cfg
            for m in choices:records['parent-'+m]=dict(run=str(root/('parent-'+m)))
            io.write_json(root/'policy.json',policy,root=root);io.write_json(root/'jobs.json',dict(fit_jobs=jobs),root=root);io.write_json(root/'execution/ledger.json',dict(jobs=records,choices=choices),root=root)
            def phase(run):return (configs.get(str(run),{}),{},{},{})
            with patch.object(audit.a,'development',side_effect=phase):result=audit.audit(root)
            self.assertTrue(result['execution_complete']);self.assertEqual(result['completed_control_cases'],36);self.assertEqual(len(result['matched_parent_bindings']),4)
            records[jobs[0]['job_id']]['status']='failed';io.write_json(root/'execution/ledger.json',dict(jobs=records,choices=choices),root=root)
            with patch.object(audit.a,'development',side_effect=phase):result=audit.audit(root)
            self.assertFalse(result['execution_complete']);self.assertEqual(len(result['missing']),1)


if __name__=='__main__':unittest.main()
