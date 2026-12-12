"""Retained-parent matrix covers 36 controls with model-specific primary seeds."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools.complete_m2 import RetainedStudy
from breakhis import experiments as e


class RetainedMatrix(unittest.TestCase):
    def test_model_seed_lineage_and_complete_matched_budgets(self):
        study = RetainedStudy.__new__(RetainedStudy)
        root = Path(__file__).resolve().parents[1]
        study.retained = {}
        for model, seed, epochs in [('vgg',102,35),('resnet18',103,20),('mobilenet_v3_small',102,30)]:
            config=e.read_json(root/'configs/experiments/vgg_baseline.json')
            config['baseline']=dict(kind='standard',parent_selection=None,channels=None,topology_checkpoint=None,ranking=None,ranking_seed=None)
            config['training'].update(model=model,seed=seed,epochs=epochs,pretrained=True)
            study.retained[model]=dict(run_id='parent-'+model,configuration=config)
        study.policy = dict(model_seeds={'vgg':[102,103],'resnet18':[103,102]},ratios=[.25,.5,.75])
        study.ledger = dict(choices={model:dict(run_id=r['run_id'],recipe={k:r['configuration']['training'][k]
            for k in ('optimizer','learning_rate','weight_decay','scheduler','epochs')}) for model,r in study.retained.items()})
        calls=[]
        def run(model,seed,kind,config,deadline,ratio=None):
            calls.append((model,seed,kind,copy.deepcopy(config),ratio))
            return model+'-'+kind+'-'+str(seed)+'-'+str(ratio)
        with tempfile.TemporaryDirectory() as directory,patch.object(study,'run',side_effect=run),patch.object(study,'verify',return_value=({}, {}, dict(checkpoint_directory=directory), {})),patch('tools.complete_m2.read_checkpoint',return_value=dict(architecture_config=dict(channels=[2]*8))):
            study.matrix(float('inf'))
        self.assertEqual(len(calls),38)
        self.assertEqual(sum(kind=='repeat_parent' for _,_,kind,_,_ in calls),2)
        self.assertEqual(sum(kind=='dense_continue' for _,_,kind,_,_ in calls),4)
        for model,seed,kind,cfg,ratio in calls:
            B=study.ledger['choices'][model]['recipe']['epochs']
            self.assertEqual(cfg['training']['seed'],seed)
            if kind=='repeat_parent':
                self.assertTrue(cfg['training']['pretrained'])
                self.assertEqual(seed,study.policy['model_seeds'][model][1])
            else:
                self.assertFalse(cfg['training'].get('pretrained',False))
                self.assertEqual(cfg['training']['epochs'],B+10 if kind=='narrow_scratch' else 10 if kind=='dense_continue' else B)
                if cfg['pruning']:self.assertEqual(cfg['pruning']['finetune_epochs'],10)
        for model in ('vgg','resnet18'):
            primary,repeat=study.policy['model_seeds'][model]
            self.assertEqual(sum(m==model and s==primary for m,s,*_ in calls),13)
            self.assertEqual(sum(m==model and s==repeat for m,s,*_ in calls),6)


if __name__=='__main__':unittest.main()
