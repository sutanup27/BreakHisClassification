import copy
import unittest
from unittest.mock import patch

from tools.refresh_baselines import FollowupStudy, MODELS, RECIPE_FIELDS, choose


def record(model, accuracy, seed=102):
    return dict(status='completed',selected_epoch=4,
        config=dict(name='baseline',schema_version=2,data={'magnification':'all'},pruning=None,
            baseline=dict(kind='standard',parent_selection=None,channels=None,
                          topology_checkpoint=None,ranking=None,ranking_seed=None),
            training=dict(model=model,seed=seed,optimizer='adam',learning_rate=1e-5,
                          weight_decay=1e-4,scheduler='cosine',epochs=40,batch_size=16,pretrained=True)),
        metrics=dict(image_metrics=dict(accuracy=accuracy,balanced_accuracy=.9,loss=.2)))


class RefreshTests(unittest.TestCase):
    def test_select_primary_before_repeat_without_seed_cherry_picking(self):
        records = {m:record(m,91) for m in MODELS}
        records['strong'] = record('resnet18',94)
        records['repeat'] = record('resnet18',99,103)
        records['pruned'] = record('resnet18',100)
        records['pruned']['config']['pruning'] = {'sparsity':.5}
        result = choose(records)
        self.assertEqual(result['resnet18']['run_id'],'strong')
        records['strong']['config']['training']['epochs'] = 999
        self.assertEqual(result['resnet18']['configuration']['training']['epochs'],40)

    def test_control_copies_selected_batch_and_recipe_without_pretraining(self):
        study = FollowupStudy.__new__(FollowupStudy)
        source = record('vgg',92)['config']
        study.retained = {'vgg':{'configuration':source}}
        recipe = {k:source['training'][k] for k in RECIPE_FIELDS}
        result = study.standard('vgg',103,dict(recipe,epochs=50))
        self.assertEqual(result['training']['batch_size'],16)
        self.assertNotIn('pretrained',result['training'])
        self.assertEqual(source['training']['epochs'],40)

    def test_reuse_confirmed_repeat_instead_of_refitting(self):
        study = FollowupStudy.__new__(FollowupStudy)
        repeat = record('resnet18',90,103)
        study.ledger = {'jobs':{'confirmed-repeat':repeat}}
        config = copy.deepcopy(repeat['config'])
        config['training'].pop('pretrained')
        with patch.object(study,'verify') as verify:
            self.assertEqual(study.run('resnet18',103,'repeat_parent',config,0),'confirmed-repeat')
            verify.assert_called_once_with('confirmed-repeat')


if __name__ == '__main__':
    unittest.main()
