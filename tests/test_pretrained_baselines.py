import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from torch import nn
from breakhis.pretrained import initialize_vgg_features
from breakhis.models.vgg import VGG
from breakhis import checkpoints as c,experiments as e,baseline_init as b
from tools.improve_baselines import passed,configure
import test_baseline_initialization as fixtures


class PretrainedTests(unittest.TestCase):
    def test_vgg_transfer_folds_bias_into_bn_and_keeps_classifier(self):
        model=VGG(channels=[2]*8);head=copy.deepcopy(model.fc2.state_dict());state={}
        indices=[0,4,8,11,15,18,22,25]
        convs=[m for m in model.backbone if isinstance(m,nn.Conv2d)]
        for index,conv in zip(indices,convs):
            state[f'features.{index}.weight']=torch.randn_like(conv.weight)
            state[f'features.{index}.bias']=torch.randn(2)
            bn=nn.BatchNorm2d(2)
            for k,v in bn.state_dict().items():state[f'features.{index+1}.{k}']=v.clone()
            del state[f'features.{index+1}.num_batches_tracked']
        initialize_vgg_features(model,state);model.eval()
        x=torch.randn(1,3,8,8)
        expected=torch.nn.functional.conv2d(x,state['features.0.weight'],state['features.0.bias'],padding=1)/((1+1e-5)**.5)
        actual=model.backbone.bn0(model.backbone.conv0(x))
        self.assertTrue(torch.allclose(actual,expected,atol=2e-6))
        self.assertTrue(torch.equal(model.fc2.weight,head['weight']))
        with self.assertRaises(ValueError):c.create_model('vgg',pretrained=True,channels=[2]*8)

    def test_config_pretraining_is_explicit_and_not_allowed_on_controls(self):
        cfg=configure(Path('.'),'resnet18',0,102)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'config.json';path.write_text(json.dumps(cfg))
            self.assertTrue(e.load_config(path)['training']['pretrained'])
            cfg['training']['pretrained']='yes';path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):e.load_config(path)
            cfg['training']['pretrained']=True;cfg['baseline']['kind']='dense_continue';path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):e.load_config(path)

    def test_target_requires_strictly_above_90_and_both_class_rates(self):
        metric=dict(image_metrics=dict(accuracy=90,balanced_accuracy=.9,sensitivity=.9,specificity=.9))
        self.assertFalse(passed(metric));metric['image_metrics']['accuracy']=90.1;self.assertTrue(passed(metric))
        metric['image_metrics']['specificity']=.7;self.assertFalse(passed(metric))

    def test_compact_uses_explicit_imagenet_weights_and_fresh_head(self):
        import torchvision.models as models
        actual=models.mobilenet_v3_small
        with patch.object(models,'mobilenet_v3_small',side_effect=lambda **kw:actual(weights=None)) as factory:
            net=c.create_model('mobilenet_v3_small',pretrained=True)
        self.assertEqual(factory.call_args.kwargs['weights'],'IMAGENET1K_V1')
        self.assertEqual(net.classifier[-1].out_features,2)


class PretrainedWorkflow(unittest.TestCase):
    setUp=fixtures.InitializationTests.setUp
    save=fixtures.InitializationTests.save
    model=staticmethod(fixtures.InitializationTests.model)
    child=fixtures.InitializationTests.child
    run_dev=fixtures.InitializationTests.run_dev
    directory=fixtures.InitializationTests.directory
    v2=fixtures.InitializationTests.v2

    def test_pretrained_contract_and_resume_do_not_reinitialize(self):
        self.config['training']['pretrained']=True;self.v2()
        run=self.run_dev('pretrained')
        inputs=e.read_json(run/'inputs.json');self.assertTrue(inputs['initialization']['contract']['pretrained'])
        checkpoint=c.read_checkpoint(self.directory('pretrained')/'train-last.pth')
        self.assertTrue(checkpoint['config']['pretrained'])
        with patch.object(c,'create_model',side_effect=AssertionError('reinitialize completed fit')):
            with self.assertRaisesRegex(ValueError,'already completed'):e.run_experiment(self.file,run_id='pretrained',resume=True)
        with patch('breakhis.training.train',side_effect=RuntimeError('intentional training interruption')):
            with self.assertRaises(RuntimeError):self.run_dev('interrupted')
        def reload_only(*args,**kwargs):
            if kwargs.get('pretrained'):raise AssertionError('Pretrained weights reloaded during resume')
            return self.model(*args,**kwargs)
        with patch.object(c,'create_model',side_effect=reload_only):self.run_dev('interrupted',resume=True)


if __name__=='__main__':unittest.main()
