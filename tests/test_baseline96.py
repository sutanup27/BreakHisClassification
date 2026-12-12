import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('baseline96', ROOT/'tools/search_baseline96.py')
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


class Baseline96Tests(unittest.TestCase):
    def test_target_is_inclusive_and_checks_class_rates(self):
        metrics = {'image_metrics': dict(accuracy=96, balanced_accuracy=.9,
                                        sensitivity=.95, specificity=.85)}
        self.assertTrue(campaign.passed(metrics))
        metrics['image_metrics']['accuracy'] = 95.99
        self.assertFalse(campaign.passed(metrics))
        metrics['image_metrics'].update(accuracy=97, specificity=.79)
        self.assertFalse(campaign.passed(metrics))

    def test_fresh_configs_preserve_split_and_pretraining(self):
        source = campaign.e.read_json(ROOT/'artifacts/baselines/m2-baseline-improvement-20261110/configs/m2b90-resnet18-r1-s103.json')
        for model, recipes in campaign.RECIPES.items():
            for index in range(len(recipes)):
                config = campaign.configure(ROOT, model, index, 102)
                self.assertEqual(config['data'], source['data'])
                self.assertTrue(config['training']['pretrained'])
                self.assertEqual(config['training']['model'], model)
                self.assertEqual(config['training']['selection_metric'], 'accuracy')
                self.assertIsNone(config['pruning'])
                self.assertGreaterEqual(config['training']['epochs'], 50)


if __name__ == '__main__':
    unittest.main()
