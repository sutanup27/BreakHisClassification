import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('baseline_hparams', ROOT/'tools/search_baseline_hparams.py')
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


class HyperparameterSearchTests(unittest.TestCase):
    def test_only_requested_training_parameters_vary(self):
        allowed = {'optimizer', 'learning_rate', 'batch_size', 'epochs'}
        for model, recipes in campaign.RECIPES.items():
            reference = campaign.configure(ROOT, model, 0, 102)
            seen = set()
            for index in range(len(recipes)):
                config = campaign.configure(ROOT, model, index, 102)
                for key in reference:
                    if key not in ('training', 'name'):
                        self.assertEqual(reference[key], config[key])
                for key in reference['training'].keys() - allowed:
                    self.assertEqual(reference['training'][key], config['training'][key])
                values = tuple(config['training'][key] for key in sorted(allowed))
                self.assertNotIn(values, seen)
                seen.add(values)
                self.assertIn(config['training']['batch_size'], (16, 32, 64))
                self.assertEqual(config['training']['weight_decay'], .0001)
            self.assertEqual(len(seen), 6)

    def test_confirmation_changes_only_seed_and_name(self):
        first = campaign.configure(ROOT, 'resnet18', 0, 102)
        repeat = campaign.configure(ROOT, 'resnet18', 0, 103)
        repeat['name'] = first['name']
        repeat['training']['seed'] = first['training']['seed']
        self.assertEqual(first, repeat)


if __name__ == '__main__':
    unittest.main()
