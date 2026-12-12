"""Bounded recipe iteration and two-seed acceptance without model training."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import improve_baselines as x


class ImprovementCampaign(unittest.TestCase):
    def test_failed_target_advances_recipe_and_requires_both_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manifest=root/'manifest.json';manifest.write_text('{}')
            weights=root/'weight.pth';weights.write_bytes(b'fixture')
            def save(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            save(root/'pretrained_sources.json',[dict(path=str(weights),sha256=x.e.digest(weights))])
            save(root/'policy.json',dict(session_hours=8,total_compute_hours=48))
            save(root/'inputs.json',dict(core=x.e.revision()['source_sha256'],controller=x.e.digest(Path(x.__file__)),policy=x.e.digest(root/'policy.json'),weights=x.e.digest(root/'pretrained_sources.json'),manifest=x.e.digest(manifest)))
            save(root/'execution/ledger.json',dict(jobs={},choices={},sessions=[]))
            configure=x.configure
            def cfg(*args):
                value=configure(*args);value['data']['manifest']=str(manifest);return value
            calls=[];configs={}
            def fit(file,run_id,resume):
                config=x.e.read_json(file);configs[run_id]=config;calls.append(run_id)
                # First ResNet recipe passes seed 102 but fails seed 103.
                accuracy=89 if run_id=='m2b90-resnet18-r1-s103' else 92
                metric=dict(image_metrics=dict(accuracy=accuracy,balanced_accuracy=.9,sensitivity=.9,specificity=.9))
                save(root/'runs'/run_id/'development/dense.metrics.json',metric)
                save(root/'runs'/run_id/'development/results.json',{})
            def verified(run):return configs[run.name],{},{},dict(roles=dict(dense=dict(epoch=1)))
            cost=dict(actual_optimizer_steps=1,image_presentations=2,child_wall_seconds=1,unknown_work=False)
            with patch.object(x,'configure',side_effect=cfg),patch.object(x.e,'RUNS',root/'runs'),patch.object(x.e,'run_experiment',side_effect=fit),patch.object(x.a,'development',side_effect=verified),patch.object(x.costs,'job_cost',return_value=cost),patch.object(x.costs,'lease',return_value=nullcontext()),patch.object(x,'publish'):
                x.run(root)
            result=x.e.read_json(root/'development/completion.json')
            self.assertTrue(result['all_models_above_90_both_seeds'])
            self.assertEqual(result['choices']['resnet18']['run_id'],'m2b90-resnet18-r2-s102')
            self.assertEqual(len(calls),8)
            self.assertFalse(any('r3' in key or 'r4' in key for key in calls))
            signature=x.e.read_json(root/'inputs.json');signature['controller']='changed';save(root/'inputs.json',signature)
            with self.assertRaisesRegex(ValueError,'Frozen source'):x.run(root)


if __name__=='__main__':unittest.main()
