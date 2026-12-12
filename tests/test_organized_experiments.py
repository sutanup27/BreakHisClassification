import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools.organize_experiments import coded_name, digest, publish, write_text


class OrganizedExperiments(unittest.TestCase):
    def test_windows_sharing_violation_retries_atomic_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'result.json'
            original=Path.replace
            calls=[]
            def replace(source,destination):
                calls.append(destination)
                if len(calls)<3:
                    error=PermissionError('sharing violation');error.winerror=32
                    raise error
                return original(source,destination)
            with patch.object(Path,'replace',replace), patch('tools.organize_experiments.time.sleep'):
                write_text(target,'complete')
            self.assertEqual(target.read_text(),'complete')
            self.assertEqual(len(calls),3)

    def test_encoded_models_and_configs_preserve_source_and_detect_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);runs=root/'artifacts/experiments';run=runs/'example';run.mkdir(parents=True)
            checkpoint=root/'checkpoint';checkpoint.mkdir()
            source=checkpoint/'train.pth';source.write_bytes(b'checkpoint fixture')
            config=dict(data=dict(magnification='all',manifest='manifest.json'),
                        training=dict(model='vgg',seed=102,epochs=20),baseline=dict(kind='standard'),pruning=None)
            report=dict(image_metrics=dict(accuracy=91.5,balanced_accuracy=.9,sensitivity=.95,specificity=.85),
                        benchmark=dict(latency_ms=dict(median=10)))
            inputs=dict(checkpoint_directory=str(checkpoint),identity=dict(manifest_sha256='abc',runtime={}))
            selection=dict(designated_role='dense',roles=dict(dense=dict(epoch=3,checkpoint=dict(root='checkpoint',path='train.pth',sha256=digest(source)))))
            for path,value in [(run/'inputs.json',inputs),(run/'development/selection.json',selection)]:
                path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(value))
            record=dict(run='example',config=config,role='dense',phase='development',split='validation',metrics=report,gpu_metrics=None)
            output=root/'experiment';publish([record],runs,output)
            code=coded_name('example',config,{})
            directory=output/code
            self.assertEqual(json.loads((directory/'config.json').read_text()),config)
            model=json.loads((directory/'model_paths.json').read_text())['dense']
            self.assertEqual(Path(model['path']).name,code+'--dense.pth')
            self.assertTrue(os.path.samefile(source,model['path']))
            publish([record],runs,output)
            source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'binding changed'):publish([record],runs,output)

    def test_run_identity_distinguishes_repeated_recipes_and_unsafe_names_refuse(self):
        config=dict(data=dict(magnification='all'),training=dict(model='vgg',seed=102),baseline=dict(kind='standard'))
        self.assertNotEqual(coded_name('one',config,{}),coded_name('two',config,{}))
        config['training']['model']='../../escape'
        with self.assertRaises(ValueError):coded_name('one',config,{})


if __name__=='__main__':unittest.main()
