"""M2-T19/T20 saved-only review protocol and hand-computed frontier cases."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import review_m2 as r


class M2Review(unittest.TestCase):
    def test_gpu_profile_cannot_mix_checkpoint_phase_or_measurement(self):
        report={k:k for k in ('phase','split','run_id','model_role','config_sha256','manifest_sha256','checkpoint_sha256','preprocessing','aggregation','threshold')}
        report['benchmark']={k:k for k in ('protocol','input_shape','dtype','input_seed','input_sha256','warmup','repeats','timing_method','excludes','includes')}
        profile=copy.deepcopy(report);profile['benchmark']['runtime']={'device':'cuda:0'}
        r.validate_device_profile(profile,report)
        for field in ('phase','checkpoint_sha256'):
            bad=copy.deepcopy(profile);bad[field]='other'
            with self.assertRaises(ValueError):r.validate_device_profile(bad,report)
        bad=copy.deepcopy(profile);bad['benchmark']['repeats']=999
        with self.assertRaises(ValueError):r.validate_device_profile(bad,report)

    def test_dominance_ties_tradeoffs_missing_support_and_slowdowns(self):
        def point(key,sens,spec,latency):
            return dict(id=key,sensitivity=sens,specificity=spec,cpu_median_ms=latency,
                        benign_support=4,malignant_support=9)
        rows=[point('parent',.8,.8,10),point('tie',.8,.8,10),point('slow',.7,.7,15),
              point('tradeoff',.9,.6,8),point('zero-gain',.7,.7,10),point('unsupported',1,1,1)]
        rows[-1]['benign_support']=0
        ids,diagnostics=r.frontier(rows)
        self.assertEqual(set(ids),{'parent','tie','tradeoff'})
        self.assertEqual(diagnostics[0]['id'],'unsupported')
        self.assertEqual(len(rows),6)
        rows.append(point('invalid',float('nan'),1,1))
        self.assertEqual(len(r.frontier(rows)[1]),2)

    def test_measurement_invariants_exclude_recipe_but_not_runtime_or_data(self):
        cfg=dict(data=dict(source='binary',magnification='all'),evaluation=dict(device='cpu'),training=dict(optimizer='adam'))
        inputs=dict(identity=dict(manifest_sha256='manifest'))
        sel=dict(preprocessing='crop',classes=['benign','malignant'],class_to_idx={'benign':0,'malignant':1},aggregation='equal-mag',threshold='argmax')
        report=dict(benchmark={k:k for k in ('protocol','input_shape','dtype','input_seed','input_sha256','warmup','repeats','timing_method','excludes','includes','runtime')})
        base=r.protocol(cfg,inputs,sel,report)
        cfg['training']['optimizer']='sgd'
        self.assertEqual(base,r.protocol(cfg,inputs,sel,report))
        changed=copy.deepcopy(report);changed['benchmark']['runtime']='cuda'
        self.assertNotEqual(base,r.protocol(cfg,inputs,sel,changed))
        inputs['identity']['manifest_sha256']='different'
        self.assertNotEqual(base,r.protocol(cfg,inputs,sel,report))

    def test_changed_phase_metric_or_result_hash_refused_without_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            run=Path(folder);(run/'development').mkdir()
            cfg={'training':{}};inputs={'identity':{'manifest_sha256':'abc'}}
            sel={'roles':{'dense':{}},'designated_role':'dense'}
            metric={'accuracy':90}
            result=dict(config=cfg,identity=inputs['identity'],phase='development',split='validation',designated_role='dense',designated_metrics=metric)
            file=run/'development/results.json';file.write_text(json.dumps(result))
            record=dict(results_sha256=r.e.digest(file),metrics=metric)
            with patch.object(r.artifacts,'development',return_value=(cfg,{},inputs,sel)),patch.object(r.artifacts,'validate_report',return_value=(metric,{})),patch.object(r.e,'run_experiment',side_effect=AssertionError('fit during review')):
                r.verified(run,record)
                result['split']='test';file.write_text(json.dumps(result));record['results_sha256']=r.e.digest(file)
                with self.assertRaisesRegex(ValueError,'inconsistent'):r.verified(run,record)
                result['split']='validation';file.write_text(json.dumps(result))
                with self.assertRaises(ValueError):r.verified(run,record)
                record['results_sha256']=r.e.digest(file);record['metrics']={'accuracy':99}
                with self.assertRaises(ValueError):r.verified(run,record)


if __name__=='__main__':unittest.main()
