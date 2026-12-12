"""Readable report identities, exhaustive payloads and safe device-profile matching."""
import copy
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('results_builder',ROOT/'tools/build_results.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)


class ResultsDashboard(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.runs=self.root/'artifacts/experiments';self.run=self.runs/'readable-fixture-123456789abc';self.run.mkdir(parents=True)
        self.config=dict(data=dict(data_root=str(self.root/'Dataset'),magnification='all'),training=dict(model='resnet18',seed=102,optimizer='adam',scheduler='none',learning_rate=.0001),baseline=dict(kind='prune_from_parent',ranking='random'),pruning=dict(method='channel',sparsity=.5,finetune_epochs=5))
        self.metric=dict(checkpoint_sha256='abc',split='validation',image_metrics=dict(accuracy=80,precision=.9,loss=.3,per_class={'benign':dict(precision=.8,recall=.7,f1=.75,support=10)}),group_metrics=dict(balanced_accuracy=.75),size=dict(logical_parameters=123,checkpoint_file_bytes=1234),benchmark=dict(runtime=dict(device='cpu'),latency_ms=dict(median=20,p95=30),samples_ms=[10,20,30]))
        self.write(self.run/'config.json',self.config)
        self.write(self.run/'development/finetuned.metrics.json',self.metric)
    @staticmethod
    def write(file,payload):file.parent.mkdir(parents=True,exist_ok=True);file.write_text(json.dumps(payload),encoding='utf-8')
    def test_names_describe_model_stage_treatment_role_phase(self):
        study=dict(job=dict(kind='random_channel',scope='main',ratio=.5))
        name=b.identity(self.config,self.run.name,'finetuned','development','validation','real',study)
        for text in ('ResNet18','Main study','Random channels 50%','Recovered pruned model','Pooled','S102','Validation'.lower()):self.assertIn(text,name['display_name'])
        self.assertRegex(name['readable_id'],r'^[a-z0-9_.-]+$')
    def test_dense_reference_is_not_mislabelled_as_pruned(self):
        self.config['baseline']={'kind':'standard'}
        name=b.identity(self.config,self.run.name,'dense','legacy','test','verification',{})
        self.assertEqual(name['stage_label'],'Verification');self.assertEqual(name['role_label'],'Dense reference before pruning')
    def test_scratch_continuation_and_compact_roles_are_explicit(self):
        for kind,model,role,expected in [('narrow_scratch','resnet18','dense','Scratch-trained narrow model'),('dense_continue','vgg','finetuned','Continued dense model'),('standard','mobilenet_v3_small','dense','Compact trained model')]:
            self.config['baseline']['kind']=kind;self.config['training']['model']=model;self.config['pruning']=None
            self.assertEqual(b.identity(self.config,'run',role,'development','validation','real',{})['role_label'],expected)
    def test_full_metrics_resources_history_cost_and_matching_gpu_profile_retained(self):
        checkpoint=self.root/'checkpoint';self.write(self.run/'inputs.json',dict(checkpoint_directory=str(checkpoint)))
        resources=dict(attempts=[dict(cuda_peak_allocated_bytes=123,cpu_peak_rss_bytes=None,cpu_peak_rss_reason='Not measured')])
        self.write(checkpoint/'finetune.resources.json',resources);self.write(self.run/'finetune.history.json',dict(epochs=[dict(epoch=1,training_loss=.4)]))
        self.write(self.run/'development/results.json',dict(baseline_budget={'child_completed_epochs':1}))
        study=self.root/'artifacts/baselines/study';gpu=copy.deepcopy(self.metric);gpu['benchmark']['runtime']['device']='cuda:0';gpu['benchmark']['latency_ms']['median']=1
        profile=study/'profile.json';self.write(profile,gpu)
        self.write(study/'jobs.json',dict(fit_jobs=[dict(job_id=self.run.name,kind='pilot',scope='pilot-all')]))
        self.write(study/'execution/ledger.json',dict(jobs={self.run.name:dict(status='completed',actual_optimizer_steps=10,cuda_profile=dict(path=str(profile)))}))
        before=(self.run/'config.json').read_bytes();records,warnings=b.collect(self.runs);r=records[0]
        self.assertEqual(warnings,[]);self.assertEqual(r['metrics'],self.metric);self.assertEqual(r['gpu_metrics'],gpu)
        self.assertEqual(r['resources']['finetune'],resources);self.assertEqual(r['study_cost']['actual_optimizer_steps'],10);self.assertEqual(r['baseline_budget']['child_completed_epochs'],1)
        self.assertEqual((self.run/'config.json').read_bytes(),before)
        gpu['checkpoint_sha256']='different';self.write(profile,gpu)
        self.assertIsNone(b.collect(self.runs)[0][0]['gpu_metrics'])
        gpu['checkpoint_sha256']='abc';gpu['split']='test';self.write(profile,gpu)
        self.assertIsNone(b.collect(self.runs)[0][0]['gpu_metrics'])
    def test_missing_metrics_stay_unrecorded_and_script_text_cannot_escape_json(self):
        self.metric['note']='</script><script>alert(1)</script>';self.write(self.run/'development/finetuned.metrics.json',self.metric)
        out=self.root/'report.html'
        with patch.object(sys,'argv',['builder','--runs',str(self.runs),'--output',str(out)]):b.main()
        text=out.read_text(encoding='utf-8');payload=re.search(r'<script type="application/json" id="data">(.*?)</script>',text,re.S)[1]
        record=json.loads(payload)['records'][0]
        self.assertEqual(record['metrics']['note'],self.metric['note']);self.assertIsNone(record['gpu_metrics'])
        self.assertNotIn('</script>',payload);self.assertNotIn('__RESULTS_SCRIPT__',text)
        self.assertNotIn(b'\r\r\n',out.with_name('training_configurations.csv').read_bytes())


if __name__=='__main__':unittest.main()
