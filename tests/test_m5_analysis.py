import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import numpy as np
from tools import m5_analysis as a,run_m5 as runner


class M5AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(group_id=g,label=label,magnification='40X',subtype=label,path=g+str(i))
            for g,label,n in [('b1','benign',1),('b2','benign',3),('m1','malignant',2),('m2','malignant',4)] for i in range(n)]
        self.good=[[.9,.1] if r['label']=='benign' else [.1,.9] for r in self.rows]

    def test_paired_identical_predictions_are_exact_zero(self):
        groups=a.metrics(self.rows,self.good)['groups'];keys,t,d=a.draws_for(groups,1000,5)
        values=a.bootstrap_values(self.rows,self.good,keys,t,d)
        for v in values.values():self.assertEqual(a.interval(v-v)['low'],0)
        self.assertTrue(np.all(values['group_sensitivity']==1))

    def test_group_resampling_preserves_image_cluster_weights(self):
        bad=[list(p) for p in self.good]
        for i,r in enumerate(self.rows):
            if r['group_id']=='m2':bad[i]=[.9,.1]
        keys,t,d=a.draws_for(a.metrics(self.rows,bad)['groups'],2000,5)
        values=a.bootstrap_values(self.rows,bad,keys,t,d)
        self.assertAlmostEqual(np.mean(values['group_sensitivity']),.5,delta=.03)
        self.assertLess(np.mean(values['image_accuracy']),1)
        self.assertEqual(a.interval(values['group_sensitivity'])['low'],0)

    def test_probabilities_ties_and_single_class_support(self):
        result=a.evaluate(self.rows,[[.5,.5] for _ in self.rows])
        self.assertEqual(result['group']['sensitivity'],0)
        self.assertEqual(result['group']['specificity'],1)
        self.assertIsNone(result['by_subtype']['benign']['image'].get('roc_auc'))
        self.assertIsNone(a.probability_metrics([0,0],[[.7,.3],[.8,.2]])['roc_auc'])
        with self.assertRaises(ValueError):a.probability_metrics([0],[[float('nan'),0]])

    def test_paired_mismatch_rejected(self):
        keys,t,d=a.draws_for(a.metrics(self.rows,self.good)['groups'],10,5)
        with self.assertRaises(ValueError):a.bootstrap_values(self.rows,self.good,['missing',*keys[1:]],t,d)

    def test_step_gate_rejects_missing_and_tampered_outputs(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(runner,'OUT',Path(directory)):
            with self.assertRaises((FileNotFoundError,ValueError)):runner.require(1)
            runner.save('a.json',dict(x=1));runner.proof(1,['a.json'],dict(test=True));runner.require(1)
            runner.save('a.json',dict(x=2))
            with self.assertRaises(ValueError):runner.require(1)


if __name__=='__main__':unittest.main()
