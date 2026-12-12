import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from torch.utils.data import TensorDataset
from types import SimpleNamespace
from breakhis.checkpoints import create_model
from tools import m4_engine as engine
from tools import run_m4 as runner
import tools.review_m4


class Session:
    def __init__(self,fail_at=None):self.calls=0;self.fail_at=fail_at
    def headroom(self,seconds):
        self.calls+=1
        if self.calls==self.fail_at:raise InterruptedError('simulated committed-epoch interruption')


@unittest.skipUnless(torch.cuda.is_available(),'CUDA committed-recovery integration')
class RecoveryTests(unittest.TestCase):
    def test_interrupted_recovery_matches_uninterrupted_weights(self):
        torch.set_num_threads(2);torch.manual_seed(404)
        source=create_model('vgg',channels=[4]*8).eval()
        child,_=engine.prune(source,'vgg',['backbone.conv3'],.25)
        x=torch.randn(4,3,32,32);y=torch.tensor([0,1,0,1])
        rows=[dict(group_id=str(i),label='malignant' if target else 'benign',magnification='40X') for i,target in enumerate(y.tolist())]
        data=SimpleNamespace(training=TensorDataset(x,y),vx=x,vy=y,rows=rows)
        parent=dict(model='vgg',seed=102,run_id='test-parent',configuration=dict(training=dict(batch_size=2,optimizer='adam',learning_rate=.001,weight_decay=.0001)))
        reference=dict(metrics=engine.metrics(rows,engine.predict(source,x,2)),original_scores=engine.magnitude(source,'vgg'),
                       dense_parameters=sum(p.numel() for p in source.parameters()))
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            results=[];lasts=[]
            for mode in ('full','resumed'):
                out=Path(tmp)/mode;out.mkdir()
                runner.save_model(out/'candidate.pth',engine.model_payload(child,'vgg',{}))
                selected=dict(id='fixture',checkpoint='candidate.pth',ancestor_adaptation_steps=16)
                with patch.object(runner,'OUT',out):
                    if mode=='resumed':
                        with self.assertRaises(InterruptedError):runner.full_recovery(parent,data,reference,'B',selected,Session(4))
                        saved=torch.load(out/'results/vgg-s102-B/recovery-last.pth',map_location='cpu',weights_only=False)
                        self.assertEqual(saved['epoch'],3)
                    result=runner.full_recovery(parent,data,reference,'B',selected,Session())
                    cached=runner.full_recovery(parent,data,reference,'B',selected,Session())
                    self.assertEqual(result,cached)
                    results.append(result)
                    lasts.append(torch.load(out/'results/vgg-s102-B/recovery-last.pth',map_location='cpu',weights_only=False))
            self.assertEqual(results[0]['metrics'],results[1]['metrics'])
            self.assertEqual(results[0]['selected_epoch'],results[1]['selected_epoch'])
            self.assertTrue(all(torch.equal(value,lasts[1]['model']['state_dict'][key]) for key,value in lasts[0]['model']['state_dict'].items()))


if __name__=='__main__':unittest.main()
