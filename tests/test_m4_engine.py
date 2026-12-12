import itertools
import unittest
import torch
from breakhis.checkpoints import create_model
from tools import m4_engine as engine


class M4EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_iterated_vgg_removal_lineage_and_round_trip(self):
        torch.manual_seed(404);model=create_model('vgg',channels=[8]*8).eval()
        original={k:v.clone() for k,v in model.state_dict().items()}
        scores={g:list(range(w)) for g,w in engine.widths(model,'vgg').items()}
        one,kept=engine.prune(model,'vgg',['backbone.conv3'],.25,scores)
        two,_=engine.prune(one,'vgg',['backbone.conv3'],.5)
        self.assertEqual(two.backbone.conv3.out_channels,3)
        self.assertEqual(two.backbone.conv4.in_channels,3)
        self.assertTrue(set(two.m4_lineage['backbone.conv3'])<=set(kept['backbone.conv3']))
        self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in original.items()))
        two.eval();x=torch.randn(2,3,32,32)
        restored=engine.from_payload(engine.model_payload(two,'vgg',{}),'cpu').eval()
        self.assertTrue(torch.equal(two(x),restored(x)))
        restored(x).sum().backward()
        self.assertTrue(any(p.grad is not None for p in restored.parameters()))

    def test_iterated_residual_dependencies(self):
        model=create_model('resnet18').eval()
        one,_=engine.prune(model,'resnet18',['stage2'],.25)
        two,_=engine.prune(one,'resnet18',['stage2'],.25)
        self.assertEqual(two.layer2[0].downsample[0].out_channels,72)
        self.assertEqual(two.layer3[0].conv1.in_channels,72)
        self.assertEqual(two.layer2[1].conv2.out_channels,72)
        self.assertEqual(tuple(two(torch.randn(2,3,32,32)).shape),(2,2))
        self.assertEqual(model.layer2[0].conv2.out_channels,128)

    def test_trace_ratio_matches_exhaustive_fixed_cardinality(self):
        between=[2.,7.,1.,8.,3.];within=[1.,5.,.2,3.,4.]
        ids=engine.trace_select(between,within,3)
        ratio=sum(between[i] for i in ids)/sum(within[i] for i in ids)
        optimum=max(sum(between[i] for i in choice)/sum(within[i] for i in choice)
                    for choice in itertools.combinations(range(5),3))
        self.assertAlmostEqual(ratio,optimum)
        self.assertEqual(ids,engine.trace_select(between,within,3))

    def test_bad_ranking_or_dependencies_refused(self):
        model=create_model('vgg',channels=[4]*8)
        with self.assertRaises(ValueError):engine.rebuild(model,'vgg',{'unknown':[0]})
        scores={g:[float('nan')]*w for g,w in engine.widths(model,'vgg').items()}
        with self.assertRaises(ValueError):engine.prune(model,'vgg',['backbone.conv1'],.25,scores)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA criterion fidelity check')
    def test_gate_taylor_matches_explicit_learnable_gates(self):
        torch.manual_seed(404);model=create_model('vgg',channels=[4]*8).cuda().eval()
        x=torch.randn(4,3,32,32);y=torch.tensor([0,1,0,1]);gates={};handles=[]
        for group,members in engine.graph(model,'vgg').items():
            gate=torch.ones(4,device='cuda',requires_grad=True);gates[group]=gate
            def hook(module,inputs,output,gate=gate):return output*gate.view(1,-1,1,1)
            handles.append(model.get_submodule(members[0][1]).register_forward_hook(hook))
        torch.nn.functional.cross_entropy(model(x.cuda()),y.cuda()).backward()
        expected={g:p.grad.detach().square().cpu() for g,p in gates.items()}
        for handle in handles:handle.remove()
        observed=engine.rank_gradients(model,'vgg',x,y,4)
        for group,values in expected.items():self.assertTrue(torch.allclose(torch.tensor(observed[group]),values,atol=1e-9,rtol=1e-4))
        self.assertGreater(sum(float(v.sum()) for v in expected.values()),0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA full-spatial scatter check')
    def test_streaming_trace_scatter_matches_direct_class_scatter(self):
        model=create_model('vgg',channels=[4]*8).cuda().eval()
        x=torch.randn(4,3,32,32);y=torch.tensor([0,0,1,1]);values=[]
        handle=model.backbone.bn0.register_forward_hook(lambda m,i,o:values.append(o.detach().double().clone()))
        with torch.no_grad():model(x.cuda())
        handle.remove();v=values[0]
        within=sum((v[y==label] - v[y==label].mean(0)).square().sum((0,2,3)) for label in (0,1))
        between=sum(2*(v[y==label].mean(0)-v.mean(0)).square().sum((1,2)) for label in (0,1))
        result=engine.trace_statistics(model,'vgg',x,y,2)['backbone.conv0']
        self.assertTrue(torch.allclose(torch.tensor(result[0]),between.cpu().float(),atol=1e-5,rtol=1e-5))
        self.assertTrue(torch.allclose(torch.tensor(result[1]),within.cpu().float(),atol=1e-5,rtol=1e-5))


if __name__=='__main__':unittest.main()
