import unittest
import torch
from tools.m4_candidates import physical_candidate,protection_score,select_candidate
from breakhis.checkpoints import create_model


def summary(mean,tail,benign=0):
    return dict(malignant=dict(mean_loss_delta=mean,tail_mean_loss_delta=tail),benign=dict(mean_loss_delta=benign))


class M4Tests(unittest.TestCase):
    def test_constraints_isolate_selection_and_do_not_relax(self):
        baseline=dict(latency_ms=10,sensitivity=.98,specificity=.85)
        risky=dict(id='risky',accuracy=95,sensitivity=.90,specificity=.90,latency_ms=8,training_group_damage=summary(0,0))
        safe=dict(id='safe',accuracy=93,sensitivity=.98,specificity=.85,latency_ms=9,training_group_damage=summary(.1,.2))
        self.assertEqual(select_candidate([risky,safe],'A',baseline)['id'],'risky')
        for variant in ('B','C','D','E','D_mean'):
            self.assertEqual(select_candidate([risky,safe],variant,baseline)['id'],'safe')
        self.assertIsNone(select_candidate([risky],'D',baseline))

    def test_tail_ablation_changes_only_score_rule(self):
        baseline=dict(latency_ms=10,sensitivity=.98,specificity=.85)
        a=dict(id='a',accuracy=93,sensitivity=.98,specificity=.85,latency_ms=8,training_group_damage=summary(.01,.5))
        b=dict(a,id='b',training_group_damage=summary(.1,.1))
        self.assertEqual(select_candidate([a,b],'D_mean',baseline)['id'],'a')
        self.assertEqual(select_candidate([a,b],'D',baseline)['id'],'b')
        self.assertLess(protection_score(summary(-.1,-.05,-.02)),0)

    def test_slow_candidate_and_nonfinite_values_refused(self):
        baseline=dict(latency_ms=10,sensitivity=.98,specificity=.85)
        a=dict(id='a',accuracy=93,sensitivity=.98,specificity=.85,latency_ms=9.9)
        self.assertIsNone(select_candidate([a],'B',baseline))
        with self.assertRaises(ValueError):select_candidate([dict(a,latency_ms=float('nan'))],'A',baseline)

    def test_vgg_physical_shapes_gradients_and_source_unchanged(self):
        torch.set_num_threads(2);torch.manual_seed(102)
        model=create_model('vgg',channels=[4]*8).eval()
        state={k:v.clone() for k,v in model.state_dict().items()}
        child,info=physical_candidate(model,'vgg','backbone.conv3',.5)
        self.assertEqual(child.backbone.conv3.out_channels,2)
        self.assertEqual(child.backbone.conv4.in_channels,2)
        self.assertEqual(child.backbone.bn3.num_features,2)
        out=child(torch.randn(2,3,32,32));out.sum().backward()
        self.assertEqual(tuple(out.shape),(2,2))
        self.assertLess(info['physical_parameters'],info['dense_parameters'])
        self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in state.items()))

    def test_resnet_stage_dependencies_reduce_together(self):
        model=create_model('resnet18').eval()
        child,info=physical_candidate(model,'resnet18','stage2',.125)
        self.assertEqual(child.layer2[0].conv2.out_channels,112)
        self.assertEqual(child.layer2[0].downsample[0].out_channels,112)
        self.assertEqual(child.layer3[0].conv1.in_channels,112)
        out=child(torch.randn(2,3,32,32));out.sum().backward()
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(info['physical_parameters'],info['dense_parameters'])


if __name__=='__main__':unittest.main()
