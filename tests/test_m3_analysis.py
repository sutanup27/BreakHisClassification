import unittest
import torch
from torch import nn
from tools.m3_analysis import group_values,damage,summarize,correlation
from tools.run_m3 import mask_hook


class M3Tests(unittest.TestCase):
    def test_equal_magnification_prevents_image_count_domination(self):
        rows=[dict(group_id='a',label='malignant',magnification='40X') for _ in range(9)]
        rows.append(dict(group_id='a',label='malignant',magnification='100X'))
        result=group_values(rows,[[.1,.9]]*9+[[.9,.1]])['a']
        self.assertAlmostEqual(result['malignant_probability'],.5)
        self.assertFalse(result['correct'])

    def test_signed_damage_and_group_flips(self):
        rows=[dict(group_id='a',label='malignant',magnification='40X'),
              dict(group_id='b',label='benign',magnification='40X')]
        before=group_values(rows,[[.1,.9],[.6,.4]])
        after=group_values(rows,[[.7,.3],[.9,.1]])
        changes=damage(before,after)
        self.assertGreater(changes['a']['loss_delta'],0)
        self.assertLess(changes['b']['loss_delta'],0)
        self.assertTrue(changes['a']['correct_to_incorrect'])
        summary=summarize(changes)
        self.assertEqual(summary['malignant']['tail_groups'],1)
        self.assertEqual(summary['malignant']['correct_to_incorrect'],1)

    def test_invalid_probabilities_and_alignment_rejected(self):
        rows=[dict(group_id='a',label='malignant',magnification='40X')]
        for values in ([],[[.2,.2]],[[float('nan'),.5]]):
            with self.assertRaises(ValueError):group_values(rows,values)

    def test_mask_changes_only_selected_coordinates_and_restores(self):
        module=nn.Identity();x=torch.ones(2,4,3,3,requires_grad=True)
        original=x.detach().clone()
        handle=mask_hook(module,[1,3]);out=module(x)
        self.assertEqual(out[:,1].sum().item(),0)
        self.assertEqual(out[:,0].sum().item(),18)
        self.assertTrue(torch.equal(x.detach(),original))
        out.sum().backward()
        self.assertEqual(x.grad[:,1].sum().item(),0)
        handle.remove();self.assertTrue(torch.equal(module(x),x))

    def test_correlation_reports_undefined_constant_scores(self):
        self.assertIsNone(correlation([1,1,1],[1,2,3]))
        self.assertAlmostEqual(correlation([1,2,3],[3,2,1]),-1)

    def test_group_summary_does_not_weight_large_groups_more(self):
        def item(target,images,delta):
            return dict(target=target,images=images,loss_delta=delta,
                        malignant_probability_delta=0,margin_delta=0,
                        correct_to_incorrect=False,incorrect_to_correct=False)
        summary=summarize({'a':item(1,1000,0),'b':item(1,1,2),'c':item(0,1,0)})
        self.assertEqual(summary['malignant']['mean_loss_delta'],1)
        self.assertEqual(summary['malignant']['tail_mean_loss_delta'],2)

    def test_group_damage_refuses_changed_support(self):
        row=dict(group_id='a',label='malignant',magnification='40X')
        before=group_values([row],[[.1,.9]])
        after=group_values([row,row],[[.1,.9],[.1,.9]])
        with self.assertRaisesRegex(ValueError,'support'):damage(before,after)


if __name__=='__main__':unittest.main()
