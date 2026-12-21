import unittest
from pathlib import Path
import yaml
import torch
from data.layout import ImageLayout
from model.archs.mask import binary_mask


class MaskTests(unittest.TestCase):
    def test_baseline_profiles_use_soft_topk(self):
        configs = Path(__file__).resolve().parents[1] / 'configs'
        for split in ('train', 'test'):
            for mode in ('real', 'sim'):
                profile = yaml.safe_load((configs / split / f'{mode}_full_mean.yml').read_text())
                self.assertEqual(profile['mask_backward'], 'soft_topk')

    def test_exact_half_shift_invariance_and_gradient(self):
        x=torch.linspace(-.2,.3,128,dtype=torch.float64).reshape(2,1,8,8).requires_grad_()
        hard,soft=binary_mask(x,backward='soft_topk')
        self.assertTrue(torch.equal(hard,binary_mask(x)[0]))
        self.assertTrue(torch.equal(hard,binary_mask(x+1,backward='soft_topk')[0]))
        torch.testing.assert_close(soft.flatten(1).mean(1),x.new_full((2,),.5),atol=1e-6,rtol=0)
        w=torch.cos(torch.arange(128,dtype=x.dtype)).reshape_as(x)
        grad,=torch.autograd.grad(hard,x,w)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.norm()),0.)
        self.assertLess(float(grad.flatten(1).sum(1).abs().max()),1e-9)

    def test_flat_ties_do_not_concentrate_gradient(self):
        x=torch.zeros(1,1,32,32,requires_grad=True)
        h,s=binary_mask(x,backward='soft_topk')
        self.assertEqual(h.sum().item(),512)
        h[:,:,:16].sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        energy=x.grad.flatten().double().square()
        self.assertLess(float(energy.topk(2).values.sum()/energy.sum()),.01)

    def test_expected_weight_per_pixel_is_uniform(self):
        layout=ImageLayout((540,960))
        for size in (8,128,536):
            axes,weight=layout.balanced_sampler(size,'cpu')
            prob=[]
            for length,(positions,probs) in zip(layout.image_size,axes):
                self.assertAlmostEqual(sum(probs),1)
                p=torch.zeros(length,dtype=torch.double)
                for pos,q in zip(positions,probs):
                    p[pos:pos+size]+=q
                prob.append(p)
            expected=weight*torch.outer(*prob)/size**2
            torch.testing.assert_close(expected,torch.full_like(expected,1/(540*960)),rtol=1e-6,atol=0)
