"""Regression for decoder phase shifts caused by 4-pixel training origins."""
import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.deblur import FilteredPixelShuffle, FullAnchoredDeblur
from model.coordinates import PSFGeometry
from model.green_pipeline import GreenPipeline
from data.layout import ImageLayout


class AlignmentTests(unittest.TestCase):
    def test_filtered_shuffle_preserves_flat_features_even_at_the_border(self):
        gains = torch.tensor([1., -5., 13., 3.], requires_grad=True)
        for h, w in ((1, 1), (5, 7)):
            with self.subTest(shape=(h, w)):
                x = gains.view(1, 4, 1, 1).expand(1, 4, h, w)
                result = FilteredPixelShuffle(2)(x)
                expected = gains.mean().expand(1, 1, h * 2, w * 2)
                torch.testing.assert_close(result, expected)
                grad, = torch.autograd.grad(result.mean(), gains)
                torch.testing.assert_close(grad, torch.full_like(gains, 0.25))

    def test_green_restorer_preserves_spatially_constant_input(self):
        torch.set_num_threads(2)
        torch.manual_seed(1)
        model = GreenPipeline(width=16, deep_blocks=1, predictor_width=4)
        image = torch.ones(1, 1, 16, 24)
        with torch.no_grad():
            output = model.deblur(image, model.condition, origins=torch.tensor([[8, 8]]))
        torch.testing.assert_close(output, output.mean().expand_as(output), atol=2e-6, rtol=0)

    def test_three_stage_phase_interior(self):
        torch.set_num_threads(2)
        torch.manual_seed(1)
        geometry=PSFGeometry(image_size=(256,256),field_size=(256,256),
            grid_size=(12,16),cell_size=13,method='green_measured')
        model=FullAnchoredDeblur(width=16,deep_blocks=1,geometry=geometry,image_channels=1).eval()
        full=torch.rand(1,1,256,256)
        condition=torch.rand(1,1,156,208)
        # At initialization beta/gamma=0 removes global attention effects,
        # isolating the three stride/shuffle stages from boundary/context effects.
        with torch.no_grad():
            reference=model(full,condition)
            for offset in (64,68):
                output=model(full[...,offset:offset+128,offset:offset+128],condition,
                             origins=torch.tensor([[offset,offset]]))
                delta=(output-reference[...,offset:offset+128,offset:offset+128])[...,32:-32,32:-32]
                if offset==64:
                    self.assertLess(float(delta.abs().max()),1e-6)
                else:
                    self.assertGreater(float(delta.square().mean().sqrt()),1e-3)

    def test_sampler_bounds_align_physical_crop_to_canvas(self):
        layout=ImageLayout((540,960))
        alignment=GreenPipeline.crop_alignment
        self.assertEqual(alignment,8)
        for axis,(lo,hi) in enumerate(layout.crop_bounds(128,alignment=alignment)):
            for index in range(lo,hi+1):
                physical=index*alignment-layout.offset_yx[axis]
                self.assertGreaterEqual(physical,0)
                self.assertLessEqual(physical+128,layout.image_size[axis])
                self.assertEqual((physical+layout.offset_yx[axis])%8,0)


if __name__=='__main__':
    unittest.main()
