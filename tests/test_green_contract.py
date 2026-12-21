"""Fast domain and architecture regressions; physical checks live in tools/."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data.green_pairs import GreenPairs
from model.green_pipeline import GreenPipeline
from model.deblur import FullAnchoredDeblur
from experiment.green import load_weights


class GreenContractTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_legacy_channels_preserved(self):
        old=FullAnchoredDeblur(width=16,deep_blocks=1)
        green=GreenPipeline(width=16,deep_blocks=1,predictor_width=4)
        self.assertEqual((old.intro.in_channels,old.ending.out_channels),(4,3))
        self.assertEqual((green.deblur.intro.in_channels,green.deblur.ending.out_channels),(2,1))
        with self.assertRaisesRegex(ValueError,"legacy"):
            load_weights(green,{"architecture":"fhd-v5-full-anchored-v1"})

    def test_isp_pairs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"d0"; d.mkdir()
            (d/"provenance.json").write_text(json.dumps(dict(domain="linear_rgb16_g")))
            with self.assertRaisesRegex(ValueError,"Incompatible Green"):
                GreenPairs(tmp,["d0"],"example")

    def test_crop_origin_and_backward(self):
        model=GreenPipeline(width=16,deep_blocks=1,predictor_width=4)
        image=torch.full((1,1,16,16),1000.)
        with self.assertRaisesRegex(ValueError,"origin"):
            model.restore(image)
        with self.assertRaisesRegex(ValueError,"8-pixel"):
            model.restore(image,origin=(2,4))
        result=model.restore(image,origin=(6,8))
        self.assertEqual(result.shape,image.shape)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(model.deblur.intro.weight.grad).all())
        self.assertEqual(model.condition.shape,(1,1,156,208))


if __name__=="__main__":
    unittest.main()
