"""Check Full routing and required inputs without rendering a sensor frame."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock
import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model.green_pipeline import GreenPipeline
from data.green_pairs import GreenPairs
from diff_capture.green import SHAPE


class StubCapture(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls=[]

    def forward(self,codes,mask=None):
        self.calls.append(None if mask is None else mask.detach().clone())
        result=codes*2 if mask is None else codes*mask
        return result,torch.ones_like(result,dtype=torch.bool)


class RampPredictor(nn.Module):
    def forward(self,preview,condition):
        return torch.arange(preview.shape[-1],device=preview.device)[None,None,None,:].float().expand_as(preview)


class InputModeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.model=GreenPipeline(width=16,deep_blocks=1,predictor_width=4)
        self.model.simulator=StubCapture()
        self.model.predictor=RampPredictor()
        self.model.restore=Mock(side_effect=lambda full,*args,**kw:full)
        self.panel=torch.full((1,1,*SHAPE),192.)

    def test_real_keeps_measured_full_and_only_simulates_pair(self):
        measured=torch.full_like(self.panel,1234.)
        result,mask,_=self.model(self.panel,input_mode="real",real_full=measured)
        self.assertTrue(torch.equal(result,measured))
        self.assertEqual(len(self.model.simulator.calls),2)
        self.assertTrue(torch.equal(sum(self.model.simulator.calls),torch.ones_like(mask)))
        self.assertEqual(float(mask.mean()),.5)

    def test_full_mean_uses_physical_frame_before_edge_crop(self):
        self.model.restoration_norm="full_mean"
        full=torch.full_like(self.panel,100.)
        full[...,:16,:16]=500.
        _,_,_,scale=self.model(self.panel,input_mode="real",real_full=full,
                               crop=(0,0,16,16),return_scale=True)
        torch.testing.assert_close(scale.squeeze(),full.mean())
        torch.testing.assert_close(self.model.restore.call_args.kwargs["scale"],scale)
        _,_,_,scale=self.model(self.panel,input_mode="sim",crop=(0,0,16,16),return_scale=True)
        self.assertEqual(scale.item(),384.)

    def test_common_gain_preserves_mask_and_scales_output_per_sample(self):
        model=GreenPipeline(width=16,deep_blocks=1,predictor_width=4,restoration_norm="full_mean")
        full=torch.rand(2,1,32,32)*1000
        pair=torch.rand(2,2,1,32,32,requires_grad=True)
        masks=(pair.detach()>.5).float()
        scale=torch.tensor([500.,800.]).view(2,1,1,1)
        gain=torch.tensor([2.,.5]).view(2,1,1,1)
        a=model.restore(full,pair,masks,origin=(6,8),scale=scale)
        b=model.restore(full*gain,pair*gain[:,None],masks,origin=(6,8),scale=scale*gain)
        torch.testing.assert_close(b,a*gain)
        a.mean().backward()
        self.assertTrue(torch.isfinite(pair.grad).all() and pair.grad.abs().sum()>0)
        with self.assertRaisesRegex(ValueError,"full-frame scale"):
            model.restore(full,origin=(6,8))
        self.assertEqual(model.restoration_scale(torch.zeros_like(self.panel)).item(),1.)

    def test_sim_has_no_real_input_and_renders_full_plus_pair(self):
        result,_,_=self.model(self.panel,input_mode="sim")
        self.assertTrue(torch.equal(result,self.panel*2))
        self.assertEqual(len(self.model.simulator.calls),3)
        self.assertIsNone(self.model.simulator.calls[0])

    def test_boundary_crops_cover_the_frame_on_the_same_stride_grid(self):
        measured = torch.arange(self.panel.numel(), dtype=torch.float32).reshape_as(self.panel)
        layout = self.model.layout
        for size in (8, 128, 536):
            for at_end in (False, True):
                with self.subTest(size=size, at_end=at_end):
                    rng = Mock()
                    rng.randrange.side_effect = lambda n: n-1 if at_end else 0
                    y, x = layout.sample_frame_origin(size, rng)
                    expected_origin = (SHAPE[0]-size, SHAPE[1]-size) if at_end else (0, 0)
                    self.assertEqual((y, x), expected_origin)
                    out, _, valid = self.model(self.panel, input_mode="real", real_full=measured,
                                               crop=(y, x, size, size))
                    self.assertTrue(torch.equal(out, measured[..., y:y+size, x:x+size]))
                    self.assertEqual(valid.shape, out.shape)
                    oy, ox = self.model.restore.call_args.kwargs["origin"]
                    self.assertEqual(((oy+layout.offset_yx[0]) % 8, (ox+layout.offset_yx[1]) % 8), (0, 0))

    def test_missing_or_extra_real_input_rejected_before_capture(self):
        with self.assertRaisesRegex(ValueError,"real input requires"):
            self.model(self.panel,input_mode="real")
        with self.assertRaisesRegex(ValueError,"panel codes only"):
            self.model(self.panel,input_mode="sim",real_full=self.panel)
        with self.assertRaisesRegex(ValueError,"0/G192"):
            self.model(self.panel-1,input_mode="sim",binary_surrogate=True)
        self.assertEqual(self.model.simulator.calls,[])

    def test_sim_training_loader_does_not_require_real_full_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"d0";d.mkdir()
            path=d/"gt.DAT";np.ones(SHAPE,dtype='<f4').tofile(path)
            meta=dict(domain="sensor_green_dn",shape=list(SHAPE),dtype="<f4",runtime_sha256="test",
                files_sha256={"gt.DAT":hashlib.sha256(path.read_bytes()).hexdigest()})
            (d/'provenance.json').write_text(json.dumps(meta))
            pairs=GreenPairs(tmp,['d0'],'test',include_full=False)
            full,gt=pairs.sample('d0','cpu')
            self.assertIsNone(full)
            self.assertEqual(gt.shape,(1,1,*SHAPE))


if __name__=="__main__":
    unittest.main()
