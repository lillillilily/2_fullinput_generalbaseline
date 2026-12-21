"""Checkpoint forward semantics and evaluation failure regressions."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment.green import score, create, ARCHITECTURE, PREVIOUS_ARCHITECTURE
from model.green_pipeline import GreenPipeline
from model.deblur import FilteredPixelShuffle


class EvalTests(unittest.TestCase):
    def test_rejects_silent_normalization_change(self):
        from experiment.green import load_weights
        model=GreenPipeline(width=16,deep_blocks=1,predictor_width=4,restoration_norm="full_mean")
        state=dict(model=model.state_dict(),architecture=ARCHITECTURE,domain="sensor_green_dn")
        with self.assertRaisesRegex(ValueError,"normalization"):
            load_weights(model,state)
        state["config"]={"restoration_norm":"full_mean"}
        load_weights(model,state)

    def setUp(self):
        torch.set_num_threads(2)

    def test_factory_selects_checkpoint_forward_not_just_weight_shapes(self):
        cfg=dict(seed=1,data=dict(root='unused',train=['d0'],validation=[],test=['d5'],train_root='unused'),
                 runtime_sha256='test',input=dict(mode='sim',mask_gradient='continuous',panel_files={}),
                 network=dict(width=16,deep_blocks=1,predictor_width=4))
        with patch('experiment.green.GreenPairs') as pairs:
            old,_=create(cfg,'cpu',architecture=PREVIOUS_ARCHITECTURE)
            self.assertEqual(pairs.call_args.args[1],['d0','d5'])
            new,_=create(cfg,'cpu',architecture=ARCHITECTURE,test_only=True)
            self.assertEqual(pairs.call_args.args[1],['d5'])
        self.assertIs(type(old.deblur.ups[0][1]),torch.nn.PixelShuffle)
        self.assertIs(type(new.deblur.ups[0][1]),FilteredPixelShuffle)
        self.assertEqual(old.deblur.intro.padding_mode,'zeros')
        self.assertEqual(new.deblur.intro.padding_mode,'replicate')
        # Strict state loading alone cannot detect this forward incompatibility.
        new.load_state_dict(old.state_dict(),strict=True)
        x=torch.ones(1,1,32,32)*1000
        with torch.no_grad():
            self.assertFalse(torch.allclose(old.restore(x,origin=(6,8)),new.restore(x,origin=(6,8))))

    def test_metrics_use_valid_float_dn(self):
        prediction=torch.tensor([[[[2.,100.]]]])
        target=torch.zeros_like(prediction)
        valid=torch.tensor([[[[True,False]]]])
        with patch('experiment.green.predict_sample',return_value=(prediction,target,valid)):
            result=score(torch.nn.Identity(),None,['d5'],'cpu')
        self.assertEqual(result['sessions']['d5']['rmse_dn'],2.)
        self.assertEqual(result['sessions']['d5']['bias_dn'],2.)

    def test_invalid_outputs_fail_without_export(self):
        gt=torch.ones(1,1,2,2)
        cases=[(gt*float('nan'),gt,torch.ones_like(gt,dtype=torch.bool)),
               (gt,gt,torch.zeros_like(gt,dtype=torch.bool)),
               (gt[...,:1],gt,torch.ones_like(gt,dtype=torch.bool))]
        for values in cases:
            with self.subTest(values=values),patch('experiment.green.predict_sample',return_value=values):
                with self.assertRaises(ValueError):
                    score(torch.nn.Identity(),None,['d5'],'cpu')


if __name__=='__main__':
    unittest.main()
