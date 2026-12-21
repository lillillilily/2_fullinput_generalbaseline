"""Reference-gradient checks for optimized operators used by Green training."""
import sys
import unittest
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diff_capture.core.torch_model import _Splat
from model.archs.psf_features import Stride2Downsample, _PSFField, _sample_field


class NumericsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_splat_adjoint_with_overlapping_and_clipped_patches(self):
        weights=torch.randn(2,3,dtype=torch.double,requires_grad=True)
        responses=torch.randn(3,3,3,dtype=torch.double)
        anchors=torch.tensor([[0,0],[1,1],[2,1]])
        self.assertTrue(torch.autograd.gradcheck(
            lambda w:_Splat.apply(w,responses,anchors,1,(0,0,4,3),2),
            (weights,),eps=1e-6,atol=1e-6,rtol=1e-4))

    def test_stride_downsample_matches_convolution_and_backward(self):
        model=Stride2Downsample(3,5).double()
        x=torch.randn(2,3,12,16,dtype=torch.double,requires_grad=True)
        actual=model(x)
        reference=F.conv2d(x,model.weight,model.bias,stride=2)
        torch.testing.assert_close(actual,reference)
        upstream=torch.randn_like(actual)
        args=(x,model.weight,model.bias)
        for a,b in zip(torch.autograd.grad(actual,args,upstream),
                       torch.autograd.grad(reference,args,upstream)):
            torch.testing.assert_close(a,b)

    def test_psf_separable_adjoint_matches_native_gather(self):
        nodes=torch.randn(2,3,4,5,dtype=torch.double,requires_grad=True)
        iy=torch.tensor([[0,1,1,2],[0,0,2,2]])
        ix=torch.tensor([[0,1,2,3,3],[0,0,1,2,3]])
        fy=torch.rand(2,4,dtype=torch.double)
        fx=torch.rand(2,5,dtype=torch.double)
        actual=_PSFField.apply(nodes,iy,ix,fy,fx)
        reference=_sample_field(nodes,iy,ix,fy,fx)
        torch.testing.assert_close(actual,reference)
        upstream=torch.randn_like(actual)
        a,=torch.autograd.grad(actual,nodes,upstream)
        b,=torch.autograd.grad(reference,nodes,upstream)
        torch.testing.assert_close(a,b)


if __name__=='__main__':
    unittest.main()
