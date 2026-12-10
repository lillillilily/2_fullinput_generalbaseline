"""Small real-network tests: contracts, PSF ordering, gradients and padding."""

import dataclasses
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from data.layout import ImageLayout
from diff_capture.geometry import PSFGeometry
from model.deblur import FullAnchoredDeblur
from model.inference import _prepare
from model.pipeline import ReconstructionPipeline

torch.set_num_threads(1)


@pytest.fixture
def case():
    torch.manual_seed(7)
    geometry = PSFGeometry(
        image_size=(16, 24), grid_size=(2, 2), method="zemax"
    )
    net = FullAnchoredDeblur(
        width=16, deep_blocks=1, geometry=geometry, alpha_init=0.1
    )
    # Nonzero NAF gates ensure PSF-order checks exercise KAM, not its initial bypass.
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.endswith(("beta", "gamma")):
                p.fill_(0.1)
    return net, torch.rand(2, 3, 16, 24), torch.rand(2, 625, 2, 2)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_shapes_backward_and_skips(case, n):
    net, full, kernel = case
    captures = torch.rand(2, n, 3, 16, 24, requires_grad=True)
    masks = torch.rand(2, n, 1, 16, 24, requires_grad=True)
    shapes = []
    handles = [
        up.register_forward_hook(lambda m, a, o: shapes.append(tuple(o.shape)))
        for up in net.ups
    ]
    output = net(full, kernel, captures, masks)
    assert output.shape == full.shape
    assert shapes == [(2, 64, 4, 6), (2, 32, 8, 12), (2, 16, 16, 24)]
    output.square().mean().backward()
    assert net.intro.weight.grad.abs().sum() > 0
    if n:
        assert captures.grad.abs().sum() > 0
        assert masks.grad.abs().sum() > 0
        assert net.alpha.grad.abs().sum() > 0
        assert all(
            f.pointwise.weight.grad.abs().sum() > 0 for f in net.fusion_blocks
        )
    for handle in handles:
        handle.remove()


def test_zero_alpha_empty_and_permutation(case):
    net, full, kernel = case
    net.eval()
    captures = torch.rand(2, 3, 3, 16, 24)
    # Overlapping, non-complementary and all-ones observations.
    masks = torch.rand(2, 3, 1, 16, 24)
    masks[:, 0] = 1
    with torch.no_grad():
        expected = net(full, kernel, captures, masks)
        order = [2, 0, 1]
        torch.testing.assert_close(
            expected, net(full, kernel, captures[:, order], masks[:, order])
        )
        net.alpha.zero_()
        baseline = net(full, kernel)
        torch.testing.assert_close(baseline, net(full, kernel, captures, masks))
        torch.testing.assert_close(
            baseline, net(full, kernel, captures[:, :0], masks[:, :0])
        )


def test_batch_psf_order_and_prepared(case):
    net, full, kernel = case
    net.eval()
    captures = torch.rand(2, 2, 3, 16, 24)
    masks = torch.rand(2, 2, 1, 16, 24)
    with torch.no_grad():
        output = net(full, kernel, captures, masks)
        individual = torch.cat(
            [
                net(
                    full[i : i + 1],
                    kernel[i : i + 1],
                    captures[i : i + 1],
                    masks[i : i + 1],
                )
                for i in range(2)
            ]
        )
        torch.testing.assert_close(output, individual, atol=2e-6, rtol=2e-5)
        assert not torch.allclose(
            output,
            net(full, kernel.flip(0), captures, masks),
            atol=1e-7,
            rtol=1e-7,
        )
        prepared = _prepare(
            net,
            kernel,
            (16, 24),
            torch.float32,
            [e.kernel_attention for e in net.encoders[:3]],
        )
        torch.testing.assert_close(
            output, net(full, kernel, captures, masks, prepared_psf=prepared)
        )


def test_geometry_and_contract_failures(case):
    net, full, kernel = case
    with pytest.raises(ValueError, match="together"):
        net(full, kernel, captures=torch.rand(2, 1, 3, 16, 24))
    with pytest.raises(ValueError, match="mask shape"):
        net(
            full,
            kernel,
            torch.rand(2, 1, 3, 16, 24),
            torch.rand(2, 1, 1, 8, 24),
        )
    with pytest.raises(ValueError, match="PSF shape"):
        net(full, kernel[:, :, :1])
    with pytest.raises(ValueError, match="origins"):
        net(full[:, :, :8, :8], kernel)
    with pytest.raises(ValueError, match="1/4"):
        net(full[:, :, :8, :8], kernel, origins=torch.tensor([[1, 0], [1, 0]]))
    assert net(
        full[:, :, :8, :8], kernel, origins=torch.tensor([[4, 4], [4, 4]])
    ).shape == (2, 3, 8, 8)


def test_padding_empty_and_qfhd_coordinates(case):
    net, _, kernel = case
    layout = ImageLayout((14, 22))
    net.geometry = dataclasses.replace(
        net.geometry, field_size=layout.image_size, offset_yx=layout.offset_yx
    )
    net.psf.geometry = net.geometry
    pipeline = ReconstructionPipeline.__new__(ReconstructionPipeline)
    pipeline.layout, pipeline.deblur = layout, net.eval()
    pipeline.device, pipeline.amp = torch.device("cpu"), None
    pipeline.zero = torch.zeros(1, 2, dtype=torch.long)
    full = torch.rand(2, 3, 14, 22)
    with torch.no_grad():
        expected = net(layout.pad(full), kernel)
        output = pipeline.restore_full_frame(full, kernel)
        torch.testing.assert_close(output, layout.unpad(expected))
        torch.testing.assert_close(
            output,
            pipeline.restore_full_frame(
                full,
                kernel,
                torch.empty(2, 0, 3, 14, 22),
                torch.empty(2, 0, 1, 14, 22),
            ),
        )
    qfhd = ImageLayout((540, 960))
    assert qfhd.canvas_size == (544, 960)
    assert qfhd.offset_yx == (2, 0)
    image = torch.rand(1, 3, 540, 960)
    torch.testing.assert_close(qfhd.unpad(qfhd.pad(image)), image)


@pytest.mark.parametrize("n", [0, 2])
def test_pipeline_training_and_cached_inference(n):
    from diff_capture.psf import PSFBank
    from model.inference import FixedPSFInference
    from trainer_fusion_v3 import Trainer

    geometry = PSFGeometry(
        image_size=(16, 24), grid_size=(2, 2), method="zemax"
    )
    kernels = torch.zeros(1, 2, 2, 25, 25)
    kernels[..., 12, 12] = 1
    bank = PSFBank(geometry, (1,), kernels, torch.rand(1, 625, 2, 2), [])
    config = SimpleNamespace(
        layout=ImageLayout((16, 24)),
        psf_format="float32_tiff",
        psf_coordinate_mapping="native",
        deblur_precision="float32",
        predictor_width=16,
        deblur_width=16,
        deblur_blocks=1,
        capture_count=n,
        alpha_init=0.01,
        crop_size=8,
        loss_weight=1.0,
        grad_clip=1.0,
    )
    pipe = ReconstructionPipeline(bank, "cpu", config)
    gray = torch.rand(1, 1, 16, 24)
    from data.imaging import gray_to_ycbcr

    runner = Trainer.__new__(Trainer)
    runner.pipeline, runner.config = pipe, config
    runner.optimizer = torch.optim.AdamW(
        [
            dict(
                name="shared_encoder",
                params=pipe.predictor.shared_encoder.parameters(),
            ),
            dict(
                name="pattern_head",
                params=pipe.predictor.pattern_head.parameters(),
            ),
            dict(name="deblur", params=pipe.deblur.parameters()),
        ],
        lr=1e-4,
    )
    runner.scheduler = torch.optim.lr_scheduler.StepLR(runner.optimizer, 1)
    runner.updates, runner.writer = 0, None
    runner.sample = lambda filename, device: (gray, gray_to_ycbcr(gray)[:, :1])
    result = runner.train_step(
        [dict(filename="synthetic", psf_number=1, origin=(4, 4))]
    )
    assert result["deblur_grad_norm"] > 0
    assert (result["mask_logit_grad_max"] > 0) == (n > 0)
    pipe.eval()
    session = FixedPSFInference(pipe, 1)
    with torch.no_grad():
        preview = pipe.capture.make_preview(gray, torch.tensor([0]))
        prediction = session.predict_pattern(preview)
        context = torch.nn.functional.pad(gray, (12,) * 4, mode="reflect")
        expected = pipe.reconstruct(
            context,
            pipe.zero,
            torch.tensor([0]),
            prediction.mask,
            session._condition,
        )
        torch.testing.assert_close(
            session.simulate_reconstruction(context, prediction), expected
        )


def test_zero_alpha_gradient_gate(case):
    net, full, kernel = case
    with torch.no_grad():
        net.alpha.zero_()
    captures = torch.rand(2, 1, 3, 16, 24, requires_grad=True)
    masks = torch.ones(2, 1, 1, 16, 24)
    net(full, kernel, captures, masks).square().mean().backward()
    assert net.alpha.grad.abs().sum() > 0
    assert captures.grad.abs().sum() == 0
    assert all(
        f.pointwise.weight.grad.abs().sum() == 0 for f in net.fusion_blocks
    )


def test_checkpoint_architecture_guard():
    import checkpoint

    with pytest.raises(ValueError, match="Legacy checkpoint"):
        checkpoint.load_weights(None, {"config": {}})


def test_all_yaml_defaults_are_full_only():
    import option

    for path in (pathlib.Path(__file__).resolve().parents[1] / "configs").glob(
        "*.yml"
    ):
        config = option.load_config(path)
        assert config.capture_count == 0
        assert config.alpha_init == 0
        assert config.record()["restoration_architecture"] == "full_anchored_v1"
