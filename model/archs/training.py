"""Training-only memory and boundary options, separate from network topology."""

import types

import torch
from torch.utils import checkpoint

from model.archs import blocks


def set_padding(model, mode):
    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d) and any(module.padding):
            module.padding_mode = mode
            count += 1
    return count


def enable_activation_checkpointing(model):
    def visit(module):
        if isinstance(
            module, (blocks.ConvBlock, blocks.KernelAttention, blocks.NAFBlock)
        ):
            if getattr(module, "_checkpoint_enabled", False):
                return
            original = module.forward

            def forward(self, *args, **kwargs):
                if self.training and torch.is_grad_enabled():
                    return checkpoint.checkpoint(
                        original, *args, use_reentrant=False, **kwargs
                    )
                return original(*args, **kwargs)

            module.forward = types.MethodType(forward, module)
            module._checkpoint_enabled = True
        else:
            for child in module.children():
                visit(child)

    visit(model)
