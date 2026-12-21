from torch.utils.checkpoint import checkpoint
import torch
from sr_tta.methods.baselines import GuardedBN


def checkpoint_unet(model):
    """Recompute one native block at a time without repeating robust BN updates."""

    def wrap(block):
        forward = block.forward
        robust = [
            layer
            for layer in block.modules()
            if isinstance(layer, GuardedBN) and layer.mode == "robust"
        ]

        def run(*args):
            if not torch.is_grad_enabled():
                return forward(*args)
            tracked = [layer for layer in robust if layer.collect]
            before = [(layer.running_mean.clone(), layer.running_var.clone()) for layer in tracked]
            initial = True

            def call(*inputs):
                nonlocal initial
                if initial:
                    initial = False
                    return forward(*inputs)
                after = [(layer.running_mean, layer.running_var) for layer in tracked]
                for layer, (mean, variance) in zip(tracked, before):
                    layer.running_mean, layer.running_var = mean.clone(), variance.clone()
                try:
                    return forward(*inputs)
                finally:
                    for layer, (mean, variance) in zip(tracked, after):
                        layer.running_mean, layer.running_var = mean, variance

            return checkpoint(call, *args, use_reentrant=False, preserve_rng_state=False)

        block.forward = run

    for name in ("inc", "down1", "down2", "down3", "down4", "up1", "up2", "up3", "up4"):
        wrap(getattr(model.model, name))
