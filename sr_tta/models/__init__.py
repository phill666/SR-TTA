import torch
from torch.nn import functional as F
from .ddrnet import DualResNet, BasicBlock
from .pidnet import PIDNet
from .stdc import STDCSeg
from .unet import UNet


class PIDNetS(PIDNet):
    def forward(self, x):
        return F.interpolate(
            super().forward(x), size=x.shape[-2:], mode="bilinear", align_corners=False
        )


def ddrnet23slim():
    return DualResNet(
        BasicBlock, [2, 2, 2, 2], num_classes=2, planes=32, spp_planes=128, head_planes=64
    )


MODELS = {"ddrnet23slim": ddrnet23slim, "pidnet_s": PIDNetS, "stdcseg": STDCSeg, "unet": UNet}


def main_logits(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def load_model(name, path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = state.get("model", state.get("state_dict", state))
    model = MODELS[name]()
    auxiliary = {
        "ddrnet23slim": ("seghead_extra.",),
        "pidnet_s": ("seghead_p.",),
        "stdcseg": ("conv_out16.", "conv_out32."),
        "unet": (),
    }
    model.load_state_dict(
        {k: v for k, v in weights.items() if not k.startswith(auxiliary[name])}, strict=True
    )
    return model.to(device).eval()
