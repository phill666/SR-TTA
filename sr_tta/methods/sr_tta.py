"""Frozen-statistics equivariant self-distillation for online PV segmentation."""

import math
from collections import deque
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from sr_tta.models import main_logits

MAIN_HEADS = {
    "ddrnet23slim": "final_layer.conv2",
    "pidnet_s": "final_layer.conv2",
    "stdcseg": "conv_out.conv_out",
    "unet": "model.outc.conv",
}


def main_head_bias(model, backbone):
    head = model.get_submodule(MAIN_HEADS[backbone])
    if not isinstance(head, nn.Conv2d) or head.kernel_size != (1, 1) or head.out_channels != 2:
        raise ValueError(f"Expected the deployed two-class 1x1 main head for {backbone}")
    # STDC's frozen checkpoint has no bias. A zero initial value is equivalent.
    if head.bias is None:
        head.bias = nn.Parameter(head.weight.new_zeros(2))
    return head.bias


def foreground_quantile(probabilities, fraction=0.99):
    flat = probabilities.flatten(1).contiguous()
    index = (flat.shape[1] - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    low = torch.kthvalue(flat, lo + 1, dim=1).values
    if lo == hi:
        return low
    high = torch.kthvalue(flat, hi + 1, dim=1).values
    return low.lerp(high, index - lo)


@dataclass(frozen=True)
class SRTTAConfig:
    lr: float = 0.0003
    kappa_hi: float = 2.0
    kappa_lo: float = 0.65
    tau_act: float = 0.25
    tau_damp: float = 0.08
    T: float = 0.7
    beta_u: float = 4.0
    lambda_dice: float = 0.5
    alpha_anch: float = 0.1
    rho: float = 0.01
    m_ema: float = 0.995
    lambda_hi: float = 2048.0
    lambda_lo: float = 2048.0
    warmup_images: int = 320
    W: int = 16
    optimizer: str = "Adam"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0

    def __post_init__(self):
        if self.optimizer != "Adam" or self.W != 16 or self.warmup_images < 1:
            raise ValueError("Expected Adam, W=16 and positive warm-up length")


VIEWS = (
    (lambda x: x, lambda x: x),
    (lambda x: x.flip(-1), lambda x: x.flip(-1)),
    (lambda x: x.flip(-2), lambda x: x.flip(-2)),
    (lambda x: x.rot90(1, (-2, -1)), lambda x: x.rot90(-1, (-2, -1))),
)


def fg_logits(model, images):
    logits = main_logits(model(images))
    if logits.dtype != torch.float32 or logits.shape != (len(images), 2, 512, 512):
        raise ValueError(f"Unexpected segmentation head {logits.shape}, {logits.dtype}")
    return logits[:, 1] - logits[:, 0]


@torch.no_grad()
def consensus(model, images, views=4, uncertainty=False):
    if views not in (2, 4):
        raise ValueError("Choose two or four views")
    total = squares = None
    pair = None
    for index, (transform, inverse) in enumerate(VIEWS[:views]):
        aligned = inverse(fg_logits(model, transform(images)).sigmoid())
        if index == 0:
            total = aligned.clone()
            if uncertainty:
                squares = aligned.square()
        else:
            total.add_(aligned)
            if uncertainty:
                squares.addcmul_(aligned, aligned)
        if index == 1 and views == 4 and not uncertainty:
            pair = total * 0.5
    mean = total.div_(views)
    if uncertainty:
        return mean, (squares.div_(views) - mean.square()).clamp_min_(0).sqrt_()
    return mean, pair


class SRTTA:

    def __init__(self, model, backbone, config=SRTTAConfig(), *, batch_size=None):
        self.config = config
        self.budget_window = config.W
        self.warmup_images = config.warmup_images
        # Bind the nominal stream batch once. A short final batch of a B=16
        # stream still uses the full-size stream settings.
        self.batch_size = batch_size
        self.warmup_batches_seen = 0
        self.history = None
        self.budget_context = None
        self.model = model.eval().requires_grad_(False)
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.requires_grad_(True)
        main_head_bias(model, backbone).requires_grad_(True)
        names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        self.params = [model.get_parameter(name) for name in names]
        self.source = [parameter.detach().clone() for parameter in self.params]
        self.teacher = deepcopy(model).eval().requires_grad_(False)
        self.teacher_params = [self.teacher.get_parameter(name) for name in names]
        self.optimizer = torch.optim.Adam(
            self.params, lr=config.lr, weight_decay=config.weight_decay
        )
        self.batch = self.updates = self.skips = self.damping = self.high = self.active_tiles = 0
        self.prior_sum = 0.0
        self.prior_pixels = 0
        self.last_event = {}

    @property
    def prior(self):
        return self.prior_sum / self.prior_pixels if self.prior_pixels else None

    @torch.enable_grad()
    def update(self, images, target, weight, initial, active, damped):
        cfg = self.config
        logits = fg_logits(self.model, images)
        student = logits.sigmoid()
        mean = (student.sum() + initial[~active].sum()) / initial.numel()
        scale = 1.0
        if self.budget_context is not None:
            past_sum, past_size, size = self.budget_context
            mean = (past_sum + size * mean) / (past_size + size)
            scale = size / self.budget_window
        hi = F.relu(mean - cfg.kappa_hi * self.prior)
        lo = F.relu(cfg.kappa_lo * self.prior - mean)
        loss = cfg.lambda_hi * hi.square() + cfg.lambda_lo * lo.square()
        loss = loss + cfg.alpha_anch * sum(
            (p - s).square().sum() for p, s in zip(self.params, self.source)
        )
        if not damped:
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            dice = 1 - (2 * (weight * student * target).sum() + 1e-6) / (
                (weight * (student + target)).sum() + 1e-6
            )
            loss = loss + (weight * bce).mean() + cfg.lambda_dice * dice
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm, error_if_nonfinite=True)
        if self.budget_context is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = cfg.lr * scale
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, s, teacher in zip(self.params, self.source, self.teacher_params):
                p.lerp_(s, cfg.rho if self.budget_context is None else cfg.rho * scale)
                teacher.lerp_(p, 1.0 - cfg.m_ema)
        self.updates += 1

    @torch.no_grad()
    def predict_probs(self, images):
        self.batch += 1
        cfg = self.config
        if self.batch_size is None:
            self.batch_size = len(images)
        initial = fg_logits(self.model, images).sigmoid()
        mean = initial.mean().item()
        if self.batch_size < self.budget_window:
            if self.history is None:
                self.history = deque(maxlen=self.budget_window - self.batch_size)
            past_sum = torch.stack(tuple(self.history)).sum() if self.history else 0.0
            self.budget_context = (past_sum, len(self.history), len(images))
            budget_mean = float((past_sum + len(images) * mean) / (len(self.history) + len(images)))
            self.history.extend(initial.mean(dim=(1, 2)).unbind())
        else:
            budget_mean = mean
        single = initial
        diagnostic = initial
        active_count = 0
        event = "source_warmup"
        pixels_per_image = initial.shape[-2] * initial.shape[-1]
        warmed = self.prior_pixels // pixels_per_image
        warming = warmed < self.warmup_images
        if warming:
            warm = initial[: self.warmup_images - warmed]
            self.prior_sum += warm.sum(dtype=torch.float64).item()
            self.prior_pixels += warm.numel()
            self.warmup_batches_seen += 1
        else:
            self.high += int(budget_mean > cfg.kappa_hi * self.prior)
            active = foreground_quantile(initial) >= cfg.tau_act
            active_count = int(active.sum().item())
            self.active_tiles += active_count
            if active_count:
                selected = images[active]
                teacher, std = consensus(self.teacher, selected, uncertainty=True)
                weight = (-cfg.beta_u * std).exp()
                target = teacher.clamp(1e-6, 1 - 1e-6).logit().div(cfg.T).sigmoid()
                use_sharpening = teacher.flatten(1).amax(1) >= cfg.tau_act
                target = torch.where(use_sharpening[:, None, None], target, teacher)
                damped = mean > cfg.tau_damp
                self.update(selected, target, weight, initial, active, damped)
                self.damping += int(damped)
                event = "damping" if damped else "update"
                single = initial.clone()
                single[active] = fg_logits(self.model, selected).sigmoid()
                diagnostic = initial.clone()
                diagnostic[active] = teacher
            else:
                self.skips += 1
                event = "skip"
        self.last_event = {
            "event": event,
            "active_images": active_count,
            "mean_pfg": mean,
            "prior": self.prior,
        }
        if self.budget_context is not None:
            self.last_event["window_mean_pfg"] = budget_mean
            self.last_event["window_images"] = self.budget_context[1] + len(images)
        return {"SR-TTA": single, "SR-TTA+D4": diagnostic}

    def diagnostics(self):
        warmup = self.warmup_batches_seen
        eligible = max(0, self.batch - warmup)
        return {
            "batches": self.batch,
            "updates": self.updates,
            "prior": self.prior,
            "skips": self.skips,
            "damping": self.damping,
            "high_budget_batches": self.high,
            "active_tiles": self.active_tiles,
            "skip_rate": 100 * self.skips / eligible if eligible else None,
            "ema_scalars": sum(p.numel() for p in self.teacher_params),
        }
