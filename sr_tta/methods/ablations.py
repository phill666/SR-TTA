"""Source-anchored BN and image-only sparsity-resilient online adaptation."""

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from sr_tta.models import main_logits
from .baselines import BaseTTAAdapter, probability_entropy
from .sr_tta import main_head_bias, foreground_quantile


@dataclass(frozen=True)
class SABNSchedule:
    mode: str
    eta: float
    decay: float = 0.0
    shallow_fraction: float = 0.0

    def at(self, index, size):
        depth = index / max(size - 1, 1)
        if not 0 <= self.eta <= 1 or self.decay < 0:
            raise ValueError(f"Invalid SA-BN schedule: {self}")
        if self.mode == "uniform":
            return self.eta
        if self.mode == "exp_decay":
            return self.eta * math.exp(-self.decay * depth)
        if self.mode == "shallow_only" and 0 < self.shallow_fraction <= 1:
            return self.eta if index < math.ceil(size * self.shallow_fraction) else 0.0
        raise ValueError(f"Invalid SA-BN schedule: {self}")


class DepthAwareSABN2d(nn.Module):
    def __init__(self, layer, index, size):
        super().__init__()
        if layer.running_mean is None or layer.running_var is None or not layer.affine:
            raise ValueError("SA-BN requires affine BN with frozen running statistics")
        self.depth = index / max(size - 1, 1)
        self.eps = layer.eps
        self.weight, self.bias = layer.weight, layer.bias
        for name, tensor in (
            ("source_mean", layer.running_mean),
            ("source_var", layer.running_var),
            ("source_weight", layer.weight),
            ("source_bias", layer.bias),
        ):
            self.register_buffer(name, tensor.detach().clone())
        self.eta = 0.0

    def forward(self, x):
        # Singleton spatial features always use source statistics. A one-image
        # batch can still estimate moments over multiple spatial positions.
        mean, var = self.source_mean, self.source_var
        eta = self.eta
        if eta and x.shape[-2] * x.shape[-1] > 1:
            with torch.no_grad():
                target_var, target_mean = torch.var_mean(x, dim=(0, 2, 3), unbiased=False)
                shift = target_mean - mean
                # Match both moments of the source/target mixture.
                var = var.lerp(target_var, eta) + (eta * (1.0 - eta)) * shift.square()
                mean = mean + eta * shift
        return F.batch_norm(x, mean, var, self.weight, self.bias, training=False, eps=self.eps)


def install_sabn(model):
    """Index active BN layers in execution order using a synthetic RGB tile."""
    original = {
        name: layer for name, layer in model.named_modules() if isinstance(layer, nn.BatchNorm2d)
    }
    names = []
    handles = [
        layer.register_forward_pre_hook(lambda _, __, name=name: names.append(name))
        for name, layer in original.items()
    ]
    param = next(model.parameters())
    try:
        with torch.no_grad():
            model(torch.zeros((1, 3, 512, 512), dtype=param.dtype, device=param.device))
    finally:
        for handle in handles:
            handle.remove()
    names = list(dict.fromkeys(names))
    names.extend(name for name in original if name not in names)
    if not names:
        raise ValueError("No BN2d layers found")
    layers = {}
    for index, name in enumerate(names):
        parent, _, member = name.rpartition(".")
        layer = DepthAwareSABN2d(original[name], index, len(names))
        setattr(model.get_submodule(parent), member, layer)
        layers[name] = layer
    return layers


class SABNOnly(BaseTTAAdapter):
    def __init__(self, model, schedule):
        super().__init__(model, {})
        self.bn = install_sabn(self.model)
        self.set_schedule(schedule)

    def set_schedule(self, schedule):
        self.schedule = schedule
        for index, layer in enumerate(self.bn.values()):
            layer.eta = schedule.at(index, len(self.bn))

    def depth_profile(self):
        return [
            {"name": name, "depth": layer.depth, "eta": layer.eta}
            for name, layer in self.bn.items()
        ]

    @torch.no_grad()
    def predict(self, images):
        return main_logits(self.model(images))


@dataclass(frozen=True)
class SparseAblationConfig:
    schedule: SABNSchedule = SABNSchedule("uniform", 0.0)
    warmup_batches: int = 20
    activation_threshold: float = 0.35
    overactivation_threshold: float = 0.08
    entropy_threshold: float = 0.65
    kappa_hi: float = 1.8
    kappa_lo: float = 0.4
    lambda_hi: float = 2048.0
    lambda_lo: float = 2048.0
    anchor_weight: float = 0.1
    pullback: float = 0.01
    lr: float = 1e-4
    train_depth: float = 0.6
    head_bias: bool = True
    events: bool = True
    budget: bool = True
    anchor: bool = True


class FrozenSparse(SABNOnly):
    def __init__(self, model, backbone, config=SparseAblationConfig()):
        super().__init__(model, config.schedule)
        self.options = config
        self.params = []
        self.source = []
        for layer in self.bn.values():
            if layer.depth <= config.train_depth:
                self.params.extend(
                    (layer.weight.requires_grad_(True), layer.bias.requires_grad_(True))
                )
                self.source.extend((layer.source_weight, layer.source_bias))
        if config.head_bias:
            bias = main_head_bias(self.model, backbone)
            self.params.append(bias.requires_grad_(True))
            self.source.append(bias.detach().clone())
        self.optimizer = torch.optim.Adam(self.params, lr=config.lr)
        self.batch_count = 0
        self.reference_sum = 0.0
        self.reference_pixels = 0
        self.skips = 0
        self.damping = 0
        self.high_budget_batches = 0
        self.low_budget_batches = 0
        self.no_entropy_pixels = 0
        self.last_event = {}

    @property
    def reference(self):
        return self.reference_sum / self.reference_pixels if self.reference_pixels else None

    @torch.no_grad()
    def source_warmup(self, images):
        self.set_schedule(SABNSchedule("uniform", 0.0))
        try:
            logits = self.logits(images)
        finally:
            self.set_schedule(self.options.schedule)
        probabilities = logits.softmax(1)[:, 1]
        self.reference_sum += probabilities.sum(dtype=torch.float64).item()
        self.reference_pixels += probabilities.numel()
        self.last_event = {
            "event": "source_warmup",
            "mean_pfg": probabilities.mean().item(),
            "active_images": None,
            "prior": self.reference,
        }
        return logits

    @torch.enable_grad()
    def adapt(self, images, active, damped):
        cfg = self.options
        logits = self.logits(images)
        log_p = logits.log_softmax(dim=1)
        probs = log_p.exp()
        loss = logits.new_zeros(())
        if not damped:
            entropy = -(probs * log_p).sum(dim=1) / math.log(2.0)
            reliable = (entropy.detach() < cfg.entropy_threshold) & active[:, None, None]
            if not reliable.any().item():
                self.no_entropy_pixels += 1
            loss = (entropy * reliable).sum() / reliable.sum().clamp_min(1)
        if cfg.budget:
            mean = probs[:, 1].mean()
            high = F.relu(mean - cfg.kappa_hi * self.reference)
            low = F.relu(cfg.kappa_lo * self.reference - mean)
            loss = loss + cfg.lambda_hi * high.square() + cfg.lambda_lo * low.square()
        if cfg.anchor:
            loss = loss + cfg.anchor_weight * sum(
                (parameter - source).square().sum()
                for parameter, source in zip(self.params, self.source)
            )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, max_norm=1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if cfg.anchor:
            with torch.no_grad():
                for parameter, source in zip(self.params, self.source):
                    parameter.lerp_(source, cfg.pullback)
        self.updates += 1

    @torch.no_grad()
    def predict(self, images):
        self.batch_count += 1
        cfg = self.options
        if self.batch_count <= cfg.warmup_batches:
            return self.source_warmup(images)
        logits = self.logits(images)
        probabilities = logits.softmax(1)[:, 1]
        mean = probabilities.mean().item()
        if cfg.events:
            active = foreground_quantile(probabilities) >= cfg.activation_threshold
            count = int(active.sum().item())
        else:
            active = torch.ones(len(images), dtype=torch.bool, device=images.device)
            count = len(images)
        self.high_budget_batches += int(mean > cfg.kappa_hi * self.reference)
        self.low_budget_batches += int(mean < cfg.kappa_lo * self.reference)
        self.last_event = {
            "event": "update",
            "mean_pfg": mean,
            "active_images": count,
            "prior": self.reference,
        }
        if cfg.events and not count:
            self.skips += 1
            self.last_event["event"] = "skip"
            return logits
        damped = cfg.events and mean > cfg.overactivation_threshold
        self.damping += int(damped)
        if damped:
            self.last_event["event"] = "damping"
        # The entropy uses the active subset. The differentiable budget sees
        # the entire batch, including inactive tiles, in the same SA-BN context.
        self.adapt(images, active, damped)
        return self.logits(images)

    def diagnostics(self):
        eligible = max(0, self.batch_count - self.options.warmup_batches)
        return {
            "updates": self.updates,
            "batches": self.batch_count,
            "warmup_batches": self.batch_count - eligible,
            "reference": self.reference,
            "trigger_skips": self.skips,
            "damping_batches": self.damping,
            "high_budget_batches": self.high_budget_batches,
            "low_budget_batches": self.low_budget_batches,
            "no_entropy_pixels_batches": self.no_entropy_pixels,
            "skip_rate": 100 * self.skips / eligible if eligible else None,
            "no_backward_rate": 100 * (self.batch_count - self.updates) / self.batch_count,
        }


class FrozenEntropy:
    def __init__(self, model, name, lr):
        self.model = model.eval().requires_grad_(False)
        for layer in self.model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.requires_grad_(True)
        main_head_bias(self.model, name).requires_grad_(True)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.params, lr=lr)
        self.updates = 0

    @torch.enable_grad()
    def predict(self, x):
        _, loss = probability_entropy(main_logits(self.model(x)))
        self.optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.updates += 1
        with torch.no_grad():
            return main_logits(self.model(x))

    def diagnostics(self):
        return {"updates": self.updates, "skip_rate": 0.0}
