"""Image-only online baselines for binary PV semantic segmentation."""

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from sr_tta.models import main_logits
from .sr_tta import consensus


def method_config(name):
    # Tent (ICLR 2021), ImageNet SGD protocol: https://openreview.net/forum?id=uXl3bZLkr3c
    # EATA (ICML 2022): https://github.com/mr-eggplant/EATA
    # SAR (ICLR 2023), ResNet BN protocol: https://github.com/mr-eggplant/SAR
    # RoTTA (CVPR 2023), Sec. 4.1: https://github.com/BIT-DA/RoTTA
    # EATA/SAR use binary pixelwise entropy. SAR's reset threshold retains its
    # original fraction of maximum entropy (0.2 / log(1000)).
    sgd = {"optimizer": "sgd", "lr": 0.00025, "momentum": 0.9}
    reliable = {"entropy_margin": 0.4 * math.log(2)}
    configs = {
        "SourceOnly": {},
        "BNAdapt": {"bn_statistics": "current_batch_only"},
        "Tent": sgd,
        "EATA": {
            **sgd,
            **reliable,
            "cosine_margin": 0.05,
            "prediction_ema": 0.9,
            "anchor": "source_L2",
            "anchor_weight": 2000.0,
        },
        # SAR's ResNet schedule for batch 16 is (0.00025 / 64) * 16 * 2.
        "SAR": {
            **sgd,
            **reliable,
            "lr": 0.000125,
            "rho": 0.05,
            "entropy_ema": 0.9,
            "reset_entropy": 0.2 * math.log(2) / math.log(1000),
            "min_grad_norm": 1e-12,
        },
        "RoTTA": {
            "optimizer": "adam",
            "lr": 0.001,
            "memory_size": 64,
            "update_every": 64,
            "replay_batch_size": 16,
            "bn_rate": 0.05,
            "teacher_rate": 0.001,
            "lambda_t": 1.0,
            "lambda_u": 1.0,
            "jitter": 0.2,
            "noise_std": 0.05,
        },
    }
    return configs[name]


class GuardedBN(nn.BatchNorm2d):
    """Use immutable source statistics for batch-one and spatial-singleton inputs."""

    def __init__(self, layer, mode, rate):
        super().__init__(
            layer.num_features,
            eps=layer.eps,
            affine=layer.affine,
            device=layer.running_mean.device,
            dtype=layer.running_mean.dtype,
        )
        self.weight, self.bias = layer.weight, layer.bias
        self.running_mean, self.running_var = layer.running_mean, layer.running_var
        self.register_buffer("source_mean", layer.running_mean.detach().clone())
        self.register_buffer("source_var", layer.running_var.detach().clone())
        self.mode, self.rate, self.collect = mode, rate, False
        self.fallbacks = 0

    def forward(self, x):
        if x.shape[0] == 1 or x.shape[-2:] == (1, 1):
            self.fallbacks += 1
            return self.normalize(x, self.source_mean, self.source_var)
        if self.mode == "batch":
            return F.batch_norm(x, None, None, self.weight, self.bias, True, 0.0, self.eps)
        if self.collect:
            variance, mean = torch.var_mean(x, dim=(0, 2, 3), unbiased=False)
            mean = self.running_mean.lerp(mean, self.rate)
            variance = self.running_var.lerp(variance, self.rate)
            self.running_mean.copy_(mean.detach())
            self.running_var.copy_(variance.detach())
            centered = (x - mean[None, :, None, None]) * torch.rsqrt(variance + self.eps)[
                None, :, None, None
            ]
            if self.affine:
                centered = (
                    centered * self.weight[None, :, None, None] + self.bias[None, :, None, None]
                )
            return centered
        return self.normalize(x, self.running_mean, self.running_var)

    def normalize(self, x, mean, variance):
        return F.batch_norm(x, mean, variance, self.weight, self.bias, False, 0.0, self.eps)


def guard_batch_norm(model, mode="batch", rate=0.0, train_affine=False):
    layers = []
    for name, part in list(model.named_modules()):
        if isinstance(part, nn.BatchNorm2d):
            if part.running_mean is None or part.running_var is None:
                raise ValueError(f"No frozen source statistics for BN: {name}")
            parent, _, member = name.rpartition(".")
            layer = GuardedBN(part, mode, rate).eval()
            layer.requires_grad_(train_affine)
            setattr(model.get_submodule(parent), member, layer)
            layers.append(layer)
    if not layers:
        raise ValueError("The source model has no BatchNorm2d layers")
    return layers


def probability_entropy(logits):
    logp = logits.log_softmax(dim=1)
    probabilities = logp.exp()
    return probabilities, -(probabilities * logp).sum(dim=1)


def gradient_norm(params):
    norms = [parameter.grad.norm() for parameter in params if parameter.grad is not None]
    return torch.stack(norms).norm()


class BaseTTAAdapter(ABC):
    """Adapters receive RGB tensors and return one 512-grid prediction per input tile."""

    def __init__(self, model, cfg):
        self.model, self.cfg = model.eval().requires_grad_(False), cfg
        self.layers = []
        self.updates = 0

    def logits(self, images):
        return main_logits(self.model(images))

    @abstractmethod
    def predict(self, images):
        raise NotImplementedError

    def diagnostics(self):
        return {
            "updates": self.updates,
            "bn_source_fallback_calls": sum(layer.fallbacks for layer in self.layers),
        }


class SourceOnly(BaseTTAAdapter):
    @torch.no_grad()
    def predict(self, images):
        return self.logits(images)


class BNAdapt(SourceOnly):
    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        self.layers = guard_batch_norm(self.model)


class AffineAdapter(BaseTTAAdapter):
    def __init__(self, model, cfg, mode="batch"):
        super().__init__(model, cfg)
        self.layers = guard_batch_norm(self.model, mode, cfg.get("bn_rate", 0.0), train_affine=True)
        self.params = [
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        ]
        if cfg["optimizer"] == "adam":
            self.optimizer = torch.optim.Adam(self.params, lr=cfg["lr"])
        else:
            self.optimizer = torch.optim.SGD(self.params, lr=cfg["lr"], momentum=cfg["momentum"])

    def update(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.updates += 1

    @torch.no_grad()
    def inference(self, images):
        return self.logits(images)


class Tent(AffineAdapter):
    @torch.enable_grad()
    def predict(self, images):
        _, entropy = probability_entropy(self.logits(images))
        self.update(entropy.mean())
        return self.inference(images)


class EATA(AffineAdapter):
    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        self.source = [parameter.detach().clone() for parameter in self.params]
        self.mean_prediction = None
        self.selected_pixels = 0
        self.total_pixels = 0

    @torch.enable_grad()
    def predict(self, images):
        logits = self.logits(images)
        probabilities, entropy = probability_entropy(logits)
        margin = self.cfg["entropy_margin"]
        with torch.no_grad():
            selected = entropy < margin
            if self.mean_prediction is not None:
                similarity = F.cosine_similarity(
                    probabilities, self.mean_prediction[None, :, None, None], dim=1
                )
                selected &= similarity.abs() < self.cfg["cosine_margin"]
            count = int(selected.sum().item())
            self.selected_pixels += count
            self.total_pixels += selected.numel()
            if not count:
                return logits.detach()
            batch_mean = probabilities.permute(0, 2, 3, 1)[selected].mean(0)
            if self.mean_prediction is None:
                self.mean_prediction = batch_mean
            else:
                self.mean_prediction.lerp_(batch_mean, 1 - self.cfg["prediction_ema"])
        reliable_entropy = entropy[selected]
        loss = (reliable_entropy * (margin - reliable_entropy.detach()).exp()).mean()
        anchor = sum(
            (parameter - source).square().sum()
            for parameter, source in zip(self.params, self.source)
        )
        self.update(loss + self.cfg["anchor_weight"] * anchor)
        return self.inference(images)

    def diagnostics(self):
        return {
            **super().diagnostics(),
            "selected_pixels": self.selected_pixels,
            "total_pixels": self.total_pixels,
        }


class SAR(AffineAdapter):
    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        self.source = [parameter.detach().clone() for parameter in self.params]
        self.entropy_ema = None
        self.resets = {"entropy_ema": 0, "grad_norm": 0}
        self.second_filter_empty = 0

    @torch.no_grad()
    def reset(self, reason):
        for parameter, source in zip(self.params, self.source):
            parameter.copy_(source)
        self.optimizer.state.clear()
        self.optimizer.zero_grad(set_to_none=True)
        self.entropy_ema = None
        self.resets[reason] += 1

    def reliable_norm(self):
        norm = gradient_norm(self.params)
        value = norm.item()
        return value if math.isfinite(value) and value > self.cfg["min_grad_norm"] else None

    @torch.enable_grad()
    def predict(self, images):
        logits = self.logits(images)
        _, entropy = probability_entropy(logits)
        margin = self.cfg["entropy_margin"]
        selected = entropy.detach() < margin
        if not selected.any().item():
            return logits.detach()
        self.optimizer.zero_grad(set_to_none=True)
        entropy[selected].mean().backward()
        norm = self.reliable_norm()
        if norm is None:
            self.reset("grad_norm")
            return self.inference(images)

        saved = [parameter.detach().clone() for parameter in self.params]
        with torch.no_grad():
            for parameter in self.params:
                if parameter.grad is not None:
                    parameter.add_(parameter.grad, alpha=self.cfg["rho"] / norm)
        self.optimizer.zero_grad(set_to_none=True)
        loss_value = None
        try:
            _, sharp_entropy = probability_entropy(self.logits(images))
            selected &= sharp_entropy.detach() < margin
            if selected.any().item():
                loss = sharp_entropy[selected].mean()
                loss_value = loss.item()
                loss.backward()
        finally:
            with torch.no_grad():
                for parameter, value in zip(self.params, saved):
                    parameter.copy_(value)

        if loss_value is None:
            self.second_filter_empty += 1
            return logits.detach()
        if not math.isfinite(loss_value) or self.reliable_norm() is None:
            self.reset("grad_norm")
            return self.inference(images)

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.updates += 1
        decay = self.cfg["entropy_ema"]
        self.entropy_ema = (
            loss_value
            if self.entropy_ema is None
            else decay * self.entropy_ema + (1 - decay) * loss_value
        )
        if self.entropy_ema < self.cfg["reset_entropy"]:
            self.reset("entropy_ema")
        return self.inference(images)

    def diagnostics(self):
        return {
            **super().diagnostics(),
            "resets": self.resets,
            "second_filter_empty": self.second_filter_empty,
        }


@dataclass(eq=False)
class MemoryTile:
    image: torch.Tensor
    label: int
    uncertainty: float
    arrival: int


class RoTTA(AffineAdapter):
    def __init__(self, model, cfg):
        super().__init__(model, cfg, mode="robust")
        self.teacher = deepcopy(self.model).requires_grad_(False)
        self.teacher_layers = [
            layer for layer in self.teacher.modules() if isinstance(layer, GuardedBN)
        ]
        self.memory = []
        self.arrivals = 0

    def age(self, entry):
        return (self.arrivals - entry.arrival + 1) / self.cfg["memory_size"]

    def score(self, entry):
        timing_cost = 1 / (1 + math.exp(-(self.arrivals - entry.arrival) / self.cfg["memory_size"]))
        return self.cfg["lambda_t"] * timing_cost + self.cfg[
            "lambda_u"
        ] * entry.uncertainty / math.log(2)

    def insert(self, entry):
        capacity = self.cfg["memory_size"]
        counts = [sum(tile.label == label for tile in self.memory) for label in (0, 1)]
        if counts[entry.label] >= capacity / 2:
            candidates = [tile for tile in self.memory if tile.label == entry.label]
        elif len(self.memory) == capacity:
            candidates = [tile for tile in self.memory if counts[tile.label] == max(counts)]
        else:
            candidates = []
        if candidates:
            worst = max(candidates, key=self.score)
            if self.score(worst) <= self.score(entry):
                return
            self.memory.remove(worst)
        # Clone only accepted items. A view would keep the entire input batch alive.
        entry.image = entry.image.detach().clone()
        self.memory.append(entry)

    @torch.enable_grad()
    def replay(self):
        for layer in self.layers + self.teacher_layers:
            layer.collect = True
        self.optimizer.zero_grad(set_to_none=True)
        try:
            chunk_size = self.cfg["replay_batch_size"]
            for offset in range(0, len(self.memory), chunk_size):
                chunk = self.memory[offset : offset + chunk_size]
                images = torch.stack([tile.image for tile in chunk])
                with torch.no_grad():
                    target = main_logits(self.teacher(images)).softmax(1)
                    flip = torch.rand((len(chunk), 1, 1, 1), device=images.device) < 0.5
                    gain = (
                        1 + (torch.rand_like(flip, dtype=images.dtype) * 2 - 1) * self.cfg["jitter"]
                    )
                    augmented = torch.where(flip, images.flip((-1,)), images) * gain
                    augmented.add_(torch.randn_like(augmented), alpha=self.cfg["noise_std"])
                    weights = torch.tensor(
                        [1 / (1 + math.exp(min(self.age(tile), 700))) for tile in chunk],
                        dtype=images.dtype,
                        device=images.device,
                    )
                logits = self.logits(augmented)
                logits = torch.where(flip, logits.flip((-1,)), logits)
                tile_loss = -(target * logits.log_softmax(1)).sum(1).mean((1, 2))
                ((tile_loss * weights).sum() / len(self.memory)).backward()
            self.optimizer.step()
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            for layer in self.layers + self.teacher_layers:
                layer.collect = False
        with torch.no_grad():
            for teacher, student in zip(self.teacher.parameters(), self.model.parameters()):
                if student.requires_grad:
                    teacher.lerp_(student, self.cfg["teacher_rate"])
        self.updates += 1

    @torch.no_grad()
    def predict(self, images):
        logits = main_logits(self.teacher(images))
        probabilities, entropy = probability_entropy(logits)
        # For class-balanced tile memory, pseudo-PV presence is any predicted PV pixel.
        presence = (probabilities[:, 1] >= 0.5).flatten(1).any(1).tolist()
        uncertainty = entropy.mean((1, 2)).tolist()
        updated = False
        for image, label, value in zip(images, presence, uncertainty):
            self.arrivals += 1
            self.insert(MemoryTile(image, int(label), value, self.arrivals))
            if self.arrivals % self.cfg["update_every"] == 0:
                self.replay()
                updated = True
        return main_logits(self.teacher(images)) if updated else logits

    def diagnostics(self):
        return {
            **super().diagnostics(),
            "teacher_bn_source_fallback_calls": sum(
                layer.fallbacks for layer in self.teacher_layers
            ),
            "memory_tiles": [sum(tile.label == label for tile in self.memory) for label in (0, 1)],
        }


class SourceOnlyD4:
    def __init__(self, model, views=4):
        self.model = model.eval().requires_grad_(False)
        self.views = views

    def predict_probs(self, images):
        mean, pair = consensus(self.model, images, self.views)
        result = {"SourceOnly+D4": mean} if self.views == 4 else {"SourceOnly+D2": mean}
        if pair is not None:
            result["SourceOnly+D2"] = pair
        return result


ADAPTERS = {adapter.__name__: adapter for adapter in (SourceOnly, BNAdapt, Tent, EATA, SAR, RoTTA)}
