"""Native tile confusion counts and trailing 500-image windows."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from sr_tta.data.bdappv_stream import NATIVE_SIZE


def percent(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


@dataclass
class Counts:
    images: int = 0
    positives: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    neg_images_with_fp: int = 0
    neg_fp: int = 0

    def update(self, predicted, gt):
        foreground = int(np.count_nonzero(predicted))
        target = int(np.count_nonzero(gt))
        tp = int(np.count_nonzero(predicted & gt)) if target else 0
        fp = foreground - tp
        fn = target - tp
        self.images += 1
        self.positives += int(bool(target))
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += predicted.size - tp - fp - fn
        if not target:
            self.neg_images_with_fp += int(bool(fp))
            self.neg_fp += fp

    def result(self):
        negatives = self.images - self.positives
        pixels = self.tp + self.fp + self.fn + self.tn
        return {
            "recall": percent(self.tp, self.tp + self.fn),
            "precision": percent(self.tp, self.tp + self.fp),
            "images": self.images,
            "positive_images": self.positives,
            "negative_images": negatives,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "negative_fp_pixels": self.neg_fp,
            "negative_fp_images": self.neg_images_with_fp,
            "pos_iou": percent(self.tp, self.tp + self.fp - self.neg_fp + self.fn),
            "pos_f1": percent(2 * self.tp, 2 * self.tp + self.fp - self.neg_fp + self.fn),
            "all_iou": percent(self.tp, self.tp + self.fp + self.fn),
            "neg_img_fpr": percent(self.neg_images_with_fp, negatives),
            "neg_px_fpr": percent(self.neg_fp, negatives * NATIVE_SIZE[0] * NATIVE_SIZE[1]),
            "pred_foreground_pct": percent(self.tp + self.fp, pixels),
        }


class PVMetrics:
    def __init__(self, window_size=500):
        self.groups = {key: Counts() for key in ("Google", "IGN", "Combined")}
        self.window_size = window_size
        self.window = Counts()
        self.window_domains = Counter()
        self.windows = []

    def update(self, predicted, gt, domain):
        if predicted.shape != NATIVE_SIZE or gt.shape != NATIVE_SIZE:
            raise ValueError("Metrics require native 400x400 tiles")
        self.groups[domain].update(predicted, gt)
        self.groups["Combined"].update(predicted, gt)
        self.window.update(predicted, gt)
        self.window_domains[domain] += 1
        if self.window.images == self.window_size:
            self.flush_window()

    def flush_window(self):
        if not self.window.images:
            return
        end = self.groups["Combined"].images
        stats = self.window.result()
        self.windows.append(
            {
                "start_image": end - self.window.images + 1,
                "end_image": end,
                "google_images": self.window_domains["Google"],
                "ign_images": self.window_domains["IGN"],
                **{
                    name: stats[name]
                    for name in (
                        "images",
                        "positive_images",
                        "negative_images",
                        "pos_iou",
                        "all_iou",
                        "pred_foreground_pct",
                        "neg_px_fpr",
                    )
                },
            }
        )
        self.window = Counts()
        self.window_domains.clear()

    def result(self):
        self.flush_window()
        return {name: counts.result() for name, counts in self.groups.items()}


class StreamingTimer:
    def __init__(self, device):
        self.device = device
        self.seconds = 0.0
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    def __enter__(self):
        torch.cuda.synchronize(self.device)
        self.start = perf_counter()

    def __exit__(self, *exc):
        torch.cuda.synchronize(self.device)
        self.seconds += perf_counter() - self.start

    def result(self, images):
        return {
            "algorithm_seconds": self.seconds,
            "stream_fps": images / self.seconds,
            "peak_vram_mb": torch.cuda.max_memory_allocated(self.device) / 1e6,
            "peak_reserved_vram_mb": torch.cuda.max_memory_reserved(self.device) / 1e6,
        }


METRICS = ("all_iou", "pos_iou", "neg_px_fpr")


def counts(row):
    tp, fp, fn = (int(row[key]) for key in ("tp", "fp", "fn"))
    neg = str(row["negative"]).casefold() == "true"
    return (tp, fp, fn, fp if neg else 0, 160000 if neg else 0)


def metrics(array):
    tp, fp, fn, neg_fp, neg_n = np.moveaxis(array, -1, 0)
    return np.stack(
        (100 * tp / (tp + fp + fn), 100 * tp / (tp + fp - neg_fp + fn), 100 * neg_fp / neg_n),
        axis=-1,
    )


def bootstrap(a, b, model, comparand, sample_count=10000):
    by_id = {r["image"]: r for r in b}
    if len(a) != 46132 or len(by_id) != len(a) or {r["image"] for r in a} != set(by_id):
        raise ValueError(f"Bootstrap image pairing failed for {model}/{comparand}")
    a_counts = np.asarray([counts(r) for r in a], dtype=np.int32)
    b_counts = np.asarray([counts(by_id[r["image"]]) for r in a], dtype=np.int32)
    if not np.array_equal(a_counts[:, 0] + a_counts[:, 2], b_counts[:, 0] + b_counts[:, 2]):
        raise ValueError("Paired labels differ")
    rng = np.random.Generator(np.random.PCG64(42))
    draws = []
    for start in range(0, sample_count, 32):
        sample = rng.integers(
            0, len(a), size=(min(32, sample_count - start), len(a)), dtype=np.int32
        )
        draws.append(
            metrics(a_counts[sample].sum(axis=1, dtype=np.int64))
            - metrics(b_counts[sample].sum(axis=1, dtype=np.int64))
        )
    bounds = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    delta = metrics(a_counts.sum(axis=0, dtype=np.int64)) - metrics(
        b_counts.sum(axis=0, dtype=np.int64)
    )
    return [
        {
            "model": model,
            "comparison": comparand,
            "metric": metric,
            "resamples": sample_count,
            "delta_pp": float(delta[k]),
            "ci_low_pp": float(bounds[0, k]),
            "ci_high_pp": float(bounds[1, k]),
            "excludes_zero": bool(bounds[0, k] > 0 or bounds[1, k] < 0),
        }
        for k, metric in enumerate(METRICS)
    ]
