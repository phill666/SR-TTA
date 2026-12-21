"""Evaluate single-pass SR-TTA and competing methods on BDAPPV."""

import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sr_tta.models import MODELS, load_model
from sr_tta.models.memory import checkpoint_unet
from sr_tta.methods.sr_tta import SRTTA, SRTTAConfig
from sr_tta.methods.baselines import ADAPTERS, method_config, SourceOnlyD4
from sr_tta.methods.ablations import (
    SABNSchedule,
    SABNOnly,
    SparseAblationConfig,
    FrozenSparse,
    FrozenEntropy,
)
from sr_tta.data.bdappv_stream import ImageStream, build_stream, read_annotation, NATIVE_SIZE
from sr_tta.metrics.pv_metrics import PVMetrics, StreamingTimer, bootstrap

MAIN = (*ADAPTERS, "SourceOnly+D4", "SR-TTA")
FIVE = ("SourceOnly", "BNAdapt", "Tent", "SAR", "SR-TTA")
ABLATIONS = (
    "SourceOnly",
    "BNAdapt",
    "SA-BN",
    "FrozenStat-NaiveEntropy",
    "FrozenStat-Sparse",
    "Equivariant-NoBudgetPullback",
    "SR-TTA",
)


def adapter_for(model, name, method, config, size):
    if method in ADAPTERS:
        adapter = ADAPTERS[method](model, method_config(method))
    elif method == "SourceOnly+D4":
        return SourceOnlyD4(model)
    elif method == "SA-BN":
        return SABNOnly(model, SABNSchedule("uniform", 0.3))
    elif method == "FrozenStat-NaiveEntropy":
        return FrozenEntropy(model, name, 1e-4)
    elif method == "FrozenStat-Sparse":
        return FrozenSparse(
            model, name, SparseAblationConfig(schedule=SABNSchedule("uniform", 0.0))
        )
    else:
        if method == "Equivariant-NoBudgetPullback":
            config = replace(config, lambda_hi=0.0, lambda_lo=0.0, alpha_anch=0.0, rho=0.0)
        adapter = SRTTA(model, name, config, batch_size=size)
    if name == "unet" and method not in ("SourceOnly", "BNAdapt"):
        checkpoint_unet(adapter.model)
    return adapter


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate(args, tiles, name, method, size, stream, config):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    model = load_model(name, args.checkpoint or args.checkpoints / f"{name}.pth", device)
    adapter = adapter_for(model, name, method, config, size)
    dataset = ImageStream(args.data, [t.image for t in tiles])
    loader = DataLoader(
        dataset, batch_size=size, num_workers=args.workers, pin_memory=True, shuffle=False
    )
    metric = PVMetrics()
    timer = StreamingTimer(device)
    rows = []
    for images in loader:
        with timer:
            images = images.to(device, non_blocking=True)
            if isinstance(adapter, SRTTA):
                prob = adapter.predict_probs(images)["SR-TTA"]
            elif isinstance(adapter, SourceOnlyD4):
                prob = adapter.predict_probs(images)[method]
            else:
                prob = adapter.predict(images).softmax(1)[:, 1]
            native = F.interpolate(prob[:, None], NATIVE_SIZE, mode="bilinear", align_corners=False)
            if not torch.isfinite(native).all():
                raise FloatingPointError("Nonfinite segmentation probabilities")
            predictions = (native[:, 0] >= 0.5).cpu().numpy()
        for prediction in predictions:
            tile = tiles[len(rows)]
            gt = read_annotation(args.data, tile)
            metric.update(prediction, gt, tile.domain)
            tp = int((prediction & gt).sum())
            rows.append(
                dict(
                    image=tile.image,
                    domain=tile.domain,
                    negative=not gt.any(),
                    tp=tp,
                    fp=int(prediction.sum()) - tp,
                    fn=int(gt.sum()) - tp,
                )
            )
    result = dict(
        model=name,
        method=method,
        stream=stream,
        batch_size=size,
        groups=metric.result(),
        performance=timer.result(len(rows)),
    )
    if hasattr(adapter, "diagnostics"):
        result["adapter"] = adapter.diagnostics()
    if isinstance(adapter, SRTTA):
        result["config"] = asdict(adapter.config)
    parent = args.output / name / stream / f"b{size}"
    if args.limit:
        parent = parent / f"prefix{len(rows)}"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / method
    if dest.exists():
        raise FileExistsError(f"Choose a new --output to preserve {dest}")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp)
        save_csv(folder / "per_image.csv", rows)
        save_csv(folder / "trajectory.csv", metric.windows)
        (folder / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
        )
        folder.rename(dest)
    print(dest, result["groups"]["Combined"], result["performance"], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--checkpoint", type=Path, help="Single-model checkpoint override")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["pidnet_s"])
    parser.add_argument("--suite", choices=["main", "ablation", "batch", "mixed"], default="main")
    parser.add_argument("--methods", nargs="+", choices=MAIN)
    parser.add_argument("--sizes", nargs="+", type=int, choices=[1, 4, 8, 16])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 3407])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Evaluate only a stream prefix")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sr_tta_grsl.json")
    parser.add_argument(
        "--bootstrap", action="store_true", help="Paired 10000-draw intervals for the main suite"
    )
    args = parser.parse_args()
    if args.checkpoint and len(args.models) != 1:
        parser.error("--checkpoint requires exactly one model")
    if args.limit is not None and not 1 <= args.limit <= 46132:
        parser.error("--limit must be between 1 and 46132")
    if args.bootstrap and (args.limit or args.methods or args.suite != "main"):
        parser.error("--bootstrap requires the full main suite")
    if args.methods and args.suite == "ablation":
        parser.error("The ablation suite fixes its own method list")
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch installation is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = SRTTAConfig(**json.loads(args.config.read_text(encoding="utf8")))
    methods = (
        args.methods
        or {"main": MAIN, "mixed": FIVE, "batch": FIVE, "ablation": ABLATIONS}[args.suite]
    )
    sizes = args.sizes or ([1, 4, 8, 16] if args.suite == "batch" else [16])
    streams = [f"mixed_seed{s}" for s in args.seeds] if args.suite == "mixed" else ["continual_g2i"]
    for stream in streams:
        tiles = build_stream(args.data, stream)[: args.limit]
        for name in args.models:
            for size in sizes:
                saved = {}
                for method in methods:
                    rows = evaluate(args, tiles, name, method, size, stream, config)
                    if args.bootstrap and method in ("SR-TTA", "SourceOnly", "SourceOnly+D4"):
                        saved[method] = rows
                if args.bootstrap:
                    estimates = []
                    for comparator in ("SourceOnly", "SourceOnly+D4"):
                        estimates.extend(
                            bootstrap(saved["SR-TTA"], saved[comparator], name, comparator)
                        )
                    save_csv(
                        args.output / name / stream / f"b{size}" / "paired_bootstrap.csv", estimates
                    )


if __name__ == "__main__":
    main()
