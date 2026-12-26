import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.dataset_sr import PCBEdgeSRDataset
from models.esrpcb import ESRPCB, count_parameters
from models.losses import ESRPCBLoss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = ((pred - target) ** 2).mean().item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


class SSIMMetric(nn.Module):
    """Tinh SSIM tren GPU (khong can cai them scikit-image)."""

    def __init__(
        self, kernel_size: int = 11, sigma: float = 1.5, channels: int = 3
    ) -> None:
        super().__init__()
        self.pad = kernel_size // 2
        self.channels = channels
        coords = torch.arange(kernel_size, dtype=torch.float32) - self.pad
        g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        g = g / g.sum()
        w2d = (g[:, None] * g[None, :]).view(1, 1, kernel_size, kernel_size)
        self.register_buffer("window", w2d.repeat(channels, 1, 1, 1))

    @torch.no_grad()
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        x = pred.float()
        y = target.float()
        w = self.window.to(device=x.device, dtype=x.dtype)
        mu1 = F.conv2d(x, w, padding=self.pad, groups=self.channels)
        mu2 = F.conv2d(y, w, padding=self.pad, groups=self.channels)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu12 = mu1 * mu2

        sigma1_sq = torch.clamp(
            F.conv2d(x * x, w, padding=self.pad, groups=self.channels) - mu1_sq,
            min=0.0,
        )
        sigma2_sq = torch.clamp(
            F.conv2d(y * y, w, padding=self.pad, groups=self.channels) - mu2_sq,
            min=0.0,
        )
        sigma12 = (
            F.conv2d(x * y, w, padding=self.pad, groups=self.channels) - mu12
        )

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        num = (2.0 * mu12 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        return float((num / den).mean().item())


def save_preview(
    items: List[Dict[str, Union[np.ndarray, str, float]]], out_path: Path
) -> None:
    n = len(items)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, it in enumerate(items):
        axes[i, 0].imshow(it["lr"])
        axes[i, 0].set_title(f"LR\n{it['name']}")
        axes[i, 1].imshow(it["bic"])
        axes[i, 1].set_title(f"Bicubic\n{it['bic_psnr']:.2f} dB")
        axes[i, 2].imshow(it["sr"])
        axes[i, 2].set_title(f"ESRPCB\n{it['sr_psnr']:.2f} dB")
        axes[i, 3].imshow(it["hr"])
        axes[i, 3].set_title("HR Ground Truth")
        for j in range(4):
            axes[i, j].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate(
    model: Optional[nn.Module],
    loader: DataLoader,
    ssim_fn: SSIMMetric,
    device: torch.device,
    scale: int,
    preview_count: int = 0,
) -> Tuple[float, float, List[Dict[str, Union[np.ndarray, str, float]]]]:
    if model is not None:
        model.eval()

    psnr_sum = 0.0
    ssim_sum = 0.0
    count = 0
    previews: List[Dict[str, Union[np.ndarray, str, float]]] = []

    for batch in loader:
        lr = batch["lr"].to(device, non_blocking=True)
        edge = batch["edge"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        name = batch["name"][0]

        bic = F.interpolate(
            lr, scale_factor=scale, mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)

        if model is None:
            sr = bic
        else:
            sr = model(lr, edge).clamp(0.0, 1.0)

        sr_psnr = compute_psnr(sr, hr)
        sr_ssim = ssim_fn(sr, hr)
        psnr_sum += sr_psnr
        ssim_sum += sr_ssim
        count += 1

        if len(previews) < preview_count:
            previews.append(
                {
                    "name": name,
                    "lr": lr[0].permute(1, 2, 0).cpu().numpy(),
                    "bic": bic[0].permute(1, 2, 0).cpu().numpy(),
                    "sr": sr[0].permute(1, 2, 0).cpu().numpy(),
                    "hr": hr[0].permute(1, 2, 0).cpu().numpy(),
                    "bic_psnr": compute_psnr(bic, hr),
                    "sr_psnr": sr_psnr,
                }
            )

    return psnr_sum / max(count, 1), ssim_sum / max(count, 1), previews


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ESRPCB Super-Resolution cho PCB")
    p.add_argument("--data_root", type=str, default=r"data\processed")
    p.add_argument(
        "--lr_variant",
        type=str,
        default="lr_x4",
        choices=["lr_x4", "lrlq_qf40"],
    )
    p.add_argument("--scale", type=int, default=4, choices=[2, 3, 4])
    p.add_argument(
        "--edge_mode", type=str, default="canny", choices=["canny", "sobel"]
    )
    p.add_argument(
        "--edge_fusion",
        type=str,
        default="sft",
        choices=["sft", "concat", "none"],
    )
    p.add_argument("--use_aux_edge", action="store_true")
    p.add_argument("--n_feats", type=int, default=64)
    p.add_argument("--edge_feats", type=int, default=32)
    p.add_argument("--num_blocks", type=int, default=8)
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--edge_weight", type=float, default=0.1)
    p.add_argument("--aux_weight", type=float, default=0.05)
    p.add_argument("--amp", type=str, default="off", choices=["off", "fp16"])
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--val_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run_name", type=str, default="sft_canny_x4")
    p.add_argument("--out_dir", type=str, default=r"outputs\esrpcb")
    p.add_argument("--resume", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (args.amp == "fp16") and (device.type == "cuda")
    num_workers = max(args.num_workers, 0)
    val_workers = min(num_workers, 2)

    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "metrics.csv"
    last_ckpt = run_dir / "last.pt"
    best_ckpt = run_dir / "best.pt"
    preview_path = run_dir / "val_preview_best.png"

    data_root = Path(args.data_root)
    train_ds = PCBEdgeSRDataset(
        lr_dir=data_root / args.lr_variant / "images" / "train",
        hr_dir=data_root / "hr" / "images" / "train",
        scale=args.scale,
        edge_mode=args.edge_mode,
        lr_patch_size=args.patch_size,
        augment=True,
    )
    val_ds = PCBEdgeSRDataset(
        lr_dir=data_root / args.lr_variant / "images" / "val",
        hr_dir=data_root / "hr" / "images" / "val",
        scale=args.scale,
        edge_mode=args.edge_mode,
        lr_patch_size=None,
        augment=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=(len(train_ds) >= args.batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(val_workers > 0),
    )

    model = ESRPCB(
        scale=args.scale,
        n_feats=args.n_feats,
        edge_feats=args.edge_feats,
        num_blocks=args.num_blocks,
        edge_fusion=args.edge_fusion,
        use_aux_edge=args.use_aux_edge,
    ).to(device)

    criterion = ESRPCBLoss(
        edge_weight=args.edge_weight,
        aux_weight=args.aux_weight if args.use_aux_edge else 0.0,
    ).to(device)
    ssim_fn = SSIMMetric().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, betas=(0.9, 0.99)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_psnr = -1.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"Tiep tuc tu epoch {start_epoch} (best_psnr={best_psnr:.2f} dB)")

    print(f"Thiet bi       : {device} | AMP: {args.amp}")
    if device.type == "cuda":
        print(f"GPU            : {torch.cuda.get_device_name(0)}")
    print(f"Run dir        : {run_dir.resolve()}")
    print(
        f"Model          : fusion={args.edge_fusion} | "
        f"aux_edge={args.use_aux_edge} | params={count_parameters(model):,}"
    )
    print(
        f"Dataset        : train={len(train_ds)} | val={len(val_ds)} | "
        f"variant={args.lr_variant} | workers={num_workers} (val={val_workers})"
    )

    bic_psnr, bic_ssim, _ = evaluate(
        model=None,
        loader=val_loader,
        ssim_fn=ssim_fn,
        device=device,
        scale=args.scale,
    )
    print(
        f"Baseline Bicubic (val): PSNR={bic_psnr:.2f} dB | "
        f"SSIM={bic_ssim:.4f}\n"
    )

    cfg = vars(args).copy()
    cfg["params"] = count_parameters(model)
    cfg["bicubic_val_psnr"] = round(bic_psnr, 4)
    cfg["bicubic_val_ssim"] = round(bic_ssim, 5)
    (run_dir / "config.json").write_text(
        json.dumps(cfg, indent=2), encoding="utf-8"
    )

    write_header = (not args.resume) or (not csv_path.exists())
    if write_header:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    "epoch",
                    "train_total",
                    "train_charb",
                    "train_edge",
                    "train_aux",
                    "val_psnr",
                    "val_ssim",
                    "gain_vs_bicubic",
                    "lr",
                    "seconds",
                ]
            )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()

        sum_total = sum_charb = sum_edge = sum_aux = 0.0
        steps = 0

        for batch in train_loader:
            lr_img = batch["lr"].to(device, non_blocking=True)
            edge = batch["edge"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", dtype=torch.float16, enabled=use_amp
            ):
                if args.use_aux_edge:
                    sr, aux_logits = model(lr_img, edge, return_aux_edge=True)
                else:
                    sr, aux_logits = model(lr_img, edge), None

            loss, parts = criterion(sr, hr, aux_logits)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            sum_total += parts["total"]
            sum_charb += parts["charb"]
            sum_edge += parts["edge"]
            sum_aux += parts["aux"]
            steps += 1

        scheduler.step()
        cur_lr = optimizer.param_groups[0]["lr"]
        avg_total = sum_total / max(steps, 1)
        avg_charb = sum_charb / max(steps, 1)
        avg_edge = sum_edge / max(steps, 1)
        avg_aux = sum_aux / max(steps, 1)

        val_psnr = val_ssim = float("nan")
        gain = float("nan")
        is_best = False

        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_psnr, val_ssim, previews = evaluate(
                model=model,
                loader=val_loader,
                ssim_fn=ssim_fn,
                device=device,
                scale=args.scale,
                preview_count=3,
            )
            gain = val_psnr - bic_psnr
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                is_best = True
                save_preview(previews, preview_path)

        elapsed = time.time() - t0
        ckpt_state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_psnr": best_psnr,
            "args": vars(args),
        }
        torch.save(ckpt_state, last_ckpt)
        if is_best:
            torch.save(ckpt_state, best_ckpt)

        with csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    f"{avg_total:.6f}",
                    f"{avg_charb:.6f}",
                    f"{avg_edge:.6f}",
                    f"{avg_aux:.6f}",
                    "" if math.isnan(val_psnr) else f"{val_psnr:.4f}",
                    "" if math.isnan(val_ssim) else f"{val_ssim:.5f}",
                    "" if math.isnan(gain) else f"{gain:+.4f}",
                    f"{cur_lr:.2e}",
                    f"{elapsed:.1f}",
                ]
            )

        tag = " *BEST*" if is_best else ""
        if math.isnan(val_psnr):
            print(
                f"Ep {epoch:03d}/{args.epochs:03d} | loss={avg_total:.5f} "
                f"(c={avg_charb:.5f}, e={avg_edge:.5f}, a={avg_aux:.5f}) | "
                f"lr={cur_lr:.1e} | {elapsed:.1f}s"
            )
        else:
            print(
                f"Ep {epoch:03d}/{args.epochs:03d} | loss={avg_total:.5f} "
                f"(c={avg_charb:.5f}, e={avg_edge:.5f}, a={avg_aux:.5f}) | "
                f"val PSNR={val_psnr:.2f} dB ({gain:+.2f}) "
                f"SSIM={val_ssim:.4f} | lr={cur_lr:.1e} | {elapsed:.1f}s{tag}"
            )

    print(
        f"\nHoan tat! Best val PSNR: {best_psnr:.2f} dB | "
        f"Checkpoint: {best_ckpt}"
    )
    print(f"Anh doi chieu: {preview_path}")


if __name__ == "__main__":
    main()