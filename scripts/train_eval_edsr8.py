import argparse
import csv
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_image(folder: Path, stem: str) -> Optional[Path]:
    for ext in IMG_EXTS:
        cand = folder / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def read_rgb_u8(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_sr_png(sr_tensor: torch.Tensor, out_file: Path) -> None:
    arr = sr_tensor[0].permute(1, 2, 0).cpu().numpy()
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_file), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))


class RGBPairDataset(Dataset):
    def __init__(
        self,
        lr_dir: Path,
        hr_dir: Path,
        scale: int = 4,
        lr_patch_size: Optional[int] = None,
        augment: bool = False,
    ) -> None:
        self.scale = scale
        self.lr_patch_size = lr_patch_size
        self.augment = augment
        self.pairs: List[Tuple[Path, Path]] = []
        for lr_p in sorted(lr_dir.iterdir()):
            if not lr_p.is_file() or lr_p.suffix.lower() not in IMG_EXTS:
                continue
            hr_p = find_image(hr_dir, lr_p.stem)
            if hr_p is not None:
                self.pairs.append((lr_p, hr_p))
        if not self.pairs:
            raise FileNotFoundError(f"Khong tim thay cap anh LR-HR tai {lr_dir} / {hr_dir}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        lr_p, hr_p = self.pairs[idx]
        lr = read_rgb_u8(lr_p)
        hr = read_rgb_u8(hr_p)

        if self.lr_patch_size is not None:
            p = self.lr_patch_size
            lh, lw = lr.shape[:2]
            top = random.randint(0, lh - p)
            left = random.randint(0, lw - p)
            lr = lr[top : top + p, left : left + p]
            hr = hr[
                top * self.scale : (top + p) * self.scale,
                left * self.scale : (left + p) * self.scale,
            ]

        if self.augment:
            if random.random() < 0.5:
                lr = np.ascontiguousarray(lr[:, ::-1])
                hr = np.ascontiguousarray(hr[:, ::-1])
            if random.random() < 0.5:
                lr = np.ascontiguousarray(lr[::-1, :])
                hr = np.ascontiguousarray(hr[::-1, :])
            if random.random() < 0.5:
                k = random.randint(1, 3)
                lr = np.ascontiguousarray(np.rot90(lr, k))
                hr = np.ascontiguousarray(np.rot90(hr, k))

        lr_t = torch.from_numpy(lr.astype(np.float32) / 255.0).permute(2, 0, 1)
        hr_t = torch.from_numpy(hr.astype(np.float32) / 255.0).permute(2, 0, 1)
        return {"lr": lr_t, "hr": hr_t, "name": lr_p.name}


class ResBlock(nn.Module):
    def __init__(self, n_feats: int = 64, res_scale: float = 0.1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, padding=1, bias=True),
        )
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class EDSR(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        n_feats: int = 64,
        n_blocks: int = 8,
        scale: int = 4,
        res_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.head = nn.Conv2d(in_channels, n_feats, 3, padding=1, bias=True)
        body: List[nn.Module] = [ResBlock(n_feats, res_scale) for _ in range(n_blocks)]
        body.append(nn.Conv2d(n_feats, n_feats, 3, padding=1, bias=True))
        self.body = nn.Sequential(*body)

        up: List[nn.Module] = []
        for _ in range(int(round(math.log2(scale)))):
            up.append(nn.Conv2d(n_feats, n_feats * 4, 3, padding=1, bias=True))
            up.append(nn.PixelShuffle(2))
        self.upsample = nn.Sequential(*up)
        self.final = nn.Conv2d(n_feats, out_channels, 3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sfe = self.head(x)
        dfe = self.body(sfe) + sfe
        return self.final(self.upsample(dfe))


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps))


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = ((pred - target) ** 2).mean().item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


class SSIMMetric(nn.Module):
    def __init__(self, kernel_size: int = 11, sigma: float = 1.5, channels: int = 3) -> None:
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
        mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        s1_sq = torch.clamp(F.conv2d(x * x, w, padding=self.pad, groups=self.channels) - mu1_sq, min=0.0)
        s2_sq = torch.clamp(F.conv2d(y * y, w, padding=self.pad, groups=self.channels) - mu2_sq, min=0.0)
        s12 = F.conv2d(x * y, w, padding=self.pad, groups=self.channels) - mu12
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        num = (2.0 * mu12 + c1) * (2.0 * s12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2)
        return float((num / den).mean().item())


@torch.no_grad()
def evaluate(
    model: Optional[EDSR],
    loader: DataLoader,
    ssim_fn: SSIMMetric,
    device: torch.device,
    scale: int,
    export_img_dir: Optional[Path] = None,
) -> Tuple[float, float, float, List[Dict[str, object]], List[str]]:
    if model is not None:
        model.eval()
    if export_img_dir is not None:
        export_img_dir.mkdir(parents=True, exist_ok=True)

    psnr_sum = 0.0
    ssim_sum = 0.0
    infer_ms: List[float] = []
    records: List[Dict[str, object]] = []
    stems: List[str] = []

    for i, batch in enumerate(loader):
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        name = str(batch["name"][0])

        if model is None:
            sr = F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            dt_ms = 0.0
        else:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            sr = model(lr).clamp(0.0, 1.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if i >= 2:
                infer_ms.append(dt_ms)

        p_val = compute_psnr(sr, hr)
        s_val = ssim_fn(sr, hr)
        psnr_sum += p_val
        ssim_sum += s_val
        stem = Path(name).stem
        stems.append(stem)
        records.append({"name": name, "psnr": p_val, "ssim": s_val})

        if export_img_dir is not None:
            save_sr_png(sr, export_img_dir / f"{stem}.png")

    n = max(len(records), 1)
    avg_ms = sum(infer_ms) / max(len(infer_ms), 1)
    return psnr_sum / n, ssim_sum / n, avg_ms, records, stems


def plot_curves(csv_path: Path, out_path: Path, bic_p: float, bic_s: float) -> None:
    ep_all, losses, ep_val, v_p, v_s = [], [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ep = int(row["epoch"])
            ep_all.append(ep)
            losses.append(float(row["train_loss"]))
            if row["val_psnr"].strip() != "":
                ep_val.append(ep)
                v_p.append(float(row["val_psnr"]))
                v_s.append(float(row["val_ssim"]))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    axes[0].plot(ep_all, losses, linewidth=2, label="Charbonnier")
    axes[0].set_title("Training Loss (EDSR-8)")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    if ep_val:
        axes[1].plot(ep_val, v_p, marker="o", markersize=3, label="EDSR-8")
        axes[1].axhline(bic_p, color="tab:red", linestyle="--", label="Bicubic")
        axes[1].legend()
    axes[1].set_title("Val PSNR (dB)")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)

    if ep_val:
        axes[2].plot(ep_val, v_s, marker="o", markersize=3, label="EDSR-8")
        axes[2].axhline(bic_s, color="tab:red", linestyle="--", label="Bicubic")
        axes[2].legend()
    axes[2].set_title("Val SSIM")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def write_yolo_yaml(ref_yaml: Path, export_root: Path, data_root: Path) -> Path:
    ref_cfg = yaml.safe_load(ref_yaml.read_text(encoding="utf-8"))
    names = ref_cfg["names"]
    nc = int(ref_cfg.get("nc", len(names)))
    out_cfg = {
        "path": export_root.resolve().as_posix(),
        "train": (data_root / "hr" / "images" / "train").resolve().as_posix(),
        "val": (data_root / "hr" / "images" / "val").resolve().as_posix(),
        "test": (export_root / "images" / "test").resolve().as_posix(),
        "nc": nc,
        "names": names,
    }
    out_yaml = export_root / "data.yaml"
    out_yaml.write_text(
        yaml.safe_dump(out_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return out_yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & Eval EDSR-8 baseline (RGB-only)")
    p.add_argument("--data_root", type=str, default=r"data\processed")
    p.add_argument("--lr_variant", type=str, default="lr_x4")
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--n_feats", type=int, default=64)
    p.add_argument("--n_blocks", type=int, default=8)
    p.add_argument("--lr_patch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--val_every", type=int, default=2)
    p.add_argument("--out_dir", type=str, default=r"outputs\esrpcb\edsr8_x4")
    p.add_argument("--export_dir", type=str, default=r"data\processed\edsr8_x4")
    p.add_argument("--ref_yaml", type=str, default=r"configs\pcb_hr.yaml")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    export_root = Path(args.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = RGBPairDataset(
        data_root / args.lr_variant / "images" / "train",
        data_root / "hr" / "images" / "train",
        scale=args.scale,
        lr_patch_size=args.lr_patch_size,
        augment=True,
    )
    val_ds = RGBPairDataset(
        data_root / args.lr_variant / "images" / "val",
        data_root / "hr" / "images" / "val",
        scale=args.scale,
        lr_patch_size=None,
        augment=False,
    )
    test_ds = RGBPairDataset(
        data_root / args.lr_variant / "images" / "test",
        data_root / "hr" / "images" / "test",
        scale=args.scale,
        lr_patch_size=None,
        augment=False,
    )

    val_workers = min(2, args.num_workers)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=val_workers)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    model = EDSR(n_feats=args.n_feats, n_blocks=args.n_blocks, scale=args.scale).to(device)
    params = sum(p.numel() for p in model.parameters())
    ssim_fn = SSIMMetric().to(device)
    criterion = CharbonnierLoss(eps=1e-8)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    print(f"Thiet bi : {device} | AMP: off")
    print(f"Model    : EDSR-{args.n_blocks} | n_feats={args.n_feats} | params={params:,}")
    print(f"Dataset  : train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)} | variant={args.lr_variant}")

    bic_val_p, bic_val_s, _, _, _ = evaluate(None, val_loader, ssim_fn, device, args.scale)
    print(f"Baseline Bicubic (val): PSNR={bic_val_p:.2f} dB | SSIM={bic_val_s:.4f}")

    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    metrics_csv = out_dir / "metrics.csv"

    if not args.eval_only:
        start_ep = 1
        best_psnr = -1.0
        if args.resume:
            ck = torch.load(args.resume, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state"])
            optimizer.load_state_dict(ck["optimizer_state"])
            scheduler.load_state_dict(ck["scheduler_state"])
            best_psnr = float(ck["best_psnr"])
            start_ep = int(ck["epoch"]) + 1
            print(f"Resume tu {args.resume} (epoch={start_ep}, best={best_psnr:.2f} dB)")

        cfg = dict(vars(args))
        cfg.update(
            {
                "params": params,
                "bicubic_val_psnr": round(bic_val_p, 4),
                "bicubic_val_ssim": round(bic_val_s, 5),
            }
        )
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        if not metrics_csv.exists() or not args.resume:
            with metrics_csv.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["epoch", "train_loss", "val_psnr", "val_ssim", "lr", "sec"])

        for ep in range(start_ep, args.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            loss_sum = 0.0
            for batch in train_loader:
                lr_t = batch["lr"].to(device, non_blocking=True)
                hr_t = batch["hr"].to(device, non_blocking=True)
                optimizer.zero_grad()
                sr_t = model(lr_t)
                loss = criterion(sr_t, hr_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                loss_sum += loss.item()
            avg_loss = loss_sum / max(len(train_loader), 1)
            cur_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            v_p_str = ""
            v_s_str = ""
            tag = ""
            do_val = (ep % args.val_every == 0) or (ep == args.epochs)
            if do_val:
                vp, vs, _, _, _ = evaluate(model, val_loader, ssim_fn, device, args.scale)
                v_p_str = f"{vp:.4f}"
                v_s_str = f"{vs:.5f}"
                if vp > best_psnr:
                    best_psnr = vp
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "optimizer_state": optimizer.state_dict(),
                            "scheduler_state": scheduler.state_dict(),
                            "epoch": ep,
                            "best_psnr": best_psnr,
                            "args": vars(args),
                        },
                        best_path,
                    )
                    tag = " *BEST*"

            dt = time.perf_counter() - t0
            with metrics_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [ep, f"{avg_loss:.6f}", v_p_str, v_s_str, f"{cur_lr:.2e}", f"{dt:.1f}"]
                )
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "epoch": ep,
                    "best_psnr": best_psnr,
                    "args": vars(args),
                },
                last_path,
            )

            if do_val:
                print(
                    f"Ep {ep:03d}/{args.epochs:03d} | loss={avg_loss:.5f} | "
                    f"val PSNR={float(v_p_str):.2f} dB ({float(v_p_str) - bic_val_p:+.2f}) "
                    f"SSIM={float(v_s_str):.4f} | lr={cur_lr:.1e} | {dt:.1f}s{tag}"
                )
            else:
                print(
                    f"Ep {ep:03d}/{args.epochs:03d} | loss={avg_loss:.5f} | "
                    f"lr={cur_lr:.1e} | {dt:.1f}s"
                )

        plot_curves(metrics_csv, out_dir / "learning_curves.png", bic_val_p, bic_val_s)

    if not best_path.exists():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {best_path}")

    best_ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model_state"])
    print(f"\nDang danh gia va xuat tap 'test' tu {best_path} (epoch={best_ck.get('epoch', '?')})...")

    bic_test_p, bic_test_s, _, bic_recs, _ = evaluate(None, test_loader, ssim_fn, device, args.scale)
    sr_test_p, sr_test_s, avg_ms, sr_recs, stems = evaluate(
        model, test_loader, ssim_fn, device, args.scale, export_root / "images" / "test"
    )

    lbl_src = data_root / "hr" / "labels" / "test"
    lbl_dst = export_root / "labels" / "test"
    lbl_dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for stem in stems:
        src = lbl_src / f"{stem}.txt"
        if src.exists():
            shutil.copy2(src, lbl_dst / src.name)
            copied += 1

    out_yaml = write_yolo_yaml(Path(args.ref_yaml), export_root, data_root)

    with (out_dir / "test_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "bic_psnr", "edsr_psnr", "delta_psnr", "bic_ssim", "edsr_ssim", "delta_ssim"])
        for br, sr in zip(bic_recs, sr_recs):
            dp = float(sr["psnr"]) - float(br["psnr"])
            ds = float(sr["ssim"]) - float(br["ssim"])
            w.writerow(
                [
                    sr["name"],
                    f"{float(br['psnr']):.4f}",
                    f"{float(sr['psnr']):.4f}",
                    f"{dp:+.4f}",
                    f"{float(br['ssim']):.5f}",
                    f"{float(sr['ssim']):.5f}",
                    f"{ds:+.5f}",
                ]
            )

    summary = {
        "model": f"EDSR-{args.n_blocks}",
        "lr_variant": args.lr_variant,
        "best_epoch": best_ck.get("epoch"),
        "params": params,
        "num_images": len(stems),
        "bicubic_psnr": round(bic_test_p, 4),
        "bicubic_ssim": round(bic_test_s, 5),
        "edsr_psnr": round(sr_test_p, 4),
        "edsr_ssim": round(sr_test_s, 5),
        "delta_psnr": round(sr_test_p - bic_test_p, 4),
        "delta_ssim": round(sr_test_s - bic_test_s, 5),
        "avg_infer_ms": round(avg_ms, 2),
        "data_yaml": str(out_yaml.resolve()),
    }
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "test_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    print(f"\n=== Ket qua EDSR-{args.n_blocks} 'test' ({len(stems)} anh, {copied} nhan) ===")
    print(f"Bicubic : PSNR = {bic_test_p:.2f} dB | SSIM = {bic_test_s:.4f}")
    print(
        f"EDSR-{args.n_blocks}  : PSNR = {sr_test_p:.2f} dB ({sr_test_p - bic_test_p:+.2f}) | "
        f"SSIM = {sr_test_s:.4f} ({sr_test_s - bic_test_s:+.4f})"
    )
    print(f"Toc do  : {avg_ms:.2f} ms/anh ({1000.0 / max(avg_ms, 1e-3):.1f} FPS)")
    print(f"YAML    : {out_yaml.resolve()}")


if __name__ == "__main__":
    main()