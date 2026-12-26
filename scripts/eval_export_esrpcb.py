import argparse
import csv
import json
import math
import shutil
import sys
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.dataset_sr import PCBEdgeSRDataset
from models.esrpcb import ESRPCB, count_parameters


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = ((pred - target) ** 2).mean().item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


class SSIMMetric(nn.Module):
    """Tinh SSIM tren GPU (khop cong thuc voi train_esrpcb.py)."""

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


def plot_learning_curves(
    csv_path: Path,
    out_path: Path,
    bic_psnr: Optional[float] = None,
    bic_ssim: Optional[float] = None,
) -> bool:
    if not csv_path.exists():
        return False

    ep_all: List[int] = []
    tot: List[float] = []
    charb: List[float] = []
    edge: List[float] = []
    aux: List[float] = []
    ep_val: List[int] = []
    v_psnr: List[float] = []
    v_ssim: List[float] = []

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = int(row["epoch"])
            ep_all.append(ep)
            tot.append(float(row["train_total"]))
            charb.append(float(row["train_charb"]))
            edge.append(float(row["train_edge"]))
            aux.append(float(row["train_aux"]))
            if row["val_psnr"].strip() != "":
                ep_val.append(ep)
                v_psnr.append(float(row["val_psnr"]))
                v_ssim.append(float(row["val_ssim"]))

    if not ep_all:
        return False

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    axes[0].plot(ep_all, tot, label="total", linewidth=2)
    axes[0].plot(ep_all, charb, label="charb")
    axes[0].plot(ep_all, edge, label="sobel_edge")
    if max(aux) > 0.0:
        axes[0].plot(ep_all, aux, label="aux_bce", alpha=0.8)
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    if ep_val:
        axes[1].plot(ep_val, v_psnr, marker="o", markersize=3, label="ESRPCB")
        if bic_psnr is not None:
            axes[1].axhline(
                bic_psnr, color="tab:red", linestyle="--", label="Bicubic"
            )
        axes[1].legend()
    axes[1].set_title("Val PSNR (dB)")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)

    if ep_val:
        axes[2].plot(ep_val, v_ssim, marker="o", markersize=3, label="ESRPCB")
        if bic_ssim is not None:
            axes[2].axhline(
                bic_ssim, color="tab:red", linestyle="--", label="Bicubic"
            )
        axes[2].legend()
    axes[2].set_title("Val SSIM")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def save_sr_png(sr_tensor: torch.Tensor, out_file: Path) -> None:
    arr = sr_tensor[0].permute(1, 2, 0).cpu().numpy()
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_file), bgr)


def find_label_dir(
    data_root: Path, lr_variant: str, split: str
) -> Optional[Path]:
    candidates = [
        data_root / "hr" / "labels" / split,
        data_root / lr_variant / "labels" / split,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return cand
    return None


def copy_labels_for_stems(
    label_dir: Optional[Path], out_lbl_dir: Path, stems: List[str]
) -> int:
    if label_dir is None:
        return 0
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for stem in stems:
        src = label_dir / f"{stem}.txt"
        if src.exists():
            shutil.copy2(src, out_lbl_dir / src.name)
            copied += 1
    return copied


def pick_compare_indices(records: List[Dict[str, object]]) -> List[int]:
    n = len(records)
    if n == 0:
        return []
    ranked = sorted(range(n), key=lambda i: float(records[i]["delta_psnr"]))
    if n <= 4:
        return list(reversed(ranked))
    picks = [ranked[-1], ranked[int(0.75 * (n - 1))], ranked[n // 2], ranked[0]]
    seen = set()
    uniq: List[int] = []
    for idx in picks:
        if idx not in seen:
            seen.add(idx)
            uniq.append(idx)
    return uniq


@torch.no_grad()
def save_compare_grid(
    model: ESRPCB,
    ds: PCBEdgeSRDataset,
    records: List[Dict[str, object]],
    indices: List[int],
    device: torch.device,
    scale: int,
    out_path: Path,
) -> None:
    if not indices:
        return
    rows = len(indices)
    fig, axes = plt.subplots(rows, 5, figsize=(17, 3.3 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, idx in enumerate(indices):
        sample = ds[idx]
        rec = records[idx]
        lr = sample["lr"].unsqueeze(0).to(device)
        edge = sample["edge"].unsqueeze(0).to(device)
        hr = sample["hr"].unsqueeze(0).to(device)

        bic = F.interpolate(
            lr, scale_factor=scale, mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
        sr = model(lr, edge).clamp(0.0, 1.0)

        bic_np = bic[0].permute(1, 2, 0).cpu().numpy()
        sr_np = sr[0].permute(1, 2, 0).cpu().numpy()
        hr_np = hr[0].permute(1, 2, 0).cpu().numpy()

        err_bic = np.abs(bic_np - hr_np).mean(axis=2)
        err_sr = np.abs(sr_np - hr_np).mean(axis=2)
        vmax = float(
            np.percentile(np.concatenate([err_bic.ravel(), err_sr.ravel()]), 99)
        )
        vmax = max(vmax, 1e-4)

        b_psnr = float(rec["bic_psnr"])
        s_psnr = float(rec["sr_psnr"])
        d_psnr = float(rec["delta_psnr"])
        name = str(rec["name"])

        axes[r, 0].imshow(bic_np)
        axes[r, 0].set_title(f"Bicubic ({b_psnr:.2f} dB)\n{name}", fontsize=9)
        axes[r, 1].imshow(sr_np)
        axes[r, 1].set_title(
            f"ESRPCB ({s_psnr:.2f} dB | {d_psnr:+.2f})", fontsize=9
        )
        axes[r, 2].imshow(hr_np)
        axes[r, 2].set_title("HR Ground Truth", fontsize=9)
        axes[r, 3].imshow(err_bic, cmap="inferno", vmin=0.0, vmax=vmax)
        axes[r, 3].set_title("|Bicubic - HR|", fontsize=9)
        axes[r, 4].imshow(err_sr, cmap="inferno", vmin=0.0, vmax=vmax)
        axes[r, 4].set_title("|ESRPCB - HR|", fontsize=9)

        for c in range(5):
            axes[r, c].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_split(
    model: ESRPCB,
    ds: PCBEdgeSRDataset,
    ssim_fn: SSIMMetric,
    device: torch.device,
    scale: int,
    out_img_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, object]], List[str], float]:
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    if out_img_dir is not None:
        out_img_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []
    stems: List[str] = []
    infer_ms: List[float] = []

    for i, batch in enumerate(loader):
        lr = batch["lr"].to(device, non_blocking=True)
        edge = batch["edge"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        name = str(batch["name"][0])

        bic = F.interpolate(
            lr, scale_factor=scale, mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        sr = model(lr, edge).clamp(0.0, 1.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Bo qua 2 anh dau (GPU warmup) khi tinh toc do trung binh
        if i >= 2:
            infer_ms.append(dt_ms)

        bic_psnr = compute_psnr(bic, hr)
        bic_ssim = ssim_fn(bic, hr)
        sr_psnr = compute_psnr(sr, hr)
        sr_ssim = ssim_fn(sr, hr)

        records.append(
            {
                "name": name,
                "bic_psnr": bic_psnr,
                "bic_ssim": bic_ssim,
                "sr_psnr": sr_psnr,
                "sr_ssim": sr_ssim,
                "delta_psnr": sr_psnr - bic_psnr,
                "delta_ssim": sr_ssim - bic_ssim,
            }
        )

        stem = Path(name).stem
        stems.append(stem)
        if out_img_dir is not None:
            save_sr_png(sr, out_img_dir / f"{stem}.png")

    avg_ms = sum(infer_ms) / max(len(infer_ms), 1)
    return records, stems, avg_ms


@torch.no_grad()
def export_split_only(
    model: ESRPCB,
    ds: PCBEdgeSRDataset,
    device: torch.device,
    out_img_dir: Path,
) -> List[str]:
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    out_img_dir.mkdir(parents=True, exist_ok=True)
    stems: List[str] = []
    for batch in loader:
        lr = batch["lr"].to(device, non_blocking=True)
        edge = batch["edge"].to(device, non_blocking=True)
        name = str(batch["name"][0])
        sr = model(lr, edge).clamp(0.0, 1.0)
        stem = Path(name).stem
        stems.append(stem)
        save_sr_png(sr, out_img_dir / f"{stem}.png")
    return stems


def write_yolo_yaml(
    ref_yaml: Path,
    export_root: Path,
    data_root: Path,
    exported_splits: List[str],
    out_yaml: Path,
) -> bool:
    try:
        import yaml
    except ImportError:
        print("[Canh bao] Chua co pyyaml, bo qua buoc tao data.yaml.")
        return False

    if not ref_yaml.exists():
        print(f"[Canh bao] Khong thay ref_yaml: {ref_yaml}")
        return False

    ref_cfg = yaml.safe_load(ref_yaml.read_text(encoding="utf-8"))
    if not isinstance(ref_cfg, dict) or "names" not in ref_cfg:
        print("[Canh bao] ref_yaml khong co truong 'names', bo qua data.yaml.")
        return False

    def split_path(sp: str) -> str:
        if sp in exported_splits:
            return str((export_root / "images" / sp).resolve())
        fallback = data_root / "hr" / "images" / sp
        if fallback.exists():
            return str(fallback.resolve())
        return str((export_root / "images" / exported_splits[0]).resolve())

    names = ref_cfg["names"]
    nc = int(ref_cfg.get("nc", len(names)))
    out_cfg = {
        "path": str(export_root.resolve()),
        "train": split_path("train"),
        "val": split_path("val"),
        "test": split_path("test"),
        "nc": nc,
        "names": names,
    }
    out_yaml.write_text(
        yaml.safe_dump(out_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Danh gia ESRPCB va xuat anh SR cho YOLO11s"
    )
    p.add_argument(
        "--ckpt",
        type=str,
        default=r"outputs\esrpcb\sft_canny_x4\best.pt",
    )
    p.add_argument("--data_root", type=str, default=r"data\processed")
    p.add_argument("--lr_variant", type=str, default="")
    p.add_argument(
        "--eval_split",
        type=str,
        default="test",
        choices=["val", "test"],
    )
    p.add_argument(
        "--export_splits",
        type=str,
        nargs="*",
        default=["test"],
    )
    p.add_argument("--export_dir", type=str, default="")
    p.add_argument("--ref_yaml", type=str, default="")
    p.add_argument("--no_labels", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Khong tim thay checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ck_args = ckpt.get("args", {})

    scale = int(ck_args.get("scale", 4))
    edge_mode = str(ck_args.get("edge_mode", "canny"))
    edge_fusion = str(ck_args.get("edge_fusion", "sft"))
    use_aux_edge = bool(ck_args.get("use_aux_edge", False))
    n_feats = int(ck_args.get("n_feats", 64))
    edge_feats = int(ck_args.get("edge_feats", 32))
    num_blocks = int(ck_args.get("num_blocks", 8))
    lr_variant = args.lr_variant or str(ck_args.get("lr_variant", "lr_x4"))
    run_name = str(ck_args.get("run_name", ckpt_path.parent.name))

    run_dir = ckpt_path.parent
    data_root = Path(args.data_root)
    export_splits = list(args.export_splits or [])
    export_root = (
        Path(args.export_dir)
        if args.export_dir
        else data_root / f"sr_{run_name}"
    )

    model = ESRPCB(
        scale=scale,
        n_feats=n_feats,
        edge_feats=edge_feats,
        num_blocks=num_blocks,
        edge_fusion=edge_fusion,
        use_aux_edge=use_aux_edge,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    ssim_fn = SSIMMetric().to(device)

    print(f"Thiet bi   : {device}")
    print(f"Checkpoint : {ckpt_path} (epoch={ckpt.get('epoch', '?')})")
    print(
        f"Model      : fusion={edge_fusion} | aux={use_aux_edge} | "
        f"edge={edge_mode} | params={count_parameters(model):,}"
    )
    print(f"Variant    : {lr_variant} | scale=x{scale}")

    bic_val_p = bic_val_s = None
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        bic_val_p = cfg.get("bicubic_val_psnr")
        bic_val_s = cfg.get("bicubic_val_ssim")

    curve_path = run_dir / "learning_curves.png"
    if plot_learning_curves(
        run_dir / "metrics.csv", curve_path, bic_val_p, bic_val_s
    ):
        print(f"Da luu bieu do hoi tu: {curve_path}")

    eval_sp = args.eval_split
    eval_ds = PCBEdgeSRDataset(
        lr_dir=data_root / lr_variant / "images" / eval_sp,
        hr_dir=data_root / "hr" / "images" / eval_sp,
        scale=scale,
        edge_mode=edge_mode,
        lr_patch_size=None,
        augment=False,
    )

    do_export_eval = eval_sp in export_splits
    eval_out_dir = export_root / "images" / eval_sp if do_export_eval else None
    print(
        f"\nDang danh gia tren tap '{eval_sp}' ({len(eval_ds)} anh)..."
    )
    records, stems, avg_ms = evaluate_split(
        model, eval_ds, ssim_fn, device, scale, eval_out_dir
    )

    if do_export_eval and not args.no_labels:
        lbl_dir = find_label_dir(data_root, lr_variant, eval_sp)
        copied = copy_labels_for_stems(
            lbl_dir, export_root / "labels" / eval_sp, stems
        )
        print(f"Da xuat {len(stems)} anh SR + {copied} nhan ({eval_sp})")

    n = max(len(records), 1)
    bic_psnr = sum(float(r["bic_psnr"]) for r in records) / n
    bic_ssim = sum(float(r["bic_ssim"]) for r in records) / n
    sr_psnr = sum(float(r["sr_psnr"]) for r in records) / n
    sr_ssim = sum(float(r["sr_ssim"]) for r in records) / n
    delta_psnr = sr_psnr - bic_psnr
    delta_ssim = sr_ssim - bic_ssim

    per_img_csv = run_dir / f"{eval_sp}_per_image.csv"
    with per_img_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "name",
                "bic_psnr",
                "sr_psnr",
                "delta_psnr",
                "bic_ssim",
                "sr_ssim",
                "delta_ssim",
            ]
        )
        for r in records:
            w.writerow(
                [
                    r["name"],
                    f"{float(r['bic_psnr']):.4f}",
                    f"{float(r['sr_psnr']):.4f}",
                    f"{float(r['delta_psnr']):+.4f}",
                    f"{float(r['bic_ssim']):.5f}",
                    f"{float(r['sr_ssim']):.5f}",
                    f"{float(r['delta_ssim']):+.5f}",
                ]
            )

    summary = {
        "run_name": run_name,
        "split": eval_sp,
        "lr_variant": lr_variant,
        "edge_fusion": edge_fusion,
        "edge_mode": edge_mode,
        "use_aux_edge": use_aux_edge,
        "num_images": len(records),
        "params": count_parameters(model),
        "bicubic_psnr": round(bic_psnr, 4),
        "bicubic_ssim": round(bic_ssim, 5),
        "esrpcb_psnr": round(sr_psnr, 4),
        "esrpcb_ssim": round(sr_ssim, 5),
        "delta_psnr": round(delta_psnr, 4),
        "delta_ssim": round(delta_ssim, 5),
        "avg_infer_ms": round(avg_ms, 2),
    }
    sum_json = run_dir / f"{eval_sp}_summary.json"
    sum_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    sum_csv = run_dir / f"{eval_sp}_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    grid_path = run_dir / f"{eval_sp}_compare_grid.png"
    picks = pick_compare_indices(records)
    save_compare_grid(
        model, eval_ds, records, picks, device, scale, grid_path
    )

    print(f"\n=== Ket qua '{eval_sp}' ({len(records)} anh) ===")
    print(f"Bicubic : PSNR = {bic_psnr:.2f} dB | SSIM = {bic_ssim:.4f}")
    print(
        f"ESRPCB  : PSNR = {sr_psnr:.2f} dB ({delta_psnr:+.2f}) | "
        f"SSIM = {sr_ssim:.4f} ({delta_ssim:+.4f})"
    )
    print(f"Toc do  : {avg_ms:.2f} ms/anh ({1000.0 / max(avg_ms, 1e-3):.1f} FPS)")
    print(f"Da luu  : {sum_json}")
    print(f"Da luu  : {per_img_csv}")
    print(f"Da luu  : {grid_path}")

    for sp in export_splits:
        if sp == eval_sp:
            continue
        sp_ds = PCBEdgeSRDataset(
            lr_dir=data_root / lr_variant / "images" / sp,
            hr_dir=data_root / "hr" / "images" / sp,
            scale=scale,
            edge_mode=edge_mode,
            lr_patch_size=None,
            augment=False,
        )
        print(f"\nDang xuat anh SR tap '{sp}' ({len(sp_ds)} anh)...")
        sp_stems = export_split_only(
            model, sp_ds, device, export_root / "images" / sp
        )
        if not args.no_labels:
            lbl_dir = find_label_dir(data_root, lr_variant, sp)
            copied = copy_labels_for_stems(
                lbl_dir, export_root / "labels" / sp, sp_stems
            )
            print(f"Da xuat {len(sp_stems)} anh SR + {copied} nhan ({sp})")

    if export_splits and args.ref_yaml:
        out_yaml = export_root / "data.yaml"
        if write_yolo_yaml(
            Path(args.ref_yaml), export_root, data_root, export_splits, out_yaml
        ):
            print(f"\nDa tao YOLO data.yaml: {out_yaml.resolve()}")


if __name__ == "__main__":
    main()