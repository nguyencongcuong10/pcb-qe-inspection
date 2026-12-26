import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = ((pred - target) ** 2).mean().item()
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def compute_psnr_np(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float32) - target.astype(np.float32)) ** 2))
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


def save_rgb_png(rgb_u8: np.ndarray, out_file: Path) -> None:
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_file), bgr)


def tensor_to_u8(t: torch.Tensor) -> np.ndarray:
    arr = t[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)


def u8_to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)


def write_yolo_yaml(ref_yaml: Path, bic_root: Path, data_root: Path) -> Path:
    ref_cfg = yaml.safe_load(ref_yaml.read_text(encoding="utf-8"))
    names = ref_cfg["names"]
    nc = int(ref_cfg.get("nc", len(names)))
    out_cfg = {
        "path": bic_root.resolve().as_posix(),
        "train": (data_root / "hr" / "images" / "train").resolve().as_posix(),
        "val": (data_root / "hr" / "images" / "val").resolve().as_posix(),
        "test": (bic_root / "images" / "test").resolve().as_posix(),
        "nc": nc,
        "names": names,
    }
    out_yaml = bic_root / "data.yaml"
    out_yaml.write_text(
        yaml.safe_dump(out_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return out_yaml


def compute_crop_box(
    xc: float,
    yc: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
    pad_factor: float = 3.0,
    min_side: int = 96,
    max_side: int = 192,
) -> Tuple[int, int, int, int]:
    side = int(round(max(bw * img_w, bh * img_h) * pad_factor))
    side = max(min_side, min(max_side, side))
    side = min(side, img_w, img_h)
    x1 = int(round(xc * img_w - side / 2.0))
    y1 = int(round(yc * img_h - side / 2.0))
    x1 = max(0, min(x1, img_w - side))
    y1 = max(0, min(y1, img_h - side))
    return x1, y1, x1 + side, y1 + side


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Xuat anh Bicubic x4 test + anh crop phong to vet loi")
    p.add_argument("--data_root", type=str, default=r"data\processed")
    p.add_argument("--lr_variant", type=str, default="lr_x4")
    p.add_argument("--sr_dir", type=str, default=r"data\processed\sr_sft_canny_x4\images\test")
    p.add_argument("--per_img_csv", type=str, default=r"outputs\esrpcb\sft_canny_x4\test_per_image.csv")
    p.add_argument("--out_bic_root", type=str, default=r"data\processed\bicubic_x4")
    p.add_argument("--out_dir", type=str, default=r"outputs\esrpcb\sft_canny_x4")
    p.add_argument("--ref_yaml", type=str, default=r"configs\pcb_hr.yaml")
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--pick", type=str, default="p75", choices=["p75", "median", "max"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    lr_dir = data_root / args.lr_variant / "images" / "test"
    hr_dir = data_root / "hr" / "images" / "test"
    lbl_dir = data_root / "hr" / "labels" / "test"
    sr_dir = Path(args.sr_dir)
    bic_root = Path(args.out_bic_root)
    bic_img_dir = bic_root / "images" / "test"
    bic_lbl_dir = bic_root / "labels" / "test"
    out_dir = Path(args.out_dir)
    crop_dir = out_dir / "defect_zoom_crops"

    bic_img_dir.mkdir(parents=True, exist_ok=True)
    bic_lbl_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ssim_fn = SSIMMetric().to(device)

    lr_paths = sorted(p for p in lr_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not lr_paths:
        raise FileNotFoundError(f"Khong tim thay anh trong: {lr_dir}")

    print(f"[1/2] Dang xuat {len(lr_paths)} anh Bicubic x{args.scale} ({device})...")
    psnrs: List[float] = []
    ssims: List[float] = []
    copied = 0
    stems: List[str] = []

    for lr_p in lr_paths:
        stem = lr_p.stem
        hr_p = find_image(hr_dir, stem)
        if hr_p is None:
            continue
        lr_u8 = read_rgb_u8(lr_p)
        hr_u8 = read_rgb_u8(hr_p)
        lr_t = u8_to_tensor(lr_u8, device)
        hr_t = u8_to_tensor(hr_u8, device)

        bic_t = F.interpolate(
            lr_t, scale_factor=args.scale, mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
        if bic_t.shape[-2:] != hr_t.shape[-2:]:
            bic_t = F.interpolate(
                bic_t, size=hr_t.shape[-2:], mode="bicubic", align_corners=False
            ).clamp(0.0, 1.0)

        psnrs.append(compute_psnr(bic_t, hr_t))
        ssims.append(ssim_fn(bic_t, hr_t))
        save_rgb_png(tensor_to_u8(bic_t), bic_img_dir / f"{stem}.png")

        src_lbl = lbl_dir / f"{stem}.txt"
        if src_lbl.exists():
            shutil.copy2(src_lbl, bic_lbl_dir / src_lbl.name)
            copied += 1
        stems.append(stem)

    bic_psnr = sum(psnrs) / max(len(psnrs), 1)
    bic_ssim = sum(ssims) / max(len(ssims), 1)
    bic_yaml = write_yolo_yaml(Path(args.ref_yaml), bic_root, data_root)
    bic_sum = {
        "lr_variant": args.lr_variant,
        "num_images": len(psnrs),
        "bicubic_psnr": round(bic_psnr, 4),
        "bicubic_ssim": round(bic_ssim, 5),
        "labels_copied": copied,
        "data_yaml": str(bic_yaml.resolve()),
    }
    (out_dir / "bicubic_test_summary.json").write_text(
        json.dumps(bic_sum, indent=2), encoding="utf-8"
    )
    print(f"Bicubic test: PSNR = {bic_psnr:.2f} dB | SSIM = {bic_ssim:.4f} | {len(stems)} anh, {copied} nhan")
    print(f"Da tao YAML : {bic_yaml.resolve()}")

    print(f"\n[2/2] Dang tao anh crop phong to sat vet loi (pick={args.pick})...")
    ref_cfg = yaml.safe_load(Path(args.ref_yaml).read_text(encoding="utf-8"))
    raw_names = ref_cfg["names"]
    names: Dict[int, str] = (
        {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, dict)
        else {i: str(v) for i, v in enumerate(raw_names)}
    )

    delta_map: Dict[str, float] = {}
    csv_path = Path(args.per_img_csv)
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                delta_map[Path(row["name"]).stem] = float(row["delta_psnr"])

    by_class: Dict[int, List[Tuple[float, str, float, float, float, float]]] = {
        cid: [] for cid in names
    }
    for stem in stems:
        lbl_p = lbl_dir / f"{stem}.txt"
        sr_p = find_image(sr_dir, stem)
        if not lbl_p.exists() or sr_p is None:
            continue
        d_psnr = delta_map.get(stem, 0.0)
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            if cid in by_class:
                by_class[cid].append((d_psnr, stem, xc, yc, bw, bh))

    selected: List[Dict[str, object]] = []
    for cid in sorted(names):
        cands = by_class[cid]
        if not cands:
            continue
        cands.sort(key=lambda x: x[0])
        if args.pick == "max":
            chosen = cands[-1]
        elif args.pick == "median":
            chosen = cands[len(cands) // 2]
        else:
            chosen = cands[int(0.75 * (len(cands) - 1))]

        d_full, stem, xc, yc, bw, bh = chosen
        bic_u8 = read_rgb_u8(bic_img_dir / f"{stem}.png")
        sr_u8 = read_rgb_u8(find_image(sr_dir, stem))  # type: ignore[arg-type]
        hr_u8 = read_rgb_u8(find_image(hr_dir, stem))  # type: ignore[arg-type]
        h, w = hr_u8.shape[:2]

        x1, y1, x2, y2 = compute_crop_box(xc, yc, bw, bh, w, h)
        bic_c = bic_u8[y1:y2, x1:x2]
        sr_c = sr_u8[y1:y2, x1:x2]
        hr_c = hr_u8[y1:y2, x1:x2]

        b_f = bic_c.astype(np.float32) / 255.0
        s_f = sr_c.astype(np.float32) / 255.0
        h_f = hr_c.astype(np.float32) / 255.0
        b_psnr = compute_psnr_np(b_f, h_f)
        s_psnr = compute_psnr_np(s_f, h_f)

        pad = 3.0
        side_x, side_y = x2 - x1, y2 - y1
        bx1 = max(0.0, (xc - bw / 2.0) * w - x1 - pad)
        by1 = max(0.0, (yc - bh / 2.0) * h - y1 - pad)
        bx2 = min(float(side_x - 1), (xc + bw / 2.0) * w - x1 + pad)
        by2 = min(float(side_y - 1), (yc + bh / 2.0) * h - y1 + pad)
        rect_info = (bx1, by1, max(1.0, bx2 - bx1), max(1.0, by2 - by1))

        cname = names[cid]
        ind_path = crop_dir / f"zoom_{cid}_{cname}_{stem}.png"
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))
        panels = [
            (bic_c, f"Bicubic ({b_psnr:.2f} dB)"),
            (sr_c, f"ESRPCB ({s_psnr:.2f} dB | {s_psnr - b_psnr:+.2f})"),
            (hr_c, f"HR Ground Truth\n{cname} | {stem}"),
        ]
        for ax, (img, title) in zip(axes, panels):
            ax.imshow(img, interpolation="nearest")
            rect = patches.Rectangle(
                (rect_info[0], rect_info[1]),
                rect_info[2],
                rect_info[3],
                linewidth=1.6,
                linestyle="--",
                edgecolor="#FFD400",
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(ind_path, dpi=180)
        plt.close(fig)

        selected.append(
            {
                "class_id": cid,
                "class_name": cname,
                "stem": stem,
                "crop_box": f"[{x1},{y1},{x2},{y2}]",
                "full_delta_psnr": round(d_full, 4),
                "bic_crop_psnr": round(b_psnr, 4),
                "sr_crop_psnr": round(s_psnr, 4),
                "delta_crop_psnr": round(s_psnr - b_psnr, 4),
                "file": ind_path.name,
                "panels": panels,
                "rect": rect_info,
            }
        )

    if selected:
        rows = len(selected)
        fig, axes = plt.subplots(rows, 3, figsize=(10.5, 3.2 * rows))
        if rows == 1:
            axes = np.expand_dims(axes, axis=0)
        for r, item in enumerate(selected):
            rect_info = item["rect"]
            for c, (img, title) in enumerate(item["panels"]):  # type: ignore[arg-type]
                ax = axes[r, c]
                ax.imshow(img, interpolation="nearest")
                rect = patches.Rectangle(
                    (rect_info[0], rect_info[1]),  # type: ignore[index]
                    rect_info[2],  # type: ignore[index]
                    rect_info[3],  # type: ignore[index]
                    linewidth=1.4,
                    linestyle="--",
                    edgecolor="#FFD400",
                    facecolor="none",
                )
                ax.add_patch(rect)
                ax.set_title(title, fontsize=9)
                ax.axis("off")
        grid_path = crop_dir / "defect_zoom_grid.png"
        plt.tight_layout()
        plt.savefig(grid_path, dpi=160)
        plt.close(fig)

        sum_csv = crop_dir / "defect_zoom_summary.csv"
        fieldnames = [
            "class_id",
            "class_name",
            "stem",
            "crop_box",
            "full_delta_psnr",
            "bic_crop_psnr",
            "sr_crop_psnr",
            "delta_crop_psnr",
            "file",
        ]
        with sum_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for item in selected:
                writer.writerow({k: item[k] for k in fieldnames})

        print(f"Da luu {len(selected)} anh crop don + luoi tong hop: {grid_path}")
        print(f"Da luu bang chi so crop: {sum_csv}")


if __name__ == "__main__":
    main()