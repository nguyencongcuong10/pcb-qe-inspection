import random
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class PCBEdgeSRDataset(Dataset):
    """Dataset ghep cap LR - HR va ban do bien (Canny / Sobel) cho bai toan ESRPCB."""

    EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        lr_dir: str | Path,
        hr_dir: str | Path,
        scale: int = 4,
        edge_mode: Literal["canny", "sobel"] = "canny",
        canny_thresholds: Tuple[int, int] = (100, 200),
        sobel_ksize: int = 3,
        lr_patch_size: Optional[int] = None,
        augment: bool = False,
    ) -> None:
        super().__init__()
        self.lr_dir = Path(lr_dir)
        self.hr_dir = Path(hr_dir)
        self.scale = scale
        self.edge_mode = edge_mode
        self.canny_thresholds = canny_thresholds
        self.sobel_ksize = sobel_ksize
        self.lr_patch_size = lr_patch_size
        self.augment = augment

        if self.scale <= 0:
            raise ValueError(f"scale phai > 0, nhan duoc: {self.scale}")
        if self.edge_mode not in ("canny", "sobel"):
            raise ValueError(f"edge_mode chi ho tro 'canny' hoac 'sobel', nhan duoc: {self.edge_mode}")
        if not self.lr_dir.exists():
            raise FileNotFoundError(f"Khong tim thay thu muc LR: {self.lr_dir.resolve()}")
        if not self.hr_dir.exists():
            raise FileNotFoundError(f"Khong tim thay thu muc HR: {self.hr_dir.resolve()}")

        hr_map = {
            p.stem: p
            for p in sorted(self.hr_dir.iterdir())
            if p.is_file() and p.suffix.lower() in self.EXTS
        }
        lr_files = [
            p
            for p in sorted(self.lr_dir.iterdir())
            if p.is_file() and p.suffix.lower() in self.EXTS
        ]

        self.pairs: List[Tuple[Path, Path]] = []
        self.missing_hr = 0
        for lr_path in lr_files:
            hr_path = hr_map.get(lr_path.stem)
            if hr_path is not None:
                self.pairs.append((lr_path, hr_path))
            else:
                self.missing_hr += 1

        if not self.pairs:
            raise ValueError(
                f"Khong ghep duoc cap anh nao giua LR ({len(lr_files)} anh) va HR ({len(hr_map)} anh).\n"
                f"LR: {self.lr_dir}\nHR: {self.hr_dir}"
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def _compute_edge(self, lr_rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(lr_rgb, cv2.COLOR_RGB2GRAY)
        if self.edge_mode == "canny":
            return (
                cv2.Canny(gray, self.canny_thresholds[0], self.canny_thresholds[1]).astype(np.float32)
                / 255.0
            )
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=self.sobel_ksize)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=self.sobel_ksize)
        mag = cv2.magnitude(gx, gy)
        max_val = float(mag.max())
        return mag / max_val if max_val > 1e-6 else mag

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        lr_path, hr_path = self.pairs[idx]

        lr_bgr = cv2.imread(str(lr_path), cv2.IMREAD_COLOR)
        hr_bgr = cv2.imread(str(hr_path), cv2.IMREAD_COLOR)
        if lr_bgr is None:
            raise RuntimeError(f"Khong doc duoc anh LR: {lr_path}")
        if hr_bgr is None:
            raise RuntimeError(f"Khong doc duoc anh HR: {hr_path}")

        lr_rgb = cv2.cvtColor(lr_bgr, cv2.COLOR_BGR2RGB)
        hr_rgb = cv2.cvtColor(hr_bgr, cv2.COLOR_BGR2RGB)

        lr_h, lr_w = lr_rgb.shape[:2]
        hr_h, hr_w = hr_rgb.shape[:2]
        if hr_h != lr_h * self.scale or hr_w != lr_w * self.scale:
            raise ValueError(
                f"Lech ty le x{self.scale} o {lr_path.name}: LR=({lr_h}x{lr_w}), HR=({hr_h}x{hr_w})"
            )

        if self.lr_patch_size is not None:
            p = self.lr_patch_size
            if lr_h < p or lr_w < p:
                raise ValueError(
                    f"Anh {lr_path.name} ({lr_h}x{lr_w}) nho hon lr_patch_size={p}"
                )
            y = random.randint(0, lr_h - p)
            x = random.randint(0, lr_w - p)
            s = self.scale
            lr_rgb = lr_rgb[y : y + p, x : x + p]
            hr_rgb = hr_rgb[y * s : (y + p) * s, x * s : (x + p) * s]

        if self.augment:
            if random.random() < 0.5:
                lr_rgb = np.fliplr(lr_rgb)
                hr_rgb = np.fliplr(hr_rgb)
            if random.random() < 0.5:
                lr_rgb = np.flipud(lr_rgb)
                hr_rgb = np.flipud(hr_rgb)
            k = random.randint(0, 3)
            # Chi xoay 90 do khi anh/patch vuong de DataLoader stack batch on dinh
            if k and lr_rgb.shape[0] == lr_rgb.shape[1]:
                lr_rgb = np.rot90(lr_rgb, k=k)
                hr_rgb = np.rot90(hr_rgb, k=k)

        lr_rgb = np.ascontiguousarray(lr_rgb)
        hr_rgb = np.ascontiguousarray(hr_rgb)
        edge = self._compute_edge(lr_rgb)

        lr_t = torch.from_numpy(lr_rgb).permute(2, 0, 1).float() / 255.0
        hr_t = torch.from_numpy(hr_rgb).permute(2, 0, 1).float() / 255.0
        edge_t = torch.from_numpy(np.ascontiguousarray(edge)).unsqueeze(0).float()

        return {
            "lr": lr_t,
            "edge": edge_t,
            "hr": hr_t,
            "name": lr_path.name,
        }


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data_root = Path(r"data\processed")
    for split in ("train", "val", "test"):
        ds = PCBEdgeSRDataset(
            lr_dir=data_root / "lr_x4" / "images" / split,
            hr_dir=data_root / "hr" / "images" / split,
            scale=4,
            edge_mode="canny",
        )
        print(f"[{split:5s}] So cap ghep duoc: {len(ds)} | LR thieu HR: {ds.missing_hr}")

    # Kiem tra kich thuoc anh goc (khong crop)
    full_ds = PCBEdgeSRDataset(
        lr_dir=data_root / "lr_x4" / "images" / "train",
        hr_dir=data_root / "hr" / "images" / "train",
        scale=4,
        edge_mode="canny",
        lr_patch_size=None,
        augment=False,
    )
    sample = full_ds[0]
    print("\n--- Mau full-size ---")
    print(f"Name : {sample['name']}")
    print(f"LR   : {tuple(sample['lr'].shape)} | range=[{sample['lr'].min():.2f}, {sample['lr'].max():.2f}]")
    print(f"Edge : {tuple(sample['edge'].shape)} | range=[{sample['edge'].min():.2f}, {sample['edge'].max():.2f}]")
    print(f"HR   : {tuple(sample['hr'].shape)} | range=[{sample['hr'].min():.2f}, {sample['hr'].max():.2f}]")

    # Kiem tra DataLoader voi random patch 64x64 (-> HR 256x256) + augmentation
    patch_ds = PCBEdgeSRDataset(
        lr_dir=data_root / "lr_x4" / "images" / "train",
        hr_dir=data_root / "hr" / "images" / "train",
        scale=4,
        edge_mode="canny",
        lr_patch_size=64,
        augment=True,
    )
    batch_size = min(4, len(patch_ds))
    loader = DataLoader(patch_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    batch = next(iter(loader))

    edge_ratio = float((batch["edge"] > 0).float().mean().item() * 100.0)
    print("\n--- Batch DataLoader (lr_patch_size=64, augment=True) ---")
    print(f"LR   : {tuple(batch['lr'].shape)} | dtype={batch['lr'].dtype}")
    print(f"Edge : {tuple(batch['edge'].shape)} | edge_ratio={edge_ratio:.2f}%")
    print(f"HR   : {tuple(batch['hr'].shape)} | dtype={batch['hr'].dtype}")
    print(f"Names: {batch['name']}")

    # Xuat anh kiem tra do khop LR - Edge - HR
    n_show = min(2, batch_size)
    fig, axes = plt.subplots(n_show, 3, figsize=(10, 3.5 * n_show))
    if n_show == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n_show):
        lr_np = batch["lr"][i].permute(1, 2, 0).numpy()
        edge_np = batch["edge"][i].squeeze(0).numpy()
        hr_np = batch["hr"][i].permute(1, 2, 0).numpy()

        axes[i, 0].imshow(lr_np)
        axes[i, 0].set_title(f"LR ({lr_np.shape[0]}x{lr_np.shape[1]})\n{batch['name'][i]}")
        axes[i, 1].imshow(edge_np, cmap="gray")
        axes[i, 1].set_title(f"Edge (canny)")
        axes[i, 2].imshow(hr_np)
        axes[i, 2].set_title(f"HR ({hr_np.shape[0]}x{hr_np.shape[1]})")
        for j in range(3):
            axes[i, j].axis("off")

    out_path = Path("outputs") / "dataset_check.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nDa luu anh kiem tra tai: {out_path.resolve()}")