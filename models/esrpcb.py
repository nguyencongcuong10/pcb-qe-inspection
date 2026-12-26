import math
import sys
from pathlib import Path
from typing import Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class EdgeSFT(nn.Module):
    """Spatial Feature Transform: dieu bien dac trung anh bang thong tin bien."""

    def __init__(self, n_feats: int, edge_feats: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(edge_feats, edge_feats, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(edge_feats, n_feats * 2, kernel_size=1),
        )
        # Khoi tao 0 de o buoc dau: x * (1 + 0) + 0 = x (huan luyen on dinh)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        params = self.mlp(edge_feat)
        gamma, beta = torch.chunk(params, 2, dim=1)
        return x * (1.0 + gamma) + beta


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation de nhan manh kenh dac trung quan trong."""

    def __init__(self, n_feats: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(n_feats // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(n_feats, mid, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(mid, n_feats, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class EGRCB(nn.Module):
    """Edge-Guided Residual Channel Attention Block."""

    def __init__(
        self,
        n_feats: int,
        edge_feats: int,
        use_sft: bool = True,
        reduction: int = 8,
        res_scale: float = 0.2,
    ) -> None:
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1)
        self.sft = EdgeSFT(n_feats, edge_feats) if use_sft else None
        self.ca = ChannelAttention(n_feats, reduction=reduction)

    def forward(
        self, x: torch.Tensor, edge_feat: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        res = self.conv2(self.act(self.conv1(x)))
        if self.sft is not None:
            if edge_feat is None:
                raise ValueError("EGRCB voi use_sft=True can edge_feat.")
            res = self.sft(res, edge_feat)
        res = self.ca(res)
        return x + res * self.res_scale


class ESRPCB(nn.Module):
    """
    Kien truc Edge-Super-Resolution-PCB (ESRPCB).

    edge_fusion:
      - "sft"   : Nhanh kep dieu bien bang SFT (toi uu & khuyen nghi).
      - "concat": Ghep 4 kenh RGB + Edge ngay dau vao (de ablation).
      - "none"  : Chi dung anh RGB (baseline SR khong dung bien).
    use_aux_edge:
      - True    : Xuat them ban do bien HR dang logits (ho tro multi-task loss).
    """

    def __init__(
        self,
        scale: int = 4,
        n_feats: int = 64,
        edge_feats: int = 32,
        num_blocks: int = 8,
        reduction: int = 8,
        res_scale: float = 0.2,
        edge_fusion: Literal["sft", "concat", "none"] = "sft",
        use_aux_edge: bool = False,
    ) -> None:
        super().__init__()
        if scale not in (2, 3, 4):
            raise ValueError(f"scale chi ho tro 2, 3 hoac 4, nhan duoc: {scale}")
        if edge_fusion not in ("sft", "concat", "none"):
            raise ValueError(
                f"edge_fusion chi ho tro 'sft', 'concat' hoac 'none', nhan duoc: {edge_fusion}"
            )

        self.scale = scale
        self.edge_fusion = edge_fusion
        self.use_aux_edge = use_aux_edge

        in_ch = 4 if edge_fusion == "concat" else 3
        self.img_head = nn.Conv2d(in_ch, n_feats, kernel_size=3, padding=1)

        if edge_fusion == "sft":
            # Dung dilation=2 o lop cuoi de mo rong vung ngu canh quanh net bien Canny mong
            self.edge_encoder = nn.Sequential(
                nn.Conv2d(1, edge_feats, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(edge_feats, edge_feats, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(edge_feats, edge_feats, kernel_size=3, padding=2, dilation=2),
                nn.LeakyReLU(0.2, inplace=True),
            )
        else:
            self.edge_encoder = None

        use_sft = edge_fusion == "sft"
        self.body = nn.ModuleList(
            [
                EGRCB(
                    n_feats=n_feats,
                    edge_feats=edge_feats,
                    use_sft=use_sft,
                    reduction=reduction,
                    res_scale=res_scale,
                )
                for _ in range(num_blocks)
            ]
        )
        self.body_conv = nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1)

        up_layers = []
        if scale == 4:
            for _ in range(2):
                up_layers.extend(
                    [
                        nn.Conv2d(n_feats, n_feats * 4, kernel_size=3, padding=1),
                        nn.PixelShuffle(2),
                        nn.LeakyReLU(0.2, inplace=True),
                    ]
                )
        elif scale == 2:
            up_layers.extend(
                [
                    nn.Conv2d(n_feats, n_feats * 4, kernel_size=3, padding=1),
                    nn.PixelShuffle(2),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
        elif scale == 3:
            up_layers.extend(
                [
                    nn.Conv2d(n_feats, n_feats * 9, kernel_size=3, padding=1),
                    nn.PixelShuffle(3),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )

        self.tail = nn.Conv2d(n_feats, 3, kernel_size=3, padding=1)
        # Thu nho bien do residual ban dau de output khoi diem gan voi Bicubic
        with torch.no_grad():
            self.tail.weight.mul_(0.1)
            nn.init.zeros_(self.tail.bias)

        up_layers.append(self.tail)
        self.upsampler = nn.Sequential(*up_layers)

        if use_aux_edge:
            # Xuat logits bien HR (dung kem BCEWithLogitsLoss)
            self.aux_edge_head = nn.Sequential(
                nn.Upsample(scale_factor=scale, mode="bilinear", align_corners=False),
                nn.Conv2d(n_feats, 16, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(16, 1, kernel_size=3, padding=1),
            )
        else:
            self.aux_edge_head = None

    def forward(
        self,
        lr: torch.Tensor,
        edge: Optional[torch.Tensor] = None,
        return_aux_edge: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if lr.ndim != 4 or lr.shape[1] != 3:
            raise ValueError(f"lr phai co shape (B, 3, H, W), nhan duoc: {tuple(lr.shape)}")

        if self.edge_fusion in ("sft", "concat"):
            if edge is None:
                raise ValueError(
                    f"Che do edge_fusion='{self.edge_fusion}' can truyen tensor edge (B, 1, H, W)."
                )
            if edge.ndim != 4 or edge.shape[1] != 1:
                raise ValueError(
                    f"edge phai co shape (B, 1, H, W), nhan duoc: {tuple(edge.shape)}"
                )
            if edge.shape[0] != lr.shape[0] or edge.shape[2:] != lr.shape[2:]:
                raise ValueError(
                    f"Lech kich thuoc giua lr {tuple(lr.shape)} va edge {tuple(edge.shape)}."
                )

        if self.edge_fusion == "concat":
            x = torch.cat([lr, edge], dim=1)
            edge_feat = None
        else:
            x = lr
            edge_feat = self.edge_encoder(edge) if self.edge_encoder is not None else None

        head_feat = self.img_head(x)
        feat = head_feat
        for block in self.body:
            feat = block(feat, edge_feat)
        feat = self.body_conv(feat) + head_feat

        residual = self.upsampler(feat)
        base = F.interpolate(
            lr, scale_factor=self.scale, mode="bicubic", align_corners=False
        )
        # Khi inference / tinh PSNR / luu anh, goi .clamp(0.0, 1.0)
        sr = base + residual

        if return_aux_edge:
            if self.aux_edge_head is None:
                raise ValueError(
                    "Can khoi tao ESRPCB(..., use_aux_edge=True) de dung return_aux_edge=True."
                )
            aux_edge = self.aux_edge_head(feat)
            return sr, aux_edge

        return sr


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    from models.dataset_sr import PCBEdgeSRDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiet bi kiem thu: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("\n--- So sanh so tham so 3 che do ablation ---")
    for mode in ("none", "concat", "sft"):
        m = ESRPCB(scale=4, n_feats=64, edge_feats=32, num_blocks=8, edge_fusion=mode)
        print(f"  edge_fusion={mode:6s} | params = {count_parameters(m):,}")

    model = ESRPCB(
        scale=4,
        n_feats=64,
        edge_feats=32,
        num_blocks=8,
        edge_fusion="sft",
        use_aux_edge=True,
    ).to(device)
    print(
        f"  sft + aux_edge     | params = {count_parameters(model):,}"
    )

    data_root = Path(r"data\processed")
    lr_train = data_root / "lr_x4" / "images" / "train"
    hr_train = data_root / "hr" / "images" / "train"

    if lr_train.exists() and hr_train.exists():
        # 1. Kiem thu 1 batch patch 64x64 + gradient flow qua 2 buoc (do SFT khoi tao 0)
        ds_patch = PCBEdgeSRDataset(
            lr_dir=lr_train,
            hr_dir=hr_train,
            scale=4,
            edge_mode="canny",
            lr_patch_size=64,
            augment=True,
        )
        batch = next(iter(DataLoader(ds_patch, batch_size=min(2, len(ds_patch)), shuffle=True, num_workers=0)))
        lr = batch["lr"].to(device)
        edge = batch["edge"].to(device)
        hr = batch["hr"].to(device)

        opt = torch.optim.Adam(model.parameters(), lr=1e-4)

        model.train()
        opt.zero_grad()
        sr, aux_edge = model(lr, edge, return_aux_edge=True)
        loss = F.l1_loss(sr, hr)
        loss.backward()
        sft_grad_step1 = float(model.body[0].sft.mlp[-1].weight.grad.abs().sum().item())
        opt.step()

        # Buoc 2: sau khi SFT cap nhat khac 0, gradient phai chay nguoc ve edge_encoder
        opt.zero_grad()
        sr2 = model(lr, edge)
        loss2 = F.l1_loss(sr2, hr)
        loss2.backward()
        enc_grad_step2 = float(model.edge_encoder[0].weight.grad.abs().sum().item())

        print("\n--- Kiem thu Batch (patch 64x64 -> 256x256) ---")
        print(f"LR       : {tuple(lr.shape)}")
        print(f"Edge     : {tuple(edge.shape)}")
        print(f"SR out   : {tuple(sr.shape)} | aux_edge logits: {tuple(aux_edge.shape)}")
        print(f"L1 step1 : {loss.item():.5f} | L1 step2: {loss2.item():.5f}")
        print(f"Grad SFT (step 1)         : {sft_grad_step1:.6f}")
        print(f"Grad edge_encoder (step 2): {enc_grad_step2:.6f}")

        # 2. Kiem thu 1 anh full-size (vd: 152x152 -> 608x608)
        ds_full = PCBEdgeSRDataset(
            lr_dir=lr_train,
            hr_dir=hr_train,
            scale=4,
            edge_mode="canny",
            lr_patch_size=None,
            augment=False,
        )
        sample = ds_full[0]
        lr_full = sample["lr"].unsqueeze(0).to(device)
        edge_full = sample["edge"].unsqueeze(0).to(device)
        hr_full = sample["hr"].unsqueeze(0).to(device)

        model.eval()
        with torch.no_grad():
            sr_full = model(lr_full, edge_full).clamp(0.0, 1.0)
            mse = F.mse_loss(sr_full, hr_full).item()
            psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))

        print("\n--- Kiem thu Full-size (inference) ---")
        print(f"Anh      : {sample['name']}")
        print(f"LR full  : {tuple(lr_full.shape)} -> SR full: {tuple(sr_full.shape)}")
        print(f"PSNR khoi tao (gan Bicubic): {psnr:.2f} dB")
        print(f"SR range : [{sr_full.min():.3f}, {sr_full.max():.3f}]")
    else:
        print("\n[Canh bao] Khong thay thu muc data\\processed, chay thu voi tensor gia lap...")
        lr = torch.rand(2, 3, 64, 64, device=device)
        edge = (torch.rand(2, 1, 64, 64, device=device) > 0.85).float()
        sr, aux_edge = model(lr, edge, return_aux_edge=True)
        print(f"SR out: {tuple(sr.shape)} | aux_edge: {tuple(aux_edge.shape)}")