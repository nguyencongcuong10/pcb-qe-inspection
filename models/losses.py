from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """Ham loss L1 tron (Charbonnier) on dinh cho bai toan Super-Resolution."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps_sq = eps ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.sqrt(diff * diff + self.eps_sq).mean()


class ESRPCBLoss(nn.Module):
    """Tong hop Charbonnier + Sobel Gradient Loss + (tuy chon) Aux Edge BCE Loss."""

    def __init__(
        self,
        edge_weight: float = 0.1,
        aux_weight: float = 0.05,
        charb_eps: float = 1e-3,
        edge_norm: float = 0.8,
    ) -> None:
        super().__init__()
        self.edge_weight = edge_weight
        self.aux_weight = aux_weight
        self.edge_norm = edge_norm
        self.charb = CharbonnierLoss(eps=charb_eps)

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        self.register_buffer("sobel_kx", kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("sobel_ky", ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def _sobel_grad(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(x_pad, self.sobel_kx.to(dtype=x.dtype), groups=3)
        gy = F.conv2d(x_pad, self.sobel_ky.to(dtype=x.dtype), groups=3)
        return gx, gy

    def forward(
        self,
        sr: torch.Tensor,
        hr: torch.Tensor,
        aux_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Ep ve float32 de tinh loss chinh xac khi bat AMP fp16
        sr_f = sr.float()
        hr_f = hr.float()

        l_charb = self.charb(sr_f, hr_f)
        total = l_charb

        parts: Dict[str, float] = {"charb": float(l_charb.detach().item())}

        sr_gx, sr_gy = self._sobel_grad(sr_f)
        hr_gx, hr_gy = self._sobel_grad(hr_f)

        if self.edge_weight > 0.0:
            l_edge = 0.5 * (self.charb(sr_gx, hr_gx) + self.charb(sr_gy, hr_gy))
            total = total + self.edge_weight * l_edge
            parts["edge"] = float(l_edge.detach().item())
        else:
            parts["edge"] = 0.0

        if aux_logits is not None and self.aux_weight > 0.0:
            with torch.no_grad():
                mag = torch.sqrt(hr_gx * hr_gx + hr_gy * hr_gy + 1e-6).mean(
                    dim=1, keepdim=True
                )
                target_edge = torch.clamp(mag / self.edge_norm, 0.0, 1.0)
            l_aux = F.binary_cross_entropy_with_logits(aux_logits.float(), target_edge)
            total = total + self.aux_weight * l_aux
            parts["aux"] = float(l_aux.detach().item())
        else:
            parts["aux"] = 0.0

        parts["total"] = float(total.detach().item())
        return total, parts