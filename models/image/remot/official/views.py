# Vendored from github.com/yunncheng/ReMoT (Apache License 2.0, Copyright the ReMoT authors: Guo, Dong and Gu; see
# LICENSE in this folder), commit 7e05de1, file models/views.py.
# Unchanged below this header.
"""Image-derived research views used by the staged transformer."""

import torch
from torch import nn
import torch.nn.functional as F

SUPPORTED_VIEWS = ("rgb", "dwt", "fft", "ycbcr_q", "bayar")


class BayarConv2d(nn.Module):
    """Learn a stride-two residual filter with a constrained center coefficient."""

    def __init__(self, in_ch: int = 3, out_ch: int = 12, k: int = 5):
        super().__init__()
        assert k % 2 == 1, 'BayarConv kernel size must be odd'
        self.k = k
        self.in_ch = in_ch
        self.center = k // 2
        n_rest = in_ch * k * k - in_ch
        init = torch.full((out_ch, in_ch, k, k), 1.0 / n_rest)
        init = init + torch.randn_like(init) * (0.01 / n_rest)
        init[:, :, self.center, self.center] = 0.0
        self.theta = nn.Parameter(init)

    def effective_weight(self) -> torch.Tensor:
        cm = torch.zeros_like(self.theta)
        cm[:, :, self.center, self.center] = 1.0
        rest = self.theta * (1.0 - cm)
        s = rest.flatten(1).sum(dim=1).view(-1, 1, 1, 1)
        rest = rest / (s + 1e-06)
        return rest * (1.0 - cm) + cm * (-1.0 / self.in_ch)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        x = F.pad(rgb, (self.center,) * 4, mode='replicate')
        return F.conv2d(x, self.effective_weight(), stride=2, padding=0)


def extract_fft(rgb: torch.Tensor) -> torch.Tensor:
    """Pool the channel-wise log magnitude spectrum onto the half-resolution grid."""
    spec = torch.fft.fft2(rgb.float())
    amp = torch.log1p(spec.abs())
    amp = torch.nn.functional.avg_pool2d(amp, kernel_size=2, stride=2)
    return amp.to(rgb.dtype)


_YCC_FORWARD = [[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]]


_YCC_INVERSE = [[1.0, 0.0, 1.402], [1.0, -0.344136, -0.714136], [1.0, 1.772, 0.0]]


def extract_ycbcr_q(rgb: torch.Tensor) -> torch.Tensor:
    """Return the RGB residual after rounding the BT.601 YCbCr coordinates."""
    mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    I = (rgb * std + mean).clamp(0.0, 1.0) * 255.0
    M = rgb.new_tensor(_YCC_FORWARD)
    Minv = rgb.new_tensor(_YCC_INVERSE)
    ycc = torch.einsum('kc,bchw->bkhw', M, I)
    I_rec = torch.einsum('kc,bchw->bkhw', Minv, torch.round(ycc))
    return (I - I_rec).to(rgb.dtype)
