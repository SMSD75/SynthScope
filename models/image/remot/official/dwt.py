# Vendored from github.com/yunncheng/ReMoT (Apache License 2.0, Copyright the ReMoT authors: Guo, Dong and Gu; see
# LICENSE in this folder), commit 7e05de1, file data/datasets.py: only the function `extract_dwt` (the DWT view).
# One change, which does not alter the computation: `from pytorch_wavelets import DWTForward` is moved from the function
# body to the top of the file (pytorch_wavelets is a core SynthScope dependency). The body is unchanged: it builds the
# DWTForward per call, so the model holds no wavelet buffers and its state dict stays the official one.
import torch
from pytorch_wavelets import DWTForward


def extract_dwt(rgb: torch.Tensor) -> torch.Tensor:
    'Compute the four one-level DWT subbands before normalization and crop them to half resolution.'

    H, W = rgb.shape[-2:]
    dwt = DWTForward(J=1, wave='db2', mode='zero')
    dwt = dwt.to(rgb.device)

    LL, yh = dwt(rgb)
    high_bands = yh[0]                        # (B, 3, 3, H/2, W/2)
    LH = high_bands[:, :, 0, :, :]            # (B, 3, H/2, W/2)
    HL = high_bands[:, :, 1, :, :]
    HH = high_bands[:, :, 2, :, :]


    LL = LL[:, :, :H // 2, :W // 2]
    LH = LH[:, :, :H // 2, :W // 2]
    HL = HL[:, :, :H // 2, :W // 2]
    HH = HH[:, :, :H // 2, :W // 2]

    return torch.cat([LL, LH, HL, HH], dim=1)  # (B, 12, H/2, W/2)
