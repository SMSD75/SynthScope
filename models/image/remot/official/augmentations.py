# Vendored from github.com/yunncheng/ReMoT (Apache License 2.0, Copyright the ReMoT authors: Guo, Dong and Gu; see
# LICENSE in this folder), commit 7e05de1, file data/augmentations.py: only the class `TensorPerturbations` (the
# training perturbations on the [0, 1] tensor), unchanged. Its kornia import stays inside `__init__` as in the official
# file: kornia is a training-only dependency (pip install ".[train]"), as for AIDE's kornia steps in transformations.py.
import random

import torch
from torch import nn
from torch.nn.functional import interpolate


class TensorPerturbations(nn.Module):
    """Apply resizing, then shuffle blur, JPEG and noise on the [0, 1] tensor."""

    def __init__(self):
        super().__init__()
        from kornia.augmentation import RandomGaussianBlur, RandomGaussianNoise, RandomJPEG

        self.blur = RandomGaussianBlur(kernel_size=(5, 5), sigma=(0.0, 3.0), p=1.0)
        self.jpeg = RandomJPEG(jpeg_quality=(70.0, 100.0), p=0.15)
        self.noise = RandomGaussianNoise(mean=0.0, std=0.01, p=0.1)

    def forward(self, image):
        x = image.unsqueeze(0)
        if torch.rand((), device=x.device).item() < 0.5:
            scale = float(torch.empty(1).uniform_(0.2, 3.5).item())
            mode = random.choice(['nearest', 'bilinear', 'bicubic'])
            kwargs = {} if mode == 'nearest' else {'align_corners': False}
            x = interpolate(interpolate(x, scale_factor=scale, mode=mode, **kwargs),
                            size=image.shape[-2:], mode=mode, **kwargs)

        operations = [self.blur, self.jpeg, self.noise]
        random.shuffle(operations)
        for operation in operations:
            x = operation(x)
        return x.clamp(0.0, 1.0).squeeze(0)
