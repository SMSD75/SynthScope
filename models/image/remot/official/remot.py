# Vendored from github.com/yunncheng/ReMoT (Apache License 2.0, Copyright the ReMoT authors: Guo, Dong and Gu; see
# LICENSE in this folder), commit 7e05de1, file models/remot.py.
# Unchanged below this header, so the released remot-vitl16.pth loads key-for-key.
"""ReMoT vision transformer with staged RGB/DWT attention and a fusion readout."""

import math

import torch
from torch import nn

from .mot_block import MoTBlock
from .views import SUPPORTED_VIEWS, BayarConv2d, extract_fft, extract_ycbcr_q


def _patch_center_coords(num_patches_h, num_patches_w, device):
    coords_h = torch.arange(0.5, num_patches_h, dtype=torch.float32, device=device)
    coords_w = torch.arange(0.5, num_patches_w, dtype=torch.float32, device=device)
    coords_h = coords_h / num_patches_h
    coords_w = coords_w / num_patches_w
    coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
    coords = coords.flatten(0, 1)
    return 2.0 * coords - 1.0


class ReMoT(nn.Module):
    """Build aligned view streams and process them with one joint attention per block."""

    def __init__(
        self,
        img_size=336,
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        head_init_scale=1.0,
        lambda_fuse=1.0,
        lambda_mod=0.5,
        num_register_tokens=4,
        ln_eps=1e-5,
        layerscale_value=1.0,
        rope_theta=100.0,
        rope_augment_shift=None,
        rope_augment_jitter=None,
        rope_augment_rescale=None,
        num_fusion_queries=2,
        fusion_split_layer=9,
        crossmodal_window=5,
        shared_backbone=False,
        slot_mapping=None,
        modalities=('rgb', 'dwt'),
    ):
        super().__init__()
        if num_fusion_queries < 1 or crossmodal_window < 0:
            raise ValueError('Query count must be positive and patch radius must be nonnegative.')

        self.embed_dim = embed_dim
        self.modality_names = tuple(modalities)
        if not modalities or len(set(modalities)) != len(modalities) or set(modalities) - set(SUPPORTED_VIEWS):
            raise ValueError(f'Choose distinct modalities from {SUPPORTED_VIEWS}.')
        self.n_modalities = len(modalities)
        self.patch_size = patch_size
        self.shared_slot_mapping = (0,) * len(modalities) if shared_backbone else tuple(range(len(modalities)))
        if slot_mapping is not None:
            self.shared_slot_mapping = tuple(slot_mapping)
        self._collapsed_fusion_query_count = None
        self.num_fusion_queries = num_fusion_queries if self.n_modalities > 1 else 0
        self.fusion_split_layer = fusion_split_layer
        self.crossmodal_window = crossmodal_window
        self.lambda_fuse = lambda_fuse
        self.lambda_mod = lambda_mod
        self.num_register_tokens = num_register_tokens
        self.rope_theta = rope_theta
        self.rope_augment_shift = rope_augment_shift
        self.rope_augment_jitter = rope_augment_jitter
        self.rope_augment_rescale = rope_augment_rescale
        self.auxiliary_head_enabled = [True] * self.n_modalities
        self.auxiliary_loss_enabled = [True] * self.n_modalities
        self._n_mod_slots = len(set(self.shared_slot_mapping))

        # Keep the module names and initialization order of the released weights.
        self._embeds = []
        for name in self.modality_names:
            if name in ('dwt', 'bayar'):
                embed = DWTPatchEmbed(img_size, patch_size, embed_dim=embed_dim)
            elif name == 'fft':
                embed = RGBPatchEmbed(img_size // 2, patch_size // 2, embed_dim=embed_dim)
            else:
                embed = RGBPatchEmbed(img_size, patch_size, embed_dim=embed_dim)
            setattr(self, f'{name}_embed', embed)
            self._embeds.append(embed)
        if 'bayar' in modalities:
            self.bayar_conv = BayarConv2d()
        for name in modalities:
            token = self._new_tokens(1)
            setattr(self, f'cls_token_{name}', token)
        if self.num_fusion_queries:
            self.cls_token_fusion = self._new_tokens(self.num_fusion_queries)
        if num_register_tokens:
            for name in modalities:
                tokens = self._new_tokens(num_register_tokens)
                setattr(self, f'register_tokens_{name}', tokens)

        self.pos_drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([
            MoTBlock(embed_dim, num_heads, n_modalities=self.n_modalities, slot_mapping=self.shared_slot_mapping, mlp_ratio=mlp_ratio,
                     qkv_bias=qkv_bias, drop=drop, attn_drop=attn_drop, ln_eps=ln_eps,
                     layerscale_value=layerscale_value)
            for _ in range(depth)
        ])
        self.ln_post = nn.LayerNorm(embed_dim, eps=ln_eps)
        self._mod_heads = []
        for name in modalities:
            head = nn.Linear(embed_dim, 2)
            setattr(self, f'head_{name}', head)
            self._mod_heads.append(head)
        self.head_fusion = nn.Linear(embed_dim, 2) if self.num_fusion_queries else None
        for head in (*self._mod_heads, self.head_fusion):
            if head is None:
                continue
            nn.init.trunc_normal_(head.weight, std=0.02)
            head.weight.data.mul_(head_init_scale)
            nn.init.zeros_(head.bias)

        head_dim = embed_dim // num_heads
        inv_freq = 1.0 / rope_theta ** torch.arange(0, 1, 4 / head_dim, dtype=torch.float32)
        self.register_buffer('rope_inv_freq', inv_freq, persistent=False)
        self._build_and_register_attn_mask()

    def _new_tokens(self, count):
        tokens = nn.Parameter(torch.zeros(1, count, self.embed_dim))
        return nn.init.trunc_normal_(tokens, std=0.02)

    def configure_auxiliary_heads(self, settings):
        """Enable per-view classifiers and losses for supervised extensions."""
        for i, name in enumerate(self.modality_names):
            setting = True if self.n_modalities == 1 else settings.get(name, False)
            if not isinstance(setting, bool):
                raise ValueError(f'auxiliary_heads.{name} must be true or false')
            if self._mod_heads[i] is None:
                if setting:
                    raise ValueError(f'auxiliary head {name} was physically removed; recreate the model to enable it')
                continue
            self.auxiliary_head_enabled[i] = setting
            self.auxiliary_loss_enabled[i] = setting
            self._mod_heads[i].requires_grad_(setting)

    def _token_layout(self):
        'Index the CLS, register, patch and fusion tokens in the joint sequence.'
        R = self.num_register_tokens
        cls_idx, reg_slice, patch_slice = [], [], []
        pos = 0
        for i in range(self.n_modalities):
            cls_idx.append(pos)
            pos += 1
            reg_slice.append(slice(pos, pos + R))
            pos += R
            N = self._embeds[i].num_patches
            patch_slice.append(slice(pos, pos + N))
            pos += N
        return {
            'cls_idx': cls_idx,
            'reg_slice': reg_slice,
            'patch_slice': patch_slice,
            'fusion_start': pos,
            'fusion_end': pos + self.num_fusion_queries,
            'total': pos + self.num_fusion_queries,
        }

    def _build_and_register_attn_mask(self):
        """Build the static early and late attention masks."""
        self.register_buffer('attn_mask_early', self._build_bottleneck_mask(False), persistent=False)
        self.register_buffer('attn_mask_late', self._build_bottleneck_mask(True), persistent=False)

    def _build_bottleneck_mask(self, crossmodal):
        """Return a boolean mask with query rows and key columns."""
        layout = self._token_layout()
        cls, reg, patch = layout['cls_idx'], layout['reg_slice'], layout['patch_slice']
        fusion = slice(layout['fusion_start'], layout['fusion_end'])
        mask = torch.zeros(layout['total'], layout['total'], dtype=torch.bool)

        # Fusion queries read every token. View tokens cannot read fusion keys.
        mask[fusion, :] = True
        local = self._local_neighbor_mask() if crossmodal else None
        for i in range(self.n_modalities):
            mask[cls[i], cls[i]:patch[i].stop] = True
            view_tokens = slice(reg[i].start, patch[i].stop)
            mask[view_tokens, view_tokens] = True
            for j in range(self.n_modalities):
                if not crossmodal or i == j:
                    continue
                mask[reg[i], reg[j]] = True
                mask[patch[i], reg[j]] = True
                mask[reg[i], patch[j]] = True
                mask[patch[i], patch[j]] = local
        return mask

    def _local_neighbor_mask(self):
        'Mark patch pairs within the configured Chebyshev radius.'
        g = self._embeds[0].grid_size
        w = self.crossmodal_window
        idx = torch.arange(g * g)
        r, c = idx // g, idx % g
        dr = (r[:, None] - r[None, :]).abs()
        dc = (c[:, None] - c[None, :]).abs()
        return (dr <= w) & (dc <= w)

    def _compute_rope(self, num_patches_h, num_patches_w):

        device = self.rope_inv_freq.device
        with torch.autocast(device_type=device.type, enabled=False):
            coords = _patch_center_coords(num_patches_h, num_patches_w, device)
            if self.training:
                coords = self._augment_rope_coords(coords)
            # (N, 2, head_dim/4) → (N, head_dim/2) → tile 2 → (N, head_dim)
            angles = 2 * math.pi * coords[:, :, None] * self.rope_inv_freq[None, None, :]
            angles = angles.flatten(1, 2).tile(2)
            cos = torch.cos(angles)
            sin = torch.sin(angles)
        return cos, sin

    def _augment_rope_coords(self, coords):

        if self.rope_augment_shift is not None:
            shift = self.rope_augment_shift
            shift_hw = torch.empty((1, 2), device=coords.device, dtype=coords.dtype)
            shift_hw = shift_hw.uniform_(-shift, shift)
            coords = coords + shift_hw
        if self.rope_augment_jitter is not None:
            jitter_range = math.log(self.rope_augment_jitter)
            jitter_hw = torch.empty((1, 2), device=coords.device, dtype=coords.dtype)
            jitter_hw = jitter_hw.uniform_(-jitter_range, jitter_range).exp()
            coords = coords * jitter_hw
        if self.rope_augment_rescale is not None:
            rescale_range = math.log(self.rope_augment_rescale)
            rescale = torch.empty(1, device=coords.device, dtype=coords.dtype)
            rescale = rescale.uniform_(-rescale_range, rescale_range).exp()
            coords = coords * rescale
        return coords

    def _build_rope_for_layout(self, grid, dtype):
        'Place spatial rotary factors on patches and identity factors on prefix tokens.'
        cos_patch, sin_patch = self._compute_rope(grid, grid)   # (N_patch, head_dim)
        head_dim = cos_patch.shape[-1]
        L = self._token_layout()
        cos = torch.ones(L['total'], head_dim, device=cos_patch.device, dtype=cos_patch.dtype)
        sin = torch.zeros_like(cos)
        for patches in L['patch_slice']:
            cos[patches] = cos_patch
            sin[patches] = sin_patch
        return cos.to(dtype), sin.to(dtype)

    def _build_modality_stream(self, i, x):
        'Build one aligned view sequence in CLS, register, patch order.'
        B = x.shape[0]
        name = self.modality_names[i]
        parts = [getattr(self, f'cls_token_{name}').expand(B, -1, -1)]
        if self.num_register_tokens > 0:
            parts.append(getattr(self, f'register_tokens_{name}').expand(B, -1, -1))
        parts.append(self._embeds[i](x))
        tokens = torch.cat(parts, dim=1)
        mod_mask = torch.full(
            tokens.shape[:2], i,
            dtype=torch.long, device=tokens.device,
        )
        return tokens, mod_mask

    def _build_fusion_stream(self, B, device, dtype):
        query = self.cls_token_fusion
        copies = self._collapsed_fusion_query_count
        if self.training and copies and torch.is_grad_enabled() and query.requires_grad:
            # Average the gradients of the tied copies on the current device.
            query = query.view_as(query)
            query.register_hook(lambda grad: grad / copies)
        cls = query.expand(B, -1, -1).to(device=device, dtype=dtype)
        mask = torch.full(
            cls.shape[:2], 0,
            dtype=torch.long, device=cls.device,
        )
        return cls, mask

    def _attention_mask(self, mask, dtype):
        """Account for the original query multiplicity in joint attention."""
        if self._collapsed_fusion_query_count is None:
            return mask
        bias = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
        bias.masked_fill_(~mask, float('-inf'))
        bias[-1, -1] = math.log(self._collapsed_fusion_query_count)
        return bias

    def forward(self, inputs):
        """Return logits and final readout features from the available views."""
        streams = []
        for index, name in enumerate(self.modality_names):
            if name == 'fft':
                view = extract_fft(inputs['rgb'])
            elif name == 'ycbcr_q':
                view = extract_ycbcr_q(inputs['rgb'])
            elif name == 'bayar':
                view = self.bayar_conv(inputs['rgb'])
            else:
                view = inputs[name]
            streams.append(self._build_modality_stream(index, view))
        first = streams[0][0]
        if self.num_fusion_queries:
            streams.append(self._build_fusion_stream(first.shape[0], first.device, first.dtype))
        tokens = self.pos_drop(torch.cat([tokens for tokens, _ in streams], dim=1))
        slots = torch.cat([slots for _, slots in streams], dim=1)
        cos, sin = self._build_rope_for_layout(self._embeds[0].grid_size, tokens.dtype)
        early_mask = self._attention_mask(self.attn_mask_early, tokens.dtype)
        late_mask = self._attention_mask(self.attn_mask_late, tokens.dtype)
        for index, block in enumerate(self.blocks):
            mask = early_mask if index < self.fusion_split_layer else late_mask
            tokens = block(tokens, slots, attn_mask=mask if self.num_fusion_queries else None, rope_cos=cos, rope_sin=sin)
        tokens = self.ln_post(tokens)

        layout = self._token_layout()
        result = {'mod_logits': []}
        for i, name in enumerate(self.modality_names):
            features = tokens[:, layout['cls_idx'][i]]
            result[f'features_{name}'] = features
            logits = None
            if self.auxiliary_head_enabled[i]:
                head = self._mod_heads[i]
                if head is None:
                    raise ValueError(f'The {name} auxiliary classifier was pruned.')
                logits = head(features)
                result[f'cls_{name}'] = logits
            result['mod_logits'].append(logits)

        if not self.num_fusion_queries:
            result['cls'] = result['mod_logits'][0]
            result['features'] = features
            return result

        query_tokens = tokens[:, layout['fusion_start']:layout['fusion_end']]
        result['features'] = result['features_fusion'] = query_tokens.mean(dim=1)
        result['cls'] = result['cls_fusion'] = self.head_fusion(query_tokens).mean(dim=1)
        return result

    def get_losses(self, output, targets, criterion):
        """Weight the fusion loss and any enabled per-view classification losses."""
        cls_loss = criterion(output['cls'], targets)
        losses = {'overall_loss': cls_loss, 'cls_loss': cls_loss.detach()}
        if not self.num_fusion_queries:
            return losses
        auxiliary = []
        for i, logits in enumerate(output['mod_logits']):
            if logits is not None and self.auxiliary_loss_enabled[i]:
                loss = criterion(logits, targets)
                auxiliary.append(loss)
                losses[f'aux_{self.modality_names[i]}_loss'] = loss.detach()
        losses['overall_loss'] = self.lambda_fuse * cls_loss + self.lambda_mod * sum(auxiliary)
        return losses


class RGBPatchEmbed(nn.Module):
    """Project the RGB image onto the patch grid."""

    def __init__(self, img_size=336, patch_size=16, in_chans=3, embed_dim=1024):
        super().__init__()
        assert img_size % patch_size == 0, \
            f"img_size ({img_size}) must be divisible by patch_size ({patch_size})"
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=patch_size, stride=patch_size, bias=True,
        )

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W)
        Returns:
            (B, num_patches, embed_dim)
        """
        B, C, H, W = x.shape
        assert H == self.img_size and W == self.img_size, \
            f"Expected input {self.img_size}x{self.img_size}, got {H}x{W}"
        x = self.proj(x)                     # (B, D, grid, grid)
        x = x.flatten(2).transpose(1, 2)     # (B, num_patches, D)
        return x


class DWTPatchEmbed(nn.Module):
    'Project twelve half-resolution wavelet channels onto the RGB patch grid.'

    def __init__(self, img_size=336, patch_size=16, in_chans=12, embed_dim=1024):
        super().__init__()

        self.img_size = img_size // 2
        self.patch_size = patch_size // 2     # 8 for ViT-L/16
        self.grid_size = self.img_size // self.patch_size
        self.num_patches = self.grid_size ** 2
        assert self.num_patches == (img_size // patch_size) ** 2, \
            f"DWT tokens ({self.num_patches}) must match RGB tokens ({(img_size // patch_size) ** 2})"
        self.proj = nn.Conv2d(
            in_chans, embed_dim,
            kernel_size=self.patch_size, stride=self.patch_size, bias=True,
        )

    def forward(self, x):
        """
        Args:
            x: (B, 12, H/2, W/2) — DWT subbands at native half resolution
        Returns:
            (B, num_patches, embed_dim)
        """
        B, C, H, W = x.shape
        assert C == 12, f"DWT input expects 12 channels, got {C}"
        assert H == self.img_size and W == self.img_size, \
            f"Expected input {self.img_size}x{self.img_size}, got {H}x{W}"
        x = self.proj(x)                     # (B, D, grid, grid)
        x = x.flatten(2).transpose(1, 2)     # (B, num_patches, D)
        return x
