# Vendored from github.com/yunncheng/ReMoT (Apache License 2.0, Copyright the ReMoT authors: Guo, Dong and Gu; see
# LICENSE in this folder), commit 7e05de1, file models/mot_block.py.
# One change, which does not alter the computation: the imports are moved to the top of the file (the official file
# defines `rotate_half` before them). Otherwise unchanged, so the released remot-vitl16.pth loads key-for-key.
'DINOv3-style pre-normalization blocks with joint masked attention.'

import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate_half(x):

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)



class ModalityUntiedAttention(nn.Module):
    'Apply routed QKV and output projections around one joint attention operation.'

    def __init__(self, dim, num_heads, slot_mapping=(0,), qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.n_modalities = len(slot_mapping)
        self.slot_to_group = slot_mapping
        num_slots = len(set(slot_mapping))


        self.qkv_proj = nn.ModuleList([
            nn.Linear(dim, 3 * dim, bias=qkv_bias) for _ in range(num_slots)
        ])
        # Per-modality output projection
        self.out_proj = nn.ModuleList([
            nn.Linear(dim, dim, bias=True) for _ in range(num_slots)
        ])

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, modality_mask, attn_mask=None, rope_cos=None, rope_sin=None):

        B, N, D = x.shape
        H, Hd = self.num_heads, self.head_dim


        qkv = torch.zeros(B, N, 3 * D, device=x.device, dtype=x.dtype)
        for m in range(self.n_modalities):
            sel = (modality_mask == m)                     # (B, N)
            idx = sel.nonzero(as_tuple=True)               # tuple of (batch_idx, token_idx)
            if idx[0].numel() == 0:
                continue
            x_m = x[idx[0], idx[1]]                        # (N_m, D)
            qkv_m = self.qkv_proj[self.slot_to_group[m]](x_m)                  # (N_m, 3D)
            qkv[idx[0], idx[1]] = qkv_m.to(qkv.dtype)

        q, k, v = qkv.chunk(3, dim=-1)                # each (B, N, D)


        q = q.view(B, N, H, Hd).transpose(1, 2)       # (B, H, N, Hd)
        k = k.view(B, N, H, Hd).transpose(1, 2)
        v = v.view(B, N, H, Hd).transpose(1, 2)


        if rope_cos is not None and rope_sin is not None:
            cos = rope_cos.to(dtype=q.dtype).unsqueeze(0).unsqueeze(0)  # (1, 1, N, Hd)
            sin = rope_sin.to(dtype=q.dtype).unsqueeze(0).unsqueeze(0)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)


        sdpa_mask = None
        if attn_mask is not None:
            if attn_mask.dim() == 2:

                sdpa_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 3:
                # (B, N, N) → (B, 1, N, N)
                sdpa_mask = attn_mask.unsqueeze(1)
            else:
                sdpa_mask = attn_mask


        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=sdpa_mask,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )                                                  # (B, H, N, Hd)
        out = out.transpose(1, 2).reshape(B, N, D)        # (B, N, D)


        proj_out = torch.zeros_like(out)
        for m in range(self.n_modalities):
            sel = (modality_mask == m)
            idx = sel.nonzero(as_tuple=True)
            if idx[0].numel() == 0:
                continue
            o_m = self.out_proj[self.slot_to_group[m]](out[idx[0], idx[1]])   # (N_m, D)
            proj_out[idx[0], idx[1]] = o_m.to(proj_out.dtype)

        proj_out = self.proj_drop(proj_out)
        return proj_out


class ModalityUntiedFFN(nn.Module):


    def __init__(self, dim, mlp_ratio=4.0, slot_mapping=(0,), drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.n_modalities = len(slot_mapping)
        self.slot_to_group = slot_mapping
        num_slots = len(set(slot_mapping))
        self.fc1 = nn.ModuleList([nn.Linear(dim, hidden) for _ in range(num_slots)])
        self.fc2 = nn.ModuleList([nn.Linear(hidden, dim) for _ in range(num_slots)])
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)

    def forward(self, x, modality_mask):
        """
        Args:
            x: (B, N, D)
            modality_mask: (B, N) modality ids
        """
        out = torch.zeros_like(x)
        for m in range(self.n_modalities):
            sel = (modality_mask == m)
            idx = sel.nonzero(as_tuple=True)
            if idx[0].numel() == 0:
                continue
            x_m = x[idx[0], idx[1]]               # (N_m, D)
            h = self.fc1[self.slot_to_group[m]](x_m)                   # (N_m, hidden)
            h = self.act(h)
            h = self.drop(h)
            h = self.fc2[self.slot_to_group[m]](h)
            h = self.drop(h)
            out[idx[0], idx[1]] = h.to(out.dtype)
        return out


class ModalityUntiedLayerNorm(nn.Module):
    """Per-modality LayerNorm。"""

    def __init__(self, dim, slot_mapping=(0,), eps=1e-5):
        super().__init__()
        self.n_modalities = len(slot_mapping)
        self.slot_to_group = slot_mapping
        num_slots = len(set(slot_mapping))
        self.norms = nn.ModuleList([nn.LayerNorm(dim, eps=eps) for _ in range(num_slots)])

    def forward(self, x, modality_mask):
        out = torch.zeros_like(x)
        for m in range(self.n_modalities):
            sel = (modality_mask == m)
            idx = sel.nonzero(as_tuple=True)
            if idx[0].numel() == 0:
                continue
            out[idx[0], idx[1]] = self.norms[self.slot_to_group[m]](x[idx[0], idx[1]]).to(out.dtype)
        return out


class ModalityUntiedLayerScale(nn.Module):


    def __init__(self, dim, slot_mapping=(0,), init_value=1.0):
        super().__init__()
        self.n_modalities = len(slot_mapping)
        self.slot_to_group = slot_mapping
        num_slots = len(set(slot_mapping))
        self.scales = nn.ParameterList([
            nn.Parameter(init_value * torch.ones(dim)) for _ in range(num_slots)
        ])

    def forward(self, x, modality_mask):
        out = torch.zeros_like(x)
        for m in range(self.n_modalities):
            sel = (modality_mask == m)
            idx = sel.nonzero(as_tuple=True)
            if idx[0].numel() == 0:
                continue
            out[idx[0], idx[1]] = (x[idx[0], idx[1]] * self.scales[self.slot_to_group[m]]).to(out.dtype)
        return out


class MoTBlock(nn.Module):


    def __init__(
        self,
        dim,
        num_heads,
        n_modalities=1,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        ln_eps=1e-5,
        layerscale_value=1.0,
        slot_mapping=None,
    ):
        super().__init__()
        self.n_modalities = n_modalities
        slot_mapping = tuple(range(n_modalities)) if slot_mapping is None else slot_mapping
        self.ln_attn = ModalityUntiedLayerNorm(dim, slot_mapping=slot_mapping, eps=ln_eps)
        self.attn = ModalityUntiedAttention(
            dim, num_heads,
            slot_mapping=slot_mapping,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.ls_attn = ModalityUntiedLayerScale(
            dim, slot_mapping=slot_mapping, init_value=layerscale_value,
        )
        self.ln_ffn = ModalityUntiedLayerNorm(dim, slot_mapping=slot_mapping, eps=ln_eps)
        self.ffn = ModalityUntiedFFN(
            dim, mlp_ratio=mlp_ratio,
            slot_mapping=slot_mapping, drop=drop,
        )
        self.ls_ffn = ModalityUntiedLayerScale(
            dim, slot_mapping=slot_mapping, init_value=layerscale_value,
        )

    def forward(self, x, modality_mask, attn_mask=None, rope_cos=None, rope_sin=None):
        # Pre-LN attention × LayerScale + residual
        x = x + self.ls_attn(
            self.attn(self.ln_attn(x, modality_mask), modality_mask,
                      attn_mask=attn_mask, rope_cos=rope_cos, rope_sin=rope_sin),
            modality_mask,
        )
        # Pre-LN FFN × LayerScale + residual
        x = x + self.ls_ffn(
            self.ffn(self.ln_ffn(x, modality_mask), modality_mask),
            modality_mask,
        )
        return x
