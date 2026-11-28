# Vendored from github.com/yunncheng/ReMoT (Apache License 2.0, Copyright the ReMoT authors: Guo, Dong and Gu; see
# LICENSE in this folder), commit 7e05de1, file models/init_from_dinov3.py.
# One change, which does not alter the computation: the two `from transformers import ...` lines inside
# `load_dinov3_config` and `load_dinov3_vit` are moved to the top of the file, guarded as in
# models/image/vina/official_arch.py (DINOv3 is in transformers >= 4.56; older versions can still import SynthScope).
# Otherwise unchanged.
"""Initialize ReMoT from a local DINOv3 ViT-L/16 checkpoint directory."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

try:
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
except ImportError:
    DINOv3ViTConfig = DINOv3ViTModel = None


def _local_dinov3_dir(weights_path):
    directory = Path(weights_path).expanduser()
    if not weights_path or not (directory / 'config.json').is_file():
        raise FileNotFoundError(
            'Set dinov3_path to a local DINOv3 directory containing config.json and model weights.'
        )
    return directory


def load_dinov3_config(weights_path):
    """Read the pretrained architecture before constructing ReMoT."""

    directory = _local_dinov3_dir(weights_path)
    config_dict, _ = DINOv3ViTConfig.get_config_dict(directory, local_files_only=True)
    if config_dict.get('model_type') != DINOv3ViTConfig.model_type:
        raise ValueError('dinov3_path must point to a local DINOv3 ViT-L/16 directory.')
    return DINOv3ViTConfig.from_dict(config_dict)


def load_dinov3_vit(weights_path, config):
    """Load DINOv3 weights from disk."""

    source = _local_dinov3_dir(weights_path)
    print(f"[init_from_dinov3] Loading DINOv3 from: {source}")
    model, loading = DINOv3ViTModel.from_pretrained(
        source, config=config, local_files_only=True, output_loading_info=True,
    )
    missing = set(loading['missing_keys']) - {'embeddings.mask_token'}
    if missing or loading['mismatched_keys']:
        raise ValueError(f'Incomplete DINOv3 weights: missing={sorted(missing)}, '
                         f'mismatched={loading["mismatched_keys"]}')
    return model.eval()


# =============================================================================
# Per-module weight copy helpers
# =============================================================================
@torch.no_grad()
def _copy_patch_embed(mot_patch_embed: nn.Module, hf_patch_conv: nn.Conv2d):

    assert mot_patch_embed.proj.weight.shape == hf_patch_conv.weight.shape, (
        f"patch_embed shape mismatch: MoT {mot_patch_embed.proj.weight.shape} "
        f"vs DINOv3 {hf_patch_conv.weight.shape}"
    )
    mot_patch_embed.proj.weight.data.copy_(hf_patch_conv.weight.data)
    if hf_patch_conv.bias is not None:
        mot_patch_embed.proj.bias.data.copy_(hf_patch_conv.bias.data)
    else:

        mot_patch_embed.proj.bias.data.zero_()


@torch.no_grad()
def _copy_dwt_patch_embed(dwt_embed, rgb_projection):
    """Subsample the patch kernel and share it across the four DWT subbands."""
    weight = rgb_projection.weight
    kernel = weight[:, :, ::2, ::2].repeat(1, 4, 1, 1) / 4.0
    dwt_embed.proj.weight.copy_(kernel)
    if rgb_projection.bias is None:
        dwt_embed.proj.bias.zero_()
    else:
        dwt_embed.proj.bias.copy_(rgb_projection.bias / 4.0)


@torch.no_grad()
def _copy_layer_norm(mot_ln: nn.LayerNorm, hf_ln: nn.LayerNorm):
    assert mot_ln.weight.shape == hf_ln.weight.shape, (
        f"LN shape mismatch: {mot_ln.weight.shape} vs {hf_ln.weight.shape}"
    )
    mot_ln.weight.data.copy_(hf_ln.weight.data)
    mot_ln.bias.data.copy_(hf_ln.bias.data)


@torch.no_grad()
def _copy_block(mot_block, hf_layer, n_mod_slots: int):

    attn = hf_layer.attention
    qkv_w = torch.cat([
        attn.q_proj.weight.data,
        attn.k_proj.weight.data,
        attn.v_proj.weight.data,
    ], dim=0)                                            # (3D, D)
    qkv_b = torch.cat([
        attn.q_proj.bias.data,
        torch.zeros_like(attn.q_proj.bias.data),
        attn.v_proj.bias.data,
    ], dim=0)                                            # (3D,)

    for m in range(n_mod_slots):
        # --- Attention LayerNorm (norm1) ---
        _copy_layer_norm(mot_block.ln_attn.norms[m], hf_layer.norm1)

        mot_block.attn.qkv_proj[m].weight.data.copy_(qkv_w)
        mot_block.attn.qkv_proj[m].bias.data.copy_(qkv_b)
        # --- Out proj ---
        mot_block.attn.out_proj[m].weight.data.copy_(attn.o_proj.weight.data)
        mot_block.attn.out_proj[m].bias.data.copy_(attn.o_proj.bias.data)
        # --- LayerScale 1 ---
        mot_block.ls_attn.scales[m].data.copy_(hf_layer.layer_scale1.lambda1.data)
        # --- FFN LayerNorm (norm2) ---
        _copy_layer_norm(mot_block.ln_ffn.norms[m], hf_layer.norm2)
        # --- FFN (up_proj / down_proj) ---
        mot_block.ffn.fc1[m].weight.data.copy_(hf_layer.mlp.up_proj.weight.data)
        mot_block.ffn.fc1[m].bias.data.copy_(hf_layer.mlp.up_proj.bias.data)
        mot_block.ffn.fc2[m].weight.data.copy_(hf_layer.mlp.down_proj.weight.data)
        mot_block.ffn.fc2[m].bias.data.copy_(hf_layer.mlp.down_proj.bias.data)
        # --- LayerScale 2 ---
        mot_block.ls_ffn.scales[m].data.copy_(hf_layer.layer_scale2.lambda1.data)


# =============================================================================
# Entry point
# =============================================================================
@torch.no_grad()
def init_from_dinov3(
    mot_model,
    hf_model,
    config,
) -> None:
    """Copy the frozen pretrained weights into the RGB and wavelet slots."""

    expected = {
        'hidden_size': mot_model.embed_dim,
        'num_hidden_layers': len(mot_model.blocks),
        'patch_size': mot_model.patch_size,
        'num_attention_heads': mot_model.blocks[0].attn.num_heads,
        'num_register_tokens': mot_model.num_register_tokens,
        'intermediate_size': mot_model.blocks[0].ffn.fc1[0].out_features,
        'layer_norm_eps': mot_model.ln_post.eps,
        'rope_theta': mot_model.rope_theta,
        'hidden_act': 'gelu',
        'use_gated_mlp': False,
        'query_bias': True,
        'key_bias': False,
        'value_bias': True,
        'proj_bias': True,
        'mlp_bias': True,
    }
    for field, value in expected.items():
        actual = getattr(config, field)
        if actual != value:
            raise ValueError(f'Incompatible DINOv3 {field}: got {actual!r}, expected {value!r}.')

    n_mod_slots = mot_model._n_mod_slots

    emb = hf_model.embeddings
    for name, embed in zip(mot_model.modality_names, mot_model._embeds):
        if name in ('rgb', 'ycbcr_q'):
            _copy_patch_embed(embed, emb.patch_embeddings)
        elif name == 'fft':
            embed.proj.weight.copy_(emb.patch_embeddings.weight[:, :, ::2, ::2])
            embed.proj.bias.copy_(emb.patch_embeddings.bias)
        else:
            _copy_dwt_patch_embed(embed, emb.patch_embeddings)

    # Initialize both view CLS tokens and all fusion queries from the DINOv3 CLS.
    cls = emb.cls_token.data                            # (1, 1, D)
    for name in mot_model.modality_names:
        getattr(mot_model, f'cls_token_{name}').copy_(cls)

    if mot_model.num_fusion_queries:
        mot_model.cls_token_fusion.copy_(cls)

    if config.num_register_tokens > 0:
        reg = emb.register_tokens.data                   # (1, R, D)
        for name in mot_model.modality_names:
            getattr(mot_model, f'register_tokens_{name}').copy_(reg)


    _copy_layer_norm(mot_model.ln_post, hf_model.norm)

    for mot_block, hf_layer in zip(mot_model.blocks, hf_model.layer):
        _copy_block(mot_block, hf_layer, n_mod_slots=n_mod_slots)
