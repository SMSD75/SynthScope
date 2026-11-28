# Vendored from github.com/yunncheng/ReMoT (Apache License 2.0, Copyright the ReMoT authors: Guo, Dong and Gu; see
# LICENSE in this folder), commit 7e05de1, file models/weight_sharing.py.
# Unchanged below this header.
"""Share frozen Transformer slots, prune auxiliary heads and collapse symmetric queries."""

import warnings

import torch
from torch import nn

_CONTAINERS = (
    ('ln_attn', 'norms'), ('attn', 'qkv_proj'), ('attn', 'out_proj'),
    ('ls_attn', 'scales'), ('ln_ffn', 'norms'), ('ffn', 'fc1'),
    ('ffn', 'fc2'), ('ls_ffn', 'scales'),
)


def _same_frozen(a, b):
    if isinstance(a, nn.Parameter) or isinstance(b, nn.Parameter):
        return (isinstance(a, nn.Parameter) and isinstance(b, nn.Parameter)
                and not a.requires_grad and not b.requires_grad
                and a.dtype == b.dtype and a.device == b.device
                and a.shape == b.shape and torch.equal(a, b))
    # Conservatively reject subclasses/adapters and any custom behavior.
    if type(a) is not type(b) or type(a) not in (nn.Linear, nn.LayerNorm):
        return False
    if type(a) is nn.Linear and (a.in_features, a.out_features) != (b.in_features, b.out_features):
        return False
    if type(a) is nn.LayerNorm and (a.normalized_shape, a.eps) != (b.normalized_shape, b.eps):
        return False
    ap, bp = dict(a.named_parameters()), dict(b.named_parameters())
    ab, bb = dict(a.named_buffers()), dict(b.named_buffers())
    if ap.keys() != bp.keys() or ab.keys() != bb.keys():
        return False
    if not all(_same_frozen(ap[k], bp[k]) for k in ap):
        return False
    return all(ab[k].dtype == bb[k].dtype and ab[k].device == bb[k].device
               and ab[k].shape == bb[k].shape and torch.equal(ab[k], bb[k]) for k in ab)


def share_identical_frozen_slots(model):
    if hasattr(model, 'shared_slot_representatives'):
        raise ValueError('Transformer slots have already been regrouped')
    if not len(model.blocks):
        raise ValueError('A transformer with no blocks cannot be shared')
    n = model.blocks[0].n_modalities
    for block in model.blocks:
        for part, name in _CONTAINERS:
            if block.n_modalities != n or len(getattr(getattr(block, part), name)) != n:
                raise ValueError('Unexpected slot layout; refusing to share')
    if n < 2:
        warnings.warn('Backbone sharing skipped: only one input modality.', stacklevel=2)
        return model
    reps, mapping = [], []
    for slot in range(n):
        for group, rep in enumerate(reps):
            if all(_same_frozen(getattr(getattr(block, part), name)[rep],
                                getattr(getattr(block, part), name)[slot])
                   for block in model.blocks for part, name in _CONTAINERS):
                mapping.append(group)
                break
        else:
            mapping.append(len(reps))
            reps.append(slot)
    if len(reps) > 1:
        warnings.warn(f'Backbone sharing skipped for incompatible slots: mapping {mapping}. '
                      'Only identical frozen slots can share weights.', stacklevel=2)
    if len(reps) == n:
        return model
    for block in model.blocks:
        for part, name in _CONTAINERS:
            owner = getattr(block, part)
            old = getattr(owner, name)
            cls = nn.ParameterList if isinstance(old, nn.ParameterList) else nn.ModuleList
            setattr(owner, name, cls([old[i] for i in reps]))
            owner.slot_to_group = tuple(mapping)
    model.shared_slot_representatives = tuple(reps)
    model.shared_slot_mapping = tuple(mapping)
    print(f'[shared backbone] logical slots {n}, physical slots {len(reps)}, mapping {mapping}')
    return model


def prune_disabled_auxiliary_heads(model):
    removed = []
    for i, enabled in enumerate(model.auxiliary_head_enabled):
        if enabled:
            continue
        prefix = f'head_{model.modality_names[i]}'
        if model._mod_heads[i] is not None:
            removed.extend(f'{prefix}.{name}' for name in model._mod_heads[i].state_dict())
        setattr(model, prefix, None)
        model._mod_heads[i] = None
    model.removed_auxiliary_keys = tuple(sorted(set(removed) | set(getattr(model, 'removed_auxiliary_keys', ()))))
    return model


def _training_collapse_blocker(model, trainable):
    if any(isinstance(m, nn.Dropout) and m.p != 0 for m in model.modules()):
        return 'dropout can break query symmetry'
    allowed = {'cls_token_fusion'} | {
        f'head_{view}.{name}' for view in (*model.modality_names, 'fusion') for name in ('weight', 'bias')
    }
    # All logical queries use the same deterministic adapters and input stem.
    allowed.update(name for name in trainable if '.lora_A.' in name or '.lora_B.' in name)
    allowed.add('bayar_conv.theta')
    if 'cls_token_fusion' not in trainable or not trainable <= allowed:
        return 'unsupported trainable parameters for symmetric-query training'
    return None


def collapse_identical_fusion_queries(model, *, allow_training=False):
    if model.training and not allow_training:
        raise ValueError('Set model.eval() before collapsing fusion queries')
    if getattr(model, '_collapsed_fusion_query_count', None) is not None:
        raise ValueError('Fusion queries have already been collapsed')
    k = model.num_fusion_queries
    if k < 2:
        warnings.warn('Query collapse skipped: fewer than two queries.', stacklevel=2)
        return model
    queries = model.cls_token_fusion.detach()
    if allow_training:
        trainable = {name for name, param in model.named_parameters() if param.requires_grad}
        reason = _training_collapse_blocker(model, trainable)
        if reason:
            warnings.warn(f'Query collapse skipped: {reason}.', stacklevel=2)
            return model
    if not torch.equal(queries, queries[:, :1].expand_as(queries)):
        warnings.warn('Query collapse skipped: query embeddings differ.', stacklevel=2)
        return model
    layout = model._token_layout()
    fs, fe = layout['fusion_start'], layout['fusion_end']
    for mask in (model.attn_mask_early, model.attn_mask_late):
        if mask is None or mask.dtype != torch.bool or mask.ndim != 2:
            warnings.warn('Query collapse skipped: unsupported attention mask.', stacklevel=2)
            return model
        if not bool(mask[fs:fe, fs:fe].all()) or bool(mask[:fs, fs:fe].any()):
            warnings.warn('Query collapse skipped: unsupported fusion-key access.', stacklevel=2)
            return model
        if not torch.equal(mask[fs:fe], mask[fs:fs+1].expand_as(mask[fs:fe])):
            warnings.warn('Query collapse skipped: asymmetric query attention.', stacklevel=2)
            return model
    model.cls_token_fusion = nn.Parameter(queries[:, :1].clone(), requires_grad=model.cls_token_fusion.requires_grad)
    model.num_fusion_queries = 1
    model._build_and_register_attn_mask()
    # Mask construction happens on CPU; preserve the original model device.
    model.to(queries.device)
    restore_query_multiplicity(model, k, allow_training=allow_training)
    return model


def restore_query_multiplicity(model, k, *, allow_training):
    """Restore the log(K) attention bias and the training gradient for a single stored query."""
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    if allow_training:
        reason = _training_collapse_blocker(model, trainable)
        if reason:
            raise ValueError(reason)
    model._collapsed_fusion_query_count = k

    def check_mode(module, args):
        if module.training and not allow_training:
            raise RuntimeError('Collapsed-query equivalence is inference-only; use the original model for training')
        if module.training and any(isinstance(m, nn.Dropout) and m.p != 0 for m in module.modules()):
            raise RuntimeError('A training option that breaks query equivalence was enabled after collapse')
        if module.training and {n for n, p in module.named_parameters() if p.requires_grad} != trainable:
            raise RuntimeError('Trainable parameters changed after query collapse')

    model.register_forward_pre_hook(check_mode)
    return model
