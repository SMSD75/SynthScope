"""Export a SynthScope-trained MoE-JEPA checkpoint in the release format (the official scripts/export_checkpoint.py).

The trainer saves the full state dict (``model_best.pth``, incl. the frozen V-JEPA 2 backbone and shared experts). The
release keeps only the trained tensors (routers and routed experts of the MoE blocks, MIL pooler, noise stream, fusion,
classifier), the same keys the official ``is_trained`` keeps, as safetensors with the release's metadata; the engine
rebuilds the rest from ``facebook/vjepa2-vitl-fpc64-256``. No model is built.

    python -m models.image.moejepa.export --ckpt <save_path>/model_best.pth --out moejepa_sidset_trained.safetensors \\
        [--epoch E --global-step S]

``--epoch`` / ``--global-step`` go into the metadata as strings, as Lightning's (the release: epoch 14, global_step
98445 = 15 x 6563, i.e. the 0-based best epoch and the optimizer steps done by its end).
"""
from __future__ import annotations

import argparse
import json

import torch
from safetensors.torch import save_file

TRAINED_BACKBONE_KEYS = (".mlp.router.", ".mlp.routed_experts.")
# The released moejepa_sidset.safetensors' hyper_parameters (the official train.py args), in its order.
HYPER_PARAMETERS = {"num_experts": 6, "lr": 1e-05, "aux_loss_weight": 0.1, "router_temperature": 0.5,
                    "weight_decay": 0.05, "train_last_n_layers": 3, "lambda_energy": 0.9, "unfreeze_last_n_blocks": 0,
                    "pooling_strategy": "mil", "top_k": 2, "do_noise_stream": True, "out_classes": 3}


def is_trained(key: str) -> bool:
    """The official filter: everything outside the backbone, plus the MoE routers and routed experts inside it."""
    return not key.startswith("model.") or any(t in key for t in TRAINED_BACKBONE_KEYS)


def export(state_dict: dict, out: str, epoch: int | None = None, global_step: int | None = None) -> dict:
    """Write the trained tensors of ``state_dict`` to ``out``; returns the exported dict."""
    trained = {k: v.contiguous() for k, v in state_dict.items() if is_trained(k)}
    if not any(".mlp.router." in k for k in trained):
        raise ValueError("no MoE router tensors: not a MoE-JEPA state dict")
    metadata = {"hyper_parameters": json.dumps(HYPER_PARAMETERS)}
    if epoch is not None:
        metadata["epoch"] = str(epoch)
    if global_step is not None:
        metadata["global_step"] = str(global_step)
    save_file(trained, out, metadata=metadata)
    return trained


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="the trainer's state dict (e.g. <save_path>/model_best.pth)")
    ap.add_argument("--out", required=True, help="output .safetensors file")
    ap.add_argument("--epoch", type=int, default=None, help="0-based epoch of the checkpoint (metadata)")
    ap.add_argument("--global-step", type=int, default=None, help="optimizer steps at the end of that epoch (metadata)")
    args = ap.parse_args(argv)
    state_dict = torch.load(args.ckpt, map_location="cpu")
    trained = export(state_dict, args.out, args.epoch, args.global_step)
    n_params = sum(v.numel() for v in trained.values())
    print(f"Saved {len(trained)} tensors ({n_params / 1e6:.1f}M params) to {args.out} (the release has 116 tensors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
