"""ReMoT (Reading, Not Adapting: Unlocking Frozen Visual Knowledge for AI-Generated Image Detection, arXiv 2611.34719).

Official repo: github.com/yunncheng/ReMoT (code Apache-2.0; the released weights hold DINOv3, under the DINOv3 License).
A frozen DINOv3 ViT-L/16 reads two aligned views of the image, the RGB pixels and their one-level wavelet (DWT)
subbands, as two token streams in one joint attention per block (staged: each view attends only to itself for the
first ``fusion_split_layer`` blocks; later, its register and patch tokens also read the other view's registers and
patches, patches only within ``crossmodal_window``). Fusion queries read both streams in every block and a linear head
on them gives the logits; only the queries and that head are trained (3,074 parameters):

    rgb    = ImageNet-normalized x                          # [B, 3, 336, 336]
    dwt    = DWT(x) (db2, J=1, zero mode), [LL, LH, HL, HH]  # [B, 12, 168, 168], on the un-normalized x
    tokens = [CLS_rgb, reg_rgb, patches_rgb, CLS_dwt, reg_dwt, patches_dwt, fusion query]
    logits = head_fusion(ln_post(blocks(tokens))[fusion query])   # [B, 2]
    P(fake) = softmax(logits)[:, 1]

``SynthScopeReMoTModel`` *is* the official ``ReMoT`` class (vendored in ``official/``) in the layout of the official
evaluation model (models/build.py ``build_evaluation_model``): the two views share one physical backbone slot
(``slot_mapping=(0, 0)``; both slots hold the same frozen DINOv3 weights), the auxiliary per-view heads are pruned and
the released model's two identical fusion queries are stored as one, with the official log(2) attention bias that keeps
the computation of two (``restore_query_multiplicity``). The released ``remot-vitl16.pth`` (DINOv3 backbone + readout)
therefore loads strictly as ``remot.pth`` with no key remap, and inference needs no gated DINOv3 download.

Input contract: ``forward`` takes [B, 3, 336, 336] float images in [0, 1], the official eval transform's output
(``resize_short_336_bicubic``, ``center_crop_336``, ``to_dtype``: no normalization). The RGB view is
normalized and the DWT view computed (fp32) inside ``forward``, as the official dataset does per image.

Training: as the official recipe, only ``cls_token_fusion`` and ``head_fusion`` are trainable
(``restore_query_multiplicity`` with ``allow_training=True`` averages the query gradient over its two logical copies and
refuses a forward pass in train mode after the trainable set changed or a dropout was enabled). ``compute_loss`` is the
official cross-entropy on the fused logits with class weights [1, ``cls_weight_fake``]; the official ``lambda_fuse``
schedule (0.5 for the first 30% of the epochs, then 1) only scales that loss (the auxiliary heads are off), and
SynthScope does not apply it. Set ``dinov3_path`` to a local HF DINOv3 ViT-L/16 directory to train from the official
initialisation (the DINOv3 weights, layer scale and RoPE augmentation of its config); with ``dinov3_path`` null the
model is randomly initialised (the weights come from ``remot.pth``) and the RoPE augmentation is off, as in the
official evaluation model.
"""
import types

import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from transformations import IMAGENET_MEAN, IMAGENET_STD

from .official.dwt import extract_dwt
from .official.init_from_dinov3 import DINOv3ViTConfig, init_from_dinov3, load_dinov3_config, load_dinov3_vit
from .official.remot import ReMoT
from .official.weight_sharing import prune_disabled_auxiliary_heads, restore_query_multiplicity

# The released model has two identical fusion queries (args.num_fusion_queries=2), stored as one
# (shared_metadata.collapsed_fusion_original_count).
RELEASED_FUSION_QUERIES = 2


def _official_dinov3_layout(hf_model):
    """The DINOv3ViTModel attributes the official ``init_from_dinov3`` reads (``embeddings``, ``layer``, ``norm``). The
    official code pins transformers 4.57, whose model holds its blocks at ``layer``; transformers 5 moved them to
    ``model.layer``, so a view with the 4.x name is passed instead (the modules themselves are unchanged)."""
    if hasattr(hf_model, "layer"):
        return hf_model
    return types.SimpleNamespace(embeddings=hf_model.embeddings, layer=hf_model.model.layer, norm=hf_model.norm)


class SynthScopeReMoTModel(ReMoT):
    """The official ReMoT detector in its evaluation layout, configured from SynthScope's ModelConfig."""

    def __init__(self, config: DictConfig):
        mc = config.ModelConfig
        # dinov3_path null: random init (remot.pth has the weights); a local HF DINOv3 directory (config.json +
        # weights): the official training initialisation, with layer scale and RoPE augmentation from its config.
        dinov3_path = mc.get("dinov3_path")
        dinov3_config, dinov3_options = None, {}
        if dinov3_path:
            if DINOv3ViTConfig is None:
                raise ImportError("ReMoT's dinov3_path initialisation needs transformers >= 4.56 (DINOv3)")
            dinov3_config = load_dinov3_config(str(dinov3_path))
            dinov3_options = dict(layerscale_value=dinov3_config.layerscale_value,
                                  rope_augment_shift=dinov3_config.pos_embed_shift,
                                  rope_augment_jitter=dinov3_config.pos_embed_jitter,
                                  rope_augment_rescale=dinov3_config.pos_embed_rescale)
        # arch_overrides: other ReMoT constructor fields (e.g. a tiny model for the smoke test). The DINOv3 config's
        # options take precedence over an override of the same field.
        arch = {**dict(mc.get("arch_overrides") or {}), **dinov3_options}
        super().__init__(img_size=int(mc.get("img_size", 336)), head_init_scale=0.001, slot_mapping=(0, 0),
                         modalities=("rgb", "dwt"), num_fusion_queries=1, **arch)
        if dinov3_config is not None:
            # Writes physical slot 0 and the single fusion query (= the DINOv3 CLS): the official two-slot, two-query
            # initialisation after share_identical_frozen_slots + collapse_identical_fusion_queries.
            init_from_dinov3(self, _official_dinov3_layout(load_dinov3_vit(str(dinov3_path), dinov3_config)),
                             dinov3_config)
        # The official configure_readout (models/build.py) with both auxiliary heads off, then their removal.
        self.requires_grad_(False)
        self.cls_token_fusion.requires_grad_(True)
        self.head_fusion.requires_grad_(True)
        self.configure_auxiliary_heads({"rgb": False, "dwt": False})
        prune_disabled_auxiliary_heads(self)
        self.cls_weight_fake = float(mc.get("cls_weight_fake", 1.5))
        # Not in the state dict: the checkpoint holds the official keys only.
        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        # Last: it records the trainable set, which must not change afterwards.
        restore_query_multiplicity(self, RELEASED_FUSION_QUERIES, allow_training=True)

    def forward(self, images):
        """[B, 3, H, W] float images in [0, 1] -> logits [B, 2] (index 1 = fake)."""
        x = images.float()
        rgb = (x - self.rgb_mean) / self.rgb_std          # = torchvision Normalize(IMAGENET_MEAN, IMAGENET_STD)
        return super().forward({"rgb": rgb, "dwt": extract_dwt(x)})["cls"].float()

    def compute_loss(self, batch):
        images, labels = batch[0], batch[1]
        logits = self(images)          # through __call__, so the official collapse guard (a forward pre-hook) runs
        weight = torch.tensor([1.0, self.cls_weight_fake], device=logits.device, dtype=logits.dtype)
        loss = F.cross_entropy(logits, labels.long(), weight=weight)
        return {"loss": loss, "outputs": logits}
