"""NS-Net (Decoupling CLIP Semantic Information through NULL-Space for Generalizable AI-Generated Image Detection,
IEEE TMM 2026, arXiv 2508.01248).

Official repo: github.com/HorizonTEL/NS-Net (commit 930c8aa; no LICENSE file, see LICENSES.md). A CLIP ViT-L/14 image
encoder with LoRA (rank 6, alpha 6, dropout 0.8 on q, k, v of all 24 blocks) and a linear head. The image features are
projected onto the null space of the CLIP *text* embeddings of the image captions, which removes the semantic content
the captions describe and leaves the artifact signal:

    caption        = BLIP(original image)                       # Salesforce/blip-image-captioning-base, greedy
    features       = CLIP.encode_image(patch-selection image)    # [B, 768]  (24 low + 25 high entropy 32x32 patches)
    text_features  = CLIP.encode_text(tokenize(caption))         # [B, 768]  (the BATCH's captions)
    U, S, Vt       = svd(text_features);  rank = (S > 1e-10).sum()
    P              = V_null V_null^T,  V_null = Vt[rank:].T      # projector onto the null space of the text features
    logit          = fc(features @ P);   P(fake) = sigmoid(logit)

``SynthScopeNSNetModel`` keeps the official parameter names (``clip_model.*`` with the vendored LoRA layers of
``official/loralib.py``, and ``fc.*``), so the official ``model_epoch_best.pth`` loads key-for-key as ``ns_net.pth``. The
BLIP captioner lives under ``captioner.`` (``pretrained_prefixes``): it is read from its own release, not from the
checkpoint, and is frozen and kept in eval mode, also while the detector trains.

Input contract: ``forward`` takes the tensor of the ``ns_net_views`` transform step (``preprocess.NSNetViews``),
[B, 2, 3, 384, 384]: view 0 is the BLIP pixel tensor of the original image, view 1 is the ImageNet-normalized Patch-Selection
224x224 image in its top-left corner. It returns raw logits [B, 1].

The null space is built batch-wise from the text embeddings of the images scored together (paper Sec. III-B; the official
test batch is 32), so a score depends on the other captions in its batch. ``forward_features`` is the official
``CLIPModel.forward`` unchanged. In ``eval()`` the LoRA layers merge ``B @ A * scaling`` into the weights in place and
``train()`` subtracts it again (``official/loralib.py``). ``state_dict()`` always returns the UNMERGED weights (the form of the
official release; the live parameters are not touched), so a checkpoint saved after a validation pass in eval mode loads like
any other, and ``load_state_dict`` takes unmerged weights also into a model that is currently merged.

Training: ``compute_loss`` is the official objective (``networks/trainer.py``): 0.2 x BCE with logits + 0.8 x a supervised
contrastive loss (temperature 0.07) on the projected features, with only the LoRA tensors and the head trainable. The official
code reads precomputed captions; here they are generated from view 0 on the fly (the same greedy BLIP captions).
"""
import types

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from clip.model import CLIP
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer, BertTokenizer, BlipConfig, BlipForConditionalGeneration

from .official.loralib import LoRALayer, apply_lora, mark_only_lora_as_trainable

# OpenAI CLIP ViT-L/14 (the official ``--backbone ViT-L/14``), for building it without the download.
CLIP_VITL14 = dict(embed_dim=768, image_resolution=224, vision_layers=24, vision_width=1024, vision_patch_size=14,
                   context_length=77, vocab_size=49408, transformer_width=768, transformer_heads=12,
                   transformer_layers=12)
BLIP_REPO = "Salesforce/blip-image-captioning-base"
BLIP_REVISION = "82a37760796d32b1411fe092ab5d4e227313294b"


class SupervisedContrastiveLoss(nn.Module):
    """The official ``networks/SupervisedContrastiveLoss.py``, unchanged."""

    def __init__(self, temperature=0.07):
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        features = F.normalize(features, dim=1)

        batch_size = features.shape[0]

        similarity_matrix = torch.matmul(features, features.T) / self.temperature

        mask_self = torch.eye(batch_size, dtype=torch.bool, device=features.device)
        similarity_matrix.masked_fill_(mask_self, -float('inf'))

        labels_matrix = labels.expand(batch_size, batch_size)
        labels_matrix_T = labels_matrix.T
        mask_positives = labels_matrix == labels_matrix_T
        mask_positives.masked_fill_(mask_self, False)

        loss = 0.0
        for i in range(batch_size):
            if not mask_positives[i].any():
                continue

            positive_similarities = similarity_matrix[i][mask_positives[i]]

            logits = similarity_matrix[i]
            log_prob = positive_similarities - torch.logsumexp(logits, dim=0)

            loss -= log_prob.sum() / mask_positives[i].sum()

        return loss / batch_size


def random_tokenizer(vocab_size: int) -> BertTokenizer:
    """A tokenizer over ``vocab_size`` placeholder words, for a randomly initialised captioner (smoke test)."""
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    words = specials + [f"w{i}" for i in range(vocab_size - len(specials))]
    return BertTokenizer(vocab={w: i for i, w in enumerate(words)})


class SynthScopeNSNetModel(nn.Module):
    """The official NS-Net detector (CLIP ViT-L/14 + LoRA + null-space projection + linear head) with its BLIP
    captioner, configured from SynthScope's ModelConfig."""

    pretrained_prefixes = ("captioner.",)

    def __init__(self, config: DictConfig):
        super().__init__()
        mc = config.ModelConfig
        # clip_pretrained false: build the architecture only (the checkpoint has every CLIP tensor), else the OpenAI weights.
        # clip_config: overrides of the ViT-L/14 constructor fields (a tiny CLIP for the smoke test).
        if mc.get("clip_pretrained", False):
            self.clip_model = clip.load("ViT-L/14", device="cpu", jit=False)[0]
        else:
            clip_config = OmegaConf.to_container(mc.clip_config, resolve=True) if mc.get("clip_config") else {}
            self.clip_model = CLIP(**dict(CLIP_VITL14, **clip_config)).float()
        lora = types.SimpleNamespace(encoder="vision", backbone="ViT-L/14", position=mc.get("lora_position", "all"),
                                     params=list(mc.get("lora_params", ["q", "k", "v"])), r=mc.get("lora_r", 6),
                                     alpha=mc.get("lora_alpha", 6), dropout_rate=mc.get("lora_dropout", 0.8))
        apply_lora(lora, self.clip_model)
        mark_only_lora_as_trainable(self.clip_model)
        self.fc = nn.Linear(self.clip_model.visual.proj.shape[1], 1)

        # blip_path: a folder with the BLIP base release; null -> the pinned Hugging Face revision. blip_config: a
        # randomly initialised tiny captioner instead (BlipConfig kwargs; the smoke test).
        blip_config = mc.get("blip_config")
        if blip_config:
            config_blip = BlipConfig(**OmegaConf.to_container(blip_config, resolve=True))
            self.captioner = BlipForConditionalGeneration(config_blip)
            self.tokenizer = random_tokenizer(config_blip.text_config.vocab_size)
        else:
            blip_path = mc.get("blip_path")
            source, extra = (str(blip_path), {}) if blip_path else (BLIP_REPO, {"revision": BLIP_REVISION})
            self.captioner = BlipForConditionalGeneration.from_pretrained(source, dtype=torch.float32, **extra)
            self.tokenizer = AutoTokenizer.from_pretrained(source, **extra)
        self.captioner.requires_grad_(False)
        self.train()

    def train(self, mode: bool = True):
        super().train(mode)
        self.captioner.eval()          # frozen: no dropout, whatever the detector's mode
        return self

    def lora_layers(self, merged: bool | None = None):
        """``(name, layer)`` of the vendored LoRA layers, only those whose ``merged`` flag equals ``merged`` if given."""
        return [(n, m) for n, m in self.named_modules()
                if isinstance(m, LoRALayer) and (merged is None or m.merged == merged)]

    def state_dict(self, *args, **kwargs):
        """``nn.Module.state_dict`` with the LoRA weights unmerged: for a layer that is merged (eval mode) the weight
        entry is ``weight - B @ A * scaling`` (a detached copy, what ``train()`` would restore; the live parameter keeps
        its merged value), so eval-mode and train-mode state dicts agree and the official ``model_epoch_best.pth``
        layout is kept."""
        state = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        with torch.no_grad():
            for name, layer in self.lora_layers(merged=True):
                for param_name in layer.params_with_lora:
                    key = f"{prefix}{name}.{param_name}"
                    state[key] = state[key].detach().clone() - layer.merge_BA(param_name).detach() * layer.scaling
        return state

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """``nn.Module.load_state_dict`` for unmerged weights (the official release, ``state_dict()``): a layer that is
        currently merged is unmerged first and merged again with the loaded A and B, so the live weights stay
        consistent with the ``merged`` flag. In train mode (how the engine loads) this is plain ``load_state_dict``."""
        merged = self.lora_layers(merged=True)
        with torch.no_grad():
            for _, layer in merged:
                layer.sub_lora_data()
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        finally:
            with torch.no_grad():
                for _, layer in merged:
                    layer.add_lora_data()

    @torch.no_grad()
    def caption(self, blip_pixels: torch.Tensor) -> list[str]:
        """BLIP captions of [B, 3, 384, 384] BLIP pixel values: greedy ``generate`` with the model's default generation
        config, decoded with ``skip_special_tokens=True`` (the official ``image_to_text.py``)."""
        ids = self.captioner.generate(pixel_values=blip_pixels)
        return self.tokenizer.batch_decode(ids, skip_special_tokens=True)

    def forward_features(self, x, text):
        """The official ``CLIPModel.forward``: [B, 3, 224, 224] ImageNet-normalized pixels and B captions ->
        ``{"label": [B, 1] logits, "features_artifact": [B, 768] projected features}``."""
        features = self.clip_model.encode_image(x)
        text_tokens = clip.tokenize(text).to(x.device)
        text_features = self.clip_model.encode_text(text_tokens)

        U, S, Vt = torch.linalg.svd(text_features, full_matrices=True)
        rank = (S > 1e-10).sum().item()
        V_null = Vt[rank:, :].T
        projection_matrix = V_null @ V_null.T
        features_artifact = features @ projection_matrix

        labels = self.fc(features_artifact)
        return {'label': labels, 'features_artifact': features_artifact}

    def forward(self, images):
        """[B, 2, 3, 384, 384] views (see the module docstring) -> fake logits [B, 1]."""
        captions = self.caption(images[:, 0])
        return self.forward_features(images[:, 1, :, :224, :224], captions)["label"].float()

    def compute_loss(self, batch):
        images, labels = batch[0], batch[1]
        captions = self.caption(images[:, 0])
        output = self.forward_features(images[:, 1, :, :224, :224], captions)
        labels = labels.to(output["label"].device).float()
        loss = (0.2 * F.binary_cross_entropy_with_logits(output["label"].squeeze(1), labels)
                + 0.8 * SupervisedContrastiveLoss()(output["features_artifact"], labels))
        # Two-column [-logit, logit] so the trainer's metrics (argmax / softmax[:, 1]) read the single logit right.
        logits = output["label"][:, 0].float()
        return {"loss": loss, "outputs": torch.stack([-logits, logits], dim=1)}
