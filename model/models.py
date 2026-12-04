"""The four required models (proposal 4.4) and nothing else.

  C0  post-only conventional CNN               (no pre-storm information)
  C1  pre/post Siamese conventional CNN        (shared weights, explicit difference)
  F0  frozen foundation-model paired baseline  (mean pooling)
  F1  frozen foundation model + gated attention MIL over post views

Do not add a fifth architecture. If F1 is unstable, the proposal says to stop
and report F0/C1 as the final comparison.
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C


# ------------------------------------------------------------- backbones
def build_backbone(name: str, pretrained: bool = True):
    """Return (encoder, feature_dim). Encoder maps [N,3,H,W] -> [N,D]."""
    if name.startswith("dinov2"):
        try:
            m = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
            dim = int(m.embed_dim)

            class Enc(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.m = m

                def forward(self, x):
                    # DINOv2 patch size is 14: resize to a multiple of 14
                    s = (x.shape[-2] // 14) * 14
                    if s != x.shape[-2] or s != x.shape[-1]:
                        x = F.interpolate(x, size=(s, s), mode="bilinear",
                                          align_corners=False)
                    return self.m(x)

            return Enc(), dim
        except Exception as ex:                             # offline / no cache
            raise RuntimeError("DINOv2 unavailable; foundation run stopped") from ex

    from torchvision import models as tv
    if name == "resnet18":
        w = tv.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            m = tv.resnet18(weights=w)
        except Exception as ex:
            # Previously this fell back silently to an untrained network, which
            # makes results irreproducible. Fail loudly instead (use
            # --no-pretrained to train from scratch on purpose).
            raise RuntimeError(
                "ImageNet ResNet-18 weights could not be loaded; check network "
                "access or the torch hub cache") from ex
        dim = m.fc.in_features
        m.fc = nn.Identity()
        return m, dim
    if name == "resnet50":
        w = tv.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        try:
            m = tv.resnet50(weights=w)
        except Exception as ex:
            # Previously this fell back silently to an untrained network, which
            # makes results irreproducible. Fail loudly instead (use
            # --no-pretrained to train from scratch on purpose).
            raise RuntimeError(
                "ImageNet ResNet-50 weights could not be loaded; check network "
                "access or the torch hub cache") from ex
        dim = m.fc.in_features
        m.fc = nn.Identity()
        return m, dim
    raise ValueError(f"unknown backbone {name}")


# ------------------------------------------------------------ aggregation
class GatedAttentionMIL(nn.Module):
    """Ilse et al. (2018) gated attention pooling over a variable-size bag."""

    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.V = nn.Linear(dim, hidden)
        self.U = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, h: torch.Tensor):
        if h.shape[0] == 0:
            return h.new_zeros(h.shape[-1]), h.new_zeros(0)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))   # [N,1]
        a = torch.softmax(a.squeeze(-1), dim=0)                        # [N]
        return (a.unsqueeze(-1) * h).sum(0), a


def mean_pool(h: torch.Tensor) -> torch.Tensor:
    return h.mean(0) if h.shape[0] else h.new_zeros(h.shape[-1])


# ----------------------------------------------------------- full models
class OverwashModel(nn.Module):
    def __init__(self, variant: str, backbone: str = "resnet18",
                 pretrained: bool = True, dropout: float = 0.3,
                 use_difference: bool = True):
        super().__init__()
        if variant not in C.MODELS:
            raise ValueError(f"variant must be one of {C.MODELS}")
        self.variant = variant
        self.use_difference = use_difference
        self.frozen = variant in ("F0", "F1")
        self.encoder, dim = build_backbone(backbone, pretrained)
        if self.frozen:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()
        self.dim = dim

        if variant == "C0":
            in_dim = dim
        elif use_difference:
            in_dim = dim * 3                      # [post, pre, post - pre]
        else:
            in_dim = dim * 2                      # concatenation-only ablation

        self.attn = GatedAttentionMIL(in_dim) if variant == "F1" else None
        self.head = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_zeros(0, self.dim)
        if self.frozen:
            with torch.no_grad():
                return self.encoder(x).float()
        return self.encoder(x)

    def forward_bag(self, pre: torch.Tensor, post: torch.Tensor,
                    feats: dict | None = None):
        """One unit -> (logit, attention weights or None)."""
        h_post = feats["post"] if feats else self.encode(post)
        if self.variant == "C0":
            return self.head(mean_pool(h_post).unsqueeze(0)).squeeze(), None

        h_pre = feats["pre"] if feats else self.encode(pre)
        m_pre = mean_pool(h_pre)

        if self.variant == "F1":
            if h_post.shape[0] == 0:
                z = torch.zeros(1, self.head[0].in_features, device=m_pre.device)
                return self.head(z).squeeze(), None
            ref = m_pre.unsqueeze(0).expand_as(h_post)
            parts = [h_post, ref] + ([h_post - ref] if self.use_difference else [])
            inst = torch.cat(parts, dim=-1)        # [N, in_dim] one row per post view
            z, a = self.attn(inst)
            return self.head(z.unsqueeze(0)).squeeze(), a

        m_post = mean_pool(h_post)
        parts = [m_post, m_pre] + ([m_post - m_pre] if self.use_difference else [])
        z = torch.cat(parts, dim=-1)
        return self.head(z.unsqueeze(0)).squeeze(), None

    def forward(self, batch: list[dict], device) -> torch.Tensor:
        return torch.stack([
            self.forward_bag(b["pre"].to(device), b["post"].to(device))[0]
            for b in batch])

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
