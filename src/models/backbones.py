"""
Pre-trained backbone wrappers used across all methods.

Backbones:
  - DINOv2Encoder   : ViT-B/14-reg4 from timm (used by KAIST Dual-KD, UniAS)
  - WideResNet50Extractor : WRN50 from timm (used by GCAFlow)
  - CLIPEncoder     : ViT-L/14 from open_clip (used by PA-CLIP)
"""
from typing import List, Tuple, Dict
import torch
import torch.nn as nn
import timm
import open_clip


class DINOv2Encoder(nn.Module):
    """
    DINOv2 ViT-B/14 with 4 registers (vit_base_patch14_reg4_dinov2).
    Returns intermediate patch-token feature maps and class tokens from all layers.

    forward(x) → {
        'patch_tokens': list of (B, N_patches, C) per layer,
        'cls_tokens'  : list of (B, C) per layer  (length = n_blocks),
    }
    """
    def __init__(self, pretrained: bool = True, frozen: bool = True):
        super().__init__()
        self.model = timm.create_model(
            "vit_base_patch14_reg4_dinov2",
            pretrained=pretrained,
            num_classes=0,
        )
        self.patch_size = 14
        self.embed_dim  = self.model.embed_dim   # 768
        self.n_blocks   = len(self.model.blocks) # 12
        if frozen:
            for p in self.parameters():
                p.requires_grad_(False)

    @property
    def num_patches_per_side(self):
        return self.model.patch_embed.grid_size  # (h, w)

    def forward(self, x: torch.Tensor) -> Dict:
        B = x.shape[0]
        patch_tokens, cls_tokens = [], []

        # manual forward to capture all intermediate outputs
        x_ = self.model.patch_embed(x)
        cls_token = self.model.cls_token.expand(B, -1, -1)
        # registers
        reg_tokens = self.model.reg_tokens.expand(B, -1, -1) if hasattr(self.model, 'reg_tokens') else None

        if reg_tokens is not None:
            x_ = torch.cat([cls_token, reg_tokens, x_], dim=1)
        else:
            x_ = torch.cat([cls_token, x_], dim=1)

        x_ = self.model.patch_embed.norm(x_) if hasattr(self.model.patch_embed, 'norm') else x_
        x_ = self.model.pos_drop(x_ + self.model.pos_embed) if hasattr(self.model, 'pos_drop') else x_ + self.model.pos_embed

        n_reg = reg_tokens.shape[1] if reg_tokens is not None else 0

        for block in self.model.blocks:
            x_ = block(x_)
            cls_tok = x_[:, 0]               # (B, C)
            pat_tok = x_[:, 1 + n_reg:]      # (B, N, C)
            cls_tokens.append(cls_tok)
            patch_tokens.append(pat_tok)

        x_ = self.model.norm(x_)
        cls_tokens[-1] = x_[:, 0]
        patch_tokens[-1] = x_[:, 1 + n_reg:]

        return {"patch_tokens": patch_tokens, "cls_tokens": cls_tokens}

    def get_spatial_features(self, x: torch.Tensor, layers: List[int] = None) -> List[torch.Tensor]:
        """
        Extract patch tokens from specified layers and reshape to (B, C, H, W).
        Default: last 4 layers.
        """
        out = self.forward(x)
        if layers is None:
            layers = list(range(self.n_blocks - 4, self.n_blocks))
        H, W = self.num_patches_per_side
        feats = []
        for l in layers:
            tok = out["patch_tokens"][l]  # (B, N, C)
            feat = tok.permute(0, 2, 1).reshape(tok.shape[0], -1, H, W)
            feats.append(feat)
        return feats


class WideResNet50Extractor(nn.Module):
    """
    WideResNet-50 multi-scale feature extractor.
    Extracts features from stages 1, 2, 3 (before the final avg pool).
    Returns: [feat_s1, feat_s2, feat_s3]  shapes: (B, C, H/4, W/4) etc.
    """
    def __init__(self, pretrained: bool = True, frozen: bool = True):
        super().__init__()
        wrn = timm.create_model("wide_resnet50_2", pretrained=pretrained, features_only=True)
        # WRN50 feature indices: 0=stem, 1=layer1, 2=layer2, 3=layer3, 4=layer4
        self.stem    = nn.Sequential(wrn.conv1, wrn.bn1, wrn.act1, wrn.maxpool)
        self.layer1  = wrn.layer1
        self.layer2  = wrn.layer2
        self.layer3  = wrn.layer3

        self.out_channels = [256, 512, 1024]  # after layer1/2/3

        if frozen:
            for p in self.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        f1 = self.layer1(x)   # (B, 256, H/4,  W/4)
        f2 = self.layer2(f1)  # (B, 512, H/8,  W/8)
        f3 = self.layer3(f2)  # (B,1024, H/16, W/16)
        return [f1, f2, f3]


class CLIPEncoder(nn.Module):
    """
    CLIP ViT-L/14 encoder via open_clip.
    Provides visual patch features + text embeddings used by PA-CLIP.
    """
    def __init__(
        self,
        model_name: str = "ViT-L-14",
        pretrained: str = "openai",
        frozen: bool = True,
    ):
        super().__init__()
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model     = model
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.embed_dim = model.visual.output_dim

        if frozen:
            for p in self.parameters():
                p.requires_grad_(False)

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(x)

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(next(self.parameters()).device)
        return self.model.encode_text(tokens)

    def get_patch_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (cls_token, patch_tokens).
        Hooks into the CLIP visual transformer to get all patch embeddings.
        """
        visual = self.model.visual
        # Use the transformer's forward hooks
        features = {}

        def hook(m, inp, out):
            features["tokens"] = out

        handle = visual.transformer.register_forward_hook(hook)
        _ = visual(x)
        handle.remove()

        tokens = features["tokens"]  # (B, N+1, C) for ViT-L/14
        cls   = tokens[:, 0]
        patch = tokens[:, 1:]
        return cls, patch
