import math
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from efficientnet_pytorch import EfficientNet
from flownav.models.pmt.vit import ViT as DINOv3Encoder



class LearnablePositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=5000):
        super(LearnablePositionalEncoding, self).__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.position_embedding = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        position_ids = torch.arange(seq_len, dtype=torch.long, device=x.device)  # (seq_len,)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)  # (batch_size, seq_len)
        position_encoding = self.position_embedding(position_ids)  # (batch_size, seq_len, embed_dim)
        return position_encoding

    
class NoMaD_ViNT(nn.Module):
    def __init__(
        self,
        backbone_path: Path,
        image_size: Tuple[int, int],
        context_size: int = 7,
        depth_encoder: Optional[str] = "efficientnet-b0",
        semantic_encoder: Optional[str] = "efficientnet-b0",
        num_heads: int = 8,
        num_layers: int = 2,
        num_semantic_classes: int = 133,
    ) -> None:
        """
        NoMaD ViNT Encoder class
        """
        super().__init__()
        self.context_size = context_size
        self.num_semantic_classes = num_semantic_classes

        width, height = image_size
        # load backbone DINOv3-s
        self.rgb_encoder = DINOv3Encoder(
            img_size=(height, width),
            backbone_name=backbone_path.as_posix(),
            frozen_encoder=True,
        )
        # load RePoE embedding periods
        periods = torch.tensor(self.rgb_encoder.backbone.config.nav_rope_periods)
        self.rgb_encoder.backbone.rope_embeddings.inv_freq.copy_(periods.reciprocal())
        self.num_rgb_features = self.rgb_encoder.backbone.embed_dim


        # Initialize the depth encoder
        if depth_encoder.split("-")[0] == "efficientnet":
            self.depth_encoder = EfficientNet.from_name(
                depth_encoder,
                in_channels=3,
                image_size=(height, width),
            )
            self.depth_encoder = replace_bn_with_gn(self.depth_encoder)
            self.num_depth_features = self.depth_encoder._fc.in_features
            self.depth_encoder_type = "efficientnet"
        else:
            raise NotImplementedError

        # Initialize the semantic encoder
        if semantic_encoder.split("-")[0] == "efficientnet":
            self.semantic_encoder = EfficientNet.from_name(
                semantic_encoder, 
                in_channels=num_semantic_classes,
                image_size=(height, width),
            )
            self.semantic_encoder = replace_bn_with_gn(self.semantic_encoder)
            self.num_semantic_features = self.semantic_encoder._fc.in_features
            self.semantic_encoder_type = "efficientnet"
        else:
            raise NotImplementedError

        
        # Initialize compression layers if necessary
        if self.num_depth_features != self.num_rgb_features:
            self.compress_depth_enc = nn.Linear(self.num_depth_features, self.num_rgb_features)
        else:
            self.compress_depth_enc = nn.Identity()

        if self.num_semantic_features != self.num_rgb_features:
            self.compress_semantic_enc = nn.Linear(self.num_semantic_features, self.num_rgb_features)
        else:
            self.compress_semantic_enc = nn.Identity()


        # calculate the number of tokens
        patch_h, patch_w = self.rgb_encoder.backbone.patch_embed.patch_size
        rgb_tokens = (
            (self.context_size + 1)
            * (height // patch_h)
            * (width // patch_w)
        )

        depth_tokens = math.ceil(height / 32) * math.ceil(width / 32)
        semantic_tokens = depth_tokens
        total_tokens = rgb_tokens + depth_tokens + semantic_tokens

        # initialize learnable position encoding and learnable query
        self.former_query = LearnablePositionalEncoding(
            self.num_rgb_features,
            (context_size + 1) * 16,
        )
        self.former_pe = LearnablePositionalEncoding(
            self.num_rgb_features,
            total_tokens,
        )

        # Initialize self-attention and cross-attention layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.num_rgb_features,
            nhead=num_heads,
            batch_first=True,
        )
        self.former_net = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers,
        )

        self.project_layer = nn.Linear(
            self.num_rgb_features,
            self.num_rgb_features,
        )



    def forward(
        self,
        obs_rgb: torch.Tensor,
        obs_depth: torch.Tensor,
        obs_semantic: torch.Tensor,
    ) -> torch.Tensor:
        """
        obs_rgb:      [B, T, 3, H, W]
        obs_depth:    [B, 3, H, W]
        obs_semantic: [B, H, W]
        """
        device = obs_rgb.device
        B, T, C, H, W = obs_rgb.shape
        backbone = self.rgb_encoder.backbone

        with torch.no_grad():
            # Scope TF32 matmuls to the frozen backbone on this single-GPU run.
            enable_tf32 = obs_rgb.is_cuda and not torch.backends.cuda.matmul.allow_tf32
            if enable_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
            try:
                rgb = obs_rgb.reshape(B * T, C, H, W)
                rope = backbone.rope_embeddings(rgb)
                rgb_encoding = backbone.patch_embed(rgb)

                for layer in backbone.blocks:
                    rgb_encoding = layer(
                        rgb_encoding,
                        attention_mask=None,
                        position_embeddings=rope,
                    )
            finally:
                if enable_tf32:
                    torch.backends.cuda.matmul.allow_tf32 = False

            rgb_encoding = backbone.norm(rgb_encoding)

            # only keep the image tokens, remove CLS and register tokens.
            rgb_encoding = rgb_encoding[:, backbone.num_prefix_tokens:, :]
            rgb_encoding = rgb_encoding.reshape(B, -1, self.num_rgb_features)

        # Depth encoding
        depth_encoding = self.depth_encoder.extract_features(obs_depth)
        depth_encoding = depth_encoding.flatten(2).transpose(1, 2)
        depth_encoding = self.compress_depth_enc(depth_encoding)

        # Semantic encoding：use 133 one hot compression
        semantic_input = F.one_hot(
            obs_semantic,
            num_classes=self.num_semantic_classes + 1,
        )[..., 1:]
        semantic_input = semantic_input.permute(0, 3, 1, 2).float()

        semantic_encoding = self.semantic_encoder.extract_features(semantic_input)
        semantic_encoding = semantic_encoding.flatten(2).transpose(1, 2)
        semantic_encoding = self.compress_semantic_enc(semantic_encoding)

        # concatenate all tokens and add positional encoding
        former_token = torch.cat(
            (rgb_encoding, depth_encoding, semantic_encoding),
            dim=1,
        )
        former_token = former_token + self.former_pe(former_token)

        # use leanrnable query
        former_query = self.former_query(
            torch.zeros(
                (B, (self.context_size + 1) * 16, self.num_rgb_features),
                device=device,
            )
        )

        memory_token = self.former_net(former_query, former_token)
        memory_token = self.project_layer(memory_token)

        return memory_token




# Utils for Group Norm
def replace_bn_with_gn(
    root_module: nn.Module, features_per_group: int = 16
) -> nn.Module:
    replace_submodules(
        root_module=root_module,
        predicate=lambda x: isinstance(x, nn.BatchNorm2d),
        func=lambda x: nn.GroupNorm(
            num_groups=x.num_features // features_per_group, num_channels=x.num_features
        ),
    )
    return root_module


def replace_submodules(
    root_module: nn.Module,
    predicate: Callable[[nn.Module], bool],
    func: Callable[[nn.Module], nn.Module],
) -> nn.Module:
    if predicate(root_module):
        return func(root_module)

    bn_list = [
        k.split(".")
        for k, m in root_module.named_modules(remove_duplicate=True)
        if predicate(m)
    ]
    for *parent, k in bn_list:
        parent_module = root_module
        if len(parent) > 0:
            parent_module = root_module.get_submodule(".".join(parent))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)
    bn_list = [
        k.split(".")
        for k, m in root_module.named_modules(remove_duplicate=True)
        if predicate(m)
    ]
    assert len(bn_list) == 0
    return root_module