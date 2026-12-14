"""Compact Convolutional Transformer (CCT-7/3x1) adapted for 112x112 flower crops.

Explicit PyTorch implementation (trained strictly from scratch, no torchvision.models):
- 3-stage Convolutional Tokenizer with BatchNorm (112 -> 56 -> 28 -> 14, 196 spatial tokens)
- 2D learnable positional embeddings (with bilinear interpolation fallback for other sizes)
- 7 Pre-LN Transformer Encoder blocks (Multi-Head Self-Attention + GELU MLP + DropPath)
- Sequence Pooling (learned attention pooling over the 196 tokens)
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
        return x * mask / keep_prob


class ConvTokenizer(nn.Module):
    """Converts (B, 3, 112, 112) image into (B, 196, dim) patch-like feature tokens."""

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # 112 -> 56
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            # 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            # 28 -> 14
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.conv_layers(x)  # (B, C, H', W')
        h, w = x.shape[2], x.shape[3]
        tokens = x.flatten(2).transpose(1, 2)  # (B, H'*W', C)
        return tokens, h, w


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, attn_drop: float = 0.1, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_drop = float(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each: (B, heads, N, head_dim)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        attn_drop: float = 0.1,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=proj_drop)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(proj_drop),
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class CCT112(nn.Module):
    def __init__(
        self,
        num_classes: int = 30,
        embed_dim: int = 256,
        depth: int = 7,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        attn_drop: float = 0.1,
        proj_drop: float = 0.0,
        drop_path_rate: float = 0.1,
        grid_size: int = 14,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.tokenizer = ConvTokenizer(embed_dim=embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, grid_size * grid_size, embed_dim))
        self.pos_drop = nn.Dropout(proj_drop)

        dp_rates = torch.linspace(0.0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                drop_path=dp_rates[i],
            )
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.attention_pool = nn.Linear(embed_dim, 1)
        self.fc = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _get_pos_emb(self, h: int, w: int) -> torch.Tensor:
        if h == self.grid_size and w == self.grid_size:
            return self.pos_emb
        pe = self.pos_emb.reshape(1, self.grid_size, self.grid_size, -1).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(h, w), mode="bicubic", align_corners=False)
        return pe.permute(0, 2, 3, 1).reshape(1, h * w, -1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens, h, w = self.tokenizer(x)
        x = self.pos_drop(tokens + self._get_pos_emb(h, w))
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        # Sequence Pooling (SeqPool): learned attention weights over all spatial tokens
        weights = F.softmax(self.attention_pool(x), dim=1)  # (B, N, 1)
        return (x * weights).sum(dim=1)  # (B, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))


def make_cct_112(num_classes: int, seed: int, drop_path_rate: float = 0.1) -> CCT112:
    torch.manual_seed(seed)
    return CCT112(num_classes=num_classes, drop_path_rate=drop_path_rate)
