"""Gate-Controlled Looped Compact Convolutional Transformer (Looped-CCT-112) with SwiGLU.

Explicit PyTorch implementation (trained strictly from scratch, no torchvision.models):
- 3-stage Convolutional Tokenizer with BatchNorm (112 -> 56 -> 28 -> 14, 196 tokens)
- 2D learnable positional embeddings
- Recurrent core of 2 unique SwiGLU + QK-Norm Transformer blocks looped 4 times
  (effective depth = 8 Transformer layers with ~2.3x fewer parameters via weight sharing)
- Token- & channel-wise Gate-Controlled Loop Update:
    gate_t = sigmoid(W_g([x, h]) + b_step[t])
    x_{t+1} = (1 - gate_t) * x_t + gate_t * h
  so each token learns whether additional loop iterations improve its representation.
- Sequence Pooling (learned attention pooling over the 196 tokens)
"""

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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class ConvTokenizer(nn.Module):
    """Converts (B, 3, 112, 112) image into (B, 196, dim) spatial feature tokens."""

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # 112 -> 56
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            # 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            # 28 -> 14
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.conv_layers(x)
        h, w = x.shape[2], x.shape[3]
        tokens = x.flatten(2).transpose(1, 2)
        return tokens, h, w


class QKNormAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, attn_drop: float = 0.1, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_drop = float(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class SwiGLUTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        ffn_hidden: int = 512,
        attn_drop: float = 0.1,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = QKNormAttention(dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=proj_drop)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, hidden_dim=ffn_hidden, drop=proj_drop)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        return x


class LoopedCCT112(nn.Module):
    def __init__(
        self,
        num_classes: int = 30,
        embed_dim: int = 256,
        core_depth: int = 2,
        num_loops: int = 4,
        num_heads: int = 4,
        ffn_hidden: int = 512,
        attn_drop: float = 0.1,
        proj_drop: float = 0.0,
        drop_path_rate: float = 0.1,
        grid_size: int = 14,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_loops = num_loops

        self.tokenizer = ConvTokenizer(embed_dim=embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, grid_size * grid_size, embed_dim))
        self.pos_drop = nn.Dropout(proj_drop)

        # Shared recurrent core: 2 unique SwiGLU + QK-Norm Transformer blocks
        self.core_blocks = nn.ModuleList([
            SwiGLUTransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_hidden=ffn_hidden,
                attn_drop=attn_drop,
                proj_drop=proj_drop,
                drop_path=drop_path_rate * (i + 1) / core_depth,
            )
            for i in range(core_depth)
        ])

        # Step conditioning + input injection + Gate-Controlled Loop update
        self.step_emb = nn.Parameter(torch.zeros(num_loops, 1, 1, embed_dim))
        self.input_inject = nn.Parameter(torch.full((num_loops,), 0.1))
        self.loop_gate = nn.Linear(embed_dim * 2, embed_dim, bias=True)
        # Step-specific gate bias: step 0 opens readily (+1.0), later loops start conservative (-0.5)
        init_gate_bias = torch.tensor([1.0] + [-0.5] * (num_loops - 1), dtype=torch.float32)
        self.gate_step_bias = nn.Parameter(init_gate_bias)

        self.norm = RMSNorm(embed_dim)
        self.attention_pool = nn.Linear(embed_dim, 1)
        self.fc = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        nn.init.trunc_normal_(self.step_emb, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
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
        x0 = self.pos_drop(tokens + self._get_pos_emb(h, w))
        x = x0

        for step in range(self.num_loops):
            h_in = x + self.step_emb[step] + self.input_inject[step] * x0
            h_out = h_in
            for blk in self.core_blocks:
                h_out = blk(h_out)
            gate = torch.sigmoid(self.loop_gate(torch.cat([x, h_out], dim=-1)) + self.gate_step_bias[step])
            x = x + gate * (h_out - x)

        x = self.norm(x)
        weights = F.softmax(self.attention_pool(x), dim=1)
        return (x * weights).sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))


def make_looped_cct_112(num_classes: int, seed: int, drop_path_rate: float = 0.1) -> LoopedCCT112:
    torch.manual_seed(seed)
    return LoopedCCT112(num_classes=num_classes, drop_path_rate=drop_path_rate)


class ResidualConvStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.SiLU(inplace=True)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.block(x) + self.skip(x))
        return self.pool(x)


class ResidualConvTokenizer(nn.Module):
    """3-stage residual BN+AvgPool tokenizer (112 -> 56 -> 28 -> 14, 196 tokens)."""

    def __init__(self, embed_dim: int = 320):
        super().__init__()
        self.stages = nn.Sequential(
            ResidualConvStage(3, 64),
            ResidualConvStage(64, 160),
            ResidualConvStage(160, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.stages(x)
        h, w = x.shape[2], x.shape[3]
        tokens = x.flatten(2).transpose(1, 2)
        return tokens, h, w


class LoopedCCTSandwich(nn.Module):
    """Prelude (2) -> Gate-Controlled Looped Core (2 x 4 loops) -> Coda (2) with SwiGLU + QK-Norm.

    Effective Transformer depth = 12 layers (~8.2M params), matching ResNet-18 / DenseNet-121 capacity.
    """

    def __init__(
        self,
        num_classes: int = 30,
        embed_dim: int = 320,
        prelude_depth: int = 2,
        core_depth: int = 2,
        coda_depth: int = 2,
        num_loops: int = 4,
        num_heads: int = 5,
        ffn_hidden: int = 640,
        attn_drop: float = 0.1,
        proj_drop: float = 0.0,
        drop_path_rate: float = 0.15,
        grid_size: int = 14,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_loops = num_loops

        self.tokenizer = ResidualConvTokenizer(embed_dim=embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, grid_size * grid_size, embed_dim))
        self.pos_drop = nn.Dropout(proj_drop)

        total_unique = prelude_depth + core_depth + coda_depth
        dp_rates = torch.linspace(0.0, drop_path_rate, total_unique).tolist()
        idx = 0

        self.prelude_blocks = nn.ModuleList([
            SwiGLUTransformerBlock(
                dim=embed_dim, num_heads=num_heads, ffn_hidden=ffn_hidden,
                attn_drop=attn_drop, proj_drop=proj_drop, drop_path=dp_rates[idx + i],
            )
            for i in range(prelude_depth)
        ])
        idx += prelude_depth

        self.core_blocks = nn.ModuleList([
            SwiGLUTransformerBlock(
                dim=embed_dim, num_heads=num_heads, ffn_hidden=ffn_hidden,
                attn_drop=attn_drop, proj_drop=proj_drop, drop_path=dp_rates[idx + i],
            )
            for i in range(core_depth)
        ])
        idx += core_depth

        self.coda_blocks = nn.ModuleList([
            SwiGLUTransformerBlock(
                dim=embed_dim, num_heads=num_heads, ffn_hidden=ffn_hidden,
                attn_drop=attn_drop, proj_drop=proj_drop, drop_path=dp_rates[idx + i],
            )
            for i in range(coda_depth)
        ])

        # Gate-Controlled Loop parameters
        self.step_emb = nn.Parameter(torch.zeros(num_loops, 1, 1, embed_dim))
        self.input_inject = nn.Parameter(torch.full((num_loops,), 0.1))
        self.loop_gate = nn.Linear(embed_dim * 2, embed_dim, bias=True)
        init_gate_bias = torch.tensor([1.0] + [-0.5] * (num_loops - 1), dtype=torch.float32)
        self.gate_step_bias = nn.Parameter(init_gate_bias)

        self.norm = RMSNorm(embed_dim)
        self.attention_pool = nn.Linear(embed_dim, 1)
        self.fc = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        nn.init.trunc_normal_(self.step_emb, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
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

        # 1. Prelude: map visual tokens into latent reasoning space
        for blk in self.prelude_blocks:
            x = blk(x)
        x_latent0 = x

        # 2. Gate-Controlled Looped Core: iterative refinement
        for step in range(self.num_loops):
            h_out = x + self.step_emb[step] + self.input_inject[step] * x_latent0
            for blk in self.core_blocks:
                h_out = blk(h_out)
            gate = torch.sigmoid(self.loop_gate(torch.cat([x, h_out], dim=-1)) + self.gate_step_bias[step])
            x = x + gate * (h_out - x)

        # 3. Coda: decode refined latent tokens for classification
        for blk in self.coda_blocks:
            x = blk(x)

        x = self.norm(x)
        weights = F.softmax(self.attention_pool(x), dim=1)
        return (x * weights).sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))


def make_looped_cct_sandwich(num_classes: int, seed: int, drop_path_rate: float = 0.15) -> LoopedCCTSandwich:
    torch.manual_seed(seed)
    return LoopedCCTSandwich(num_classes=num_classes, drop_path_rate=drop_path_rate)


class LSAAttention(nn.Module):
    """Locality Self-Attention (Lee et al.) + QK-Norm:
    1. Diagonal masking (-inf on self-token) forces tokens to gather context from other patches.
    2. Learnable per-head temperature (scale) prevents attention collapse on small datasets.
    """

    def __init__(self, dim: int, num_heads: int = 5, attn_drop: float = 0.1, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        # Learnable per-head log-scale (initialized to 1/sqrt(head_dim))
        init_scale = self.head_dim ** -0.5
        self.log_scale = nn.Parameter(torch.full((1, num_heads, 1, 1), float(torch.tensor(init_scale).log())))
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)

        scale = self.log_scale.clamp(max=4.0).exp()
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, heads, N, N)
        # Diagonal masking: prevent self-attention degeneracy on small datasets
        eye = torch.eye(n, device=x.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        attn = attn.masked_fill(eye, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class ConvSwiGLUFFN(nn.Module):
    """DHVT-style Conv-SwiGLU: injects 2D local 3x3 Depthwise Conv + BatchNorm inside SwiGLU FFN."""

    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1, groups=hidden_dim, bias=False)
        self.dw_bn = nn.BatchNorm2d(hidden_dim)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, _ = x.shape
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        hidden = F.silu(gate) * up  # (B, N, hidden_dim)
        # 2D local mixing across the HxW spatial token grid
        hidden_2d = hidden.transpose(1, 2).reshape(b, -1, h, w)
        hidden_2d = hidden_2d + F.silu(self.dw_bn(self.dwconv(hidden_2d)))
        hidden = hidden_2d.flatten(2).transpose(1, 2)
        return self.drop(self.w_down(hidden))


class DHVTLoopedBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 5,
        ffn_hidden: int = 640,
        attn_drop: float = 0.1,
        proj_drop: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = LSAAttention(dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=proj_drop)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = RMSNorm(dim)
        self.ffn = ConvSwiGLUFFN(dim, hidden_dim=ffn_hidden, drop=proj_drop)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.ffn(self.norm2(x), h, w))
        return x


class LoopedCCTDHVT(nn.Module):
    """Sandwich Gate-Controlled Looped Transformer with LSA + 2D Conv-SwiGLU (DHVT-style)."""

    def __init__(
        self,
        num_classes: int = 30,
        embed_dim: int = 320,
        prelude_depth: int = 2,
        core_depth: int = 2,
        coda_depth: int = 2,
        num_loops: int = 4,
        num_heads: int = 5,
        ffn_hidden: int = 640,
        attn_drop: float = 0.1,
        proj_drop: float = 0.0,
        drop_path_rate: float = 0.15,
        grid_size: int = 14,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_loops = num_loops

        self.tokenizer = ResidualConvTokenizer(embed_dim=embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, grid_size * grid_size, embed_dim))
        self.pos_drop = nn.Dropout(proj_drop)

        total_unique = prelude_depth + core_depth + coda_depth
        dp_rates = torch.linspace(0.0, drop_path_rate, total_unique).tolist()
        idx = 0

        self.prelude_blocks = nn.ModuleList([
            DHVTLoopedBlock(
                dim=embed_dim, num_heads=num_heads, ffn_hidden=ffn_hidden,
                attn_drop=attn_drop, proj_drop=proj_drop, drop_path=dp_rates[idx + i],
            )
            for i in range(prelude_depth)
        ])
        idx += prelude_depth

        self.core_blocks = nn.ModuleList([
            DHVTLoopedBlock(
                dim=embed_dim, num_heads=num_heads, ffn_hidden=ffn_hidden,
                attn_drop=attn_drop, proj_drop=proj_drop, drop_path=dp_rates[idx + i],
            )
            for i in range(core_depth)
        ])
        idx += core_depth

        self.coda_blocks = nn.ModuleList([
            DHVTLoopedBlock(
                dim=embed_dim, num_heads=num_heads, ffn_hidden=ffn_hidden,
                attn_drop=attn_drop, proj_drop=proj_drop, drop_path=dp_rates[idx + i],
            )
            for i in range(coda_depth)
        ])

        self.step_emb = nn.Parameter(torch.zeros(num_loops, 1, 1, embed_dim))
        self.input_inject = nn.Parameter(torch.full((num_loops,), 0.1))
        self.loop_gate = nn.Linear(embed_dim * 2, embed_dim, bias=True)
        init_gate_bias = torch.tensor([1.0] + [-0.5] * (num_loops - 1), dtype=torch.float32)
        self.gate_step_bias = nn.Parameter(init_gate_bias)

        self.norm = RMSNorm(embed_dim)
        self.attention_pool = nn.Linear(embed_dim, 1)
        self.fc = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        nn.init.trunc_normal_(self.step_emb, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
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

        for blk in self.prelude_blocks:
            x = blk(x, h, w)
        x_latent0 = x

        for step in range(self.num_loops):
            h_out = x + self.step_emb[step] + self.input_inject[step] * x_latent0
            for blk in self.core_blocks:
                h_out = blk(h_out, h, w)
            gate = torch.sigmoid(self.loop_gate(torch.cat([x, h_out], dim=-1)) + self.gate_step_bias[step])
            x = x + gate * (h_out - x)

        for blk in self.coda_blocks:
            x = blk(x, h, w)

        x = self.norm(x)
        weights = F.softmax(self.attention_pool(x), dim=1)
        return (x * weights).sum(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))


def make_looped_cct_dhvt(num_classes: int, seed: int, drop_path_rate: float = 0.15) -> LoopedCCTDHVT:
    torch.manual_seed(seed)
    return LoopedCCTDHVT(num_classes=num_classes, drop_path_rate=drop_path_rate)
