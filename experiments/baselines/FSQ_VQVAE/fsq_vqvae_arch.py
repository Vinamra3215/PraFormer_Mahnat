"""
FSQ — Finite Scalar Quantization
Mentzer et al., ICLR 2024
"Finite Scalar Quantization: VQ-VAE Made Simple"
https://arxiv.org/abs/2309.15505
Official JAX code: https://github.com/google-research/google-research/tree/master/fsq
PyTorch port based on the paper's algorithm.

FSQ replaces the learned codebook of VQ-VAE with a simple fixed scheme:
  - Project latents down to d dimensions (e.g. d=8)
  - Round each dimension to a small set of fixed levels (e.g. L=5: {-2,-1,0,1,2})
  - Implicit codebook size = L^d (e.g. 5^8 = 390,625)
  - No commitment loss, no EMA updates, no codebook collapse

Adapted for single-channel MRI denoising.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ── Core FSQ Quantizer (from paper) ──────────────────────────────────────────
class FSQ(nn.Module):
    """Finite Scalar Quantization.

    Args:
        levels: List of number of discrete levels per dimension.
                e.g. [8, 5, 5, 5] → codebook size = 8×5×5×5 = 1000
                     [8, 8, 8, 6, 5] → codebook size = 15360
                     [5, 5, 5, 5, 5, 5, 5, 5] → codebook size = 390625
    """
    def __init__(self, levels: list):
        super().__init__()
        self.levels = levels
        self.dim = len(levels)
        # Implicit codebook size
        self.codebook_size = 1
        for l in levels:
            self.codebook_size *= l

        # Register the half-widths as buffers (not learned)
        # Each dim i spans: -(L_i-1)/2 ... +(L_i-1)/2
        half_l = torch.tensor([(l - 1) / 2.0 for l in levels])
        self.register_buffer("half_l", half_l)

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        """Bound each dimension into its quantization range via tanh."""
        # half_l: (d,)  →  (1, d, 1, 1) for 4D input
        half_l = self.half_l.view(1, -1, 1, 1)
        return torch.tanh(z) * half_l

    def quantize(self, z: torch.Tensor) -> torch.Tensor:
        """Round to nearest integer (straight-through in forward)."""
        # z is already in range [-(L-1)/2, +(L-1)/2]
        z_q = torch.round(z)
        # Straight-through estimator
        z_q = z + (z_q - z).detach()
        return z_q

    def forward(self, z: torch.Tensor):
        """
        Args:
            z: (B, d, H, W) — continuous latent
        Returns:
            z_q: (B, d, H, W) — quantized latent (same shape)
            indices: (B, H, W) — discrete codebook indices
        """
        z_b = self.bound(z)          # bound to discrete range
        z_q = self.quantize(z_b)     # round (STE)

        # Compute flat index: treat each dim like a mixed-radix number
        # offset each dim to [0, L-1] first
        half_l = self.half_l.view(1, -1, 1, 1)
        z_int = (z_q + half_l).long().clamp(0)  # (B, d, H, W)
        # Compute strides for mixed-radix indexing
        strides = [1]
        for l in reversed(self.levels[1:]):
            strides.insert(0, strides[0] * l)
        strides_t = torch.tensor(strides, device=z.device).view(1, -1, 1, 1)
        indices = (z_int * strides_t).sum(dim=1)  # (B, H, W)

        return z_q, indices


# ── Residual Block ────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


# ── Encoder ───────────────────────────────────────────────────────────────────
class Encoder(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, latent_ch=8, num_res_blocks=2):
        super().__init__()
        layers = [nn.Conv2d(in_ch, base_ch, 3, 1, 1)]
        # 2 downsampling stages
        for i in range(2):
            out_ch = base_ch * (2 ** (i + 1))
            layers += [
                nn.Conv2d(base_ch * (2 ** i), out_ch, 4, 2, 1),
                nn.GroupNorm(8, out_ch),
                nn.GELU(),
            ]
            for _ in range(num_res_blocks):
                layers.append(ResBlock(out_ch))
        # Project to latent_ch (FSQ dims)
        layers.append(nn.Conv2d(out_ch, latent_ch, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ── Decoder ───────────────────────────────────────────────────────────────────
class Decoder(nn.Module):
    def __init__(self, out_ch=1, base_ch=64, latent_ch=8, num_res_blocks=2):
        super().__init__()
        top_ch = base_ch * 4
        layers = [nn.Conv2d(latent_ch, top_ch, 1)]
        # 2 upsampling stages
        for i in range(2):
            in_c = top_ch // (2 ** i)
            out_c = top_ch // (2 ** (i + 1))
            layers += [
                nn.ConvTranspose2d(in_c, out_c, 4, 2, 1),
                nn.GroupNorm(8, out_c),
                nn.GELU(),
            ]
            for _ in range(num_res_blocks):
                layers.append(ResBlock(out_c))
        # Final output
        layers += [
            nn.Conv2d(base_ch, base_ch, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(base_ch, out_ch, 3, 1, 1),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ── Full FSQ-VQVAE ─────────────────────────────────────────────────────────────
class FSQ_VQVAE(nn.Module):
    """FSQ-VQVAE for MRI denoising.

    Architecture:
        Noisy MRI → Encoder → FSQ(d-dim) → Decoder → Clean MRI

    FSQ config options (from paper, Table 1):
        [8, 5, 5, 5]               →  1,000 codes
        [8, 8, 8, 6, 5]            → 15,360 codes
        [8, 8, 8, 8, 8]            → 32,768 codes  ← default
        [5, 5, 5, 5, 5, 5, 5, 5]  → 390,625 codes (large)

    Args:
        in_ch: Input channels. Default: 1 (MRI)
        base_ch: Base encoder/decoder channel width. Default: 64
        levels: FSQ quantization levels per dimension. Default: [8,8,8,8,8]
        num_res_blocks: Residual blocks per scale. Default: 2
    """
    def __init__(self, in_ch=1, base_ch=64, levels=None, num_res_blocks=2):
        super().__init__()
        if levels is None:
            levels = [8, 8, 8, 8, 8]  # 32,768 implicit codes
        latent_ch = len(levels)  # one channel per FSQ dimension

        self.encoder = Encoder(in_ch, base_ch, latent_ch, num_res_blocks)
        self.fsq = FSQ(levels)
        self.decoder = Decoder(in_ch, base_ch, latent_ch, num_res_blocks)

        self.levels = levels
        self.codebook_size = self.fsq.codebook_size
        self.latent_ch = latent_ch

    def forward(self, x):
        z = self.encoder(x)
        z_q, indices = self.fsq(z)
        x_rec = self.decoder(z_q)
        return x_rec, indices

    def encode(self, x):
        z = self.encoder(x)
        z_q, indices = self.fsq(z)
        return z_q, indices

    def decode(self, z_q):
        return self.decoder(z_q)


if __name__ == '__main__':
    # FSQ configurations from paper
    configs = {
        "Small  (1K)":  [8, 5, 5, 5],
        "Medium (32K)": [8, 8, 8, 8, 8],
        "Large  (390K)":[5, 5, 5, 5, 5, 5, 5, 5],
    }
    for name, levels in configs.items():
        model = FSQ_VQVAE(in_ch=1, base_ch=64, levels=levels)
        n = sum(p.numel() for p in model.parameters())
        x = torch.randn(1, 1, 256, 256)
        out, idx = model(x)
        print(f"{name} | codes={model.codebook_size:>8,} | "
              f"latent_dims={len(levels)} | params={n/1e6:.2f}M | "
              f"in={x.shape} -> out={out.shape}")
