"""
DMID-style conditional diffusion UNet for MRI denoising.
Li et al., TPAMI 2024 — "Stimulating the Diffusion Model for Image Denoising"

Clean UNet implementation with:
  - Timestep conditioning
  - Noisy 1-NSA MRI as conditioning (channel concat)
  - Attention only at bottleneck (32x32 and below)
  - Epsilon-prediction
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) *
                      torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
    args = t[:, None].float() * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class ResBlock(nn.Module):
    def __init__(self, ch_in, ch_out, emb_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(32, ch_in), ch_in)
        self.conv1 = nn.Conv2d(ch_in, ch_out, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, ch_out)
        self.norm2 = nn.GroupNorm(min(32, ch_out), ch_out)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(ch_out, ch_out, 3, padding=1)
        self.skip = nn.Conv2d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, ch, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(min(32, ch), ch)
        self.num_heads = num_heads
        self.head_dim = ch // num_heads
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        xn = self.norm(x)
        qkv = self.qkv(xn).view(b, 3, self.num_heads, self.head_dim, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = torch.einsum('bhdi,bhdj->bhij', q, k) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        out = torch.einsum('bhij,bhdj->bhdi', attn, v).reshape(b, c, h, w)
        return x + self.proj(out)


class ConditionalUNet(nn.Module):
    """
    Simple 4-level UNet: attention only at level 3/4 (bottleneck).
    in_ch=2 (x_t + condition), out_ch=1 (predicted noise).
    """
    def __init__(self, in_ch=2, out_ch=1, base_ch=64, dropout=0.1, **kwargs):
        super().__init__()
        emb_dim = base_ch * 4
        C = base_ch

        self.time_mlp = nn.Sequential(
            nn.Linear(base_ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))

        self.conv_in = nn.Conv2d(in_ch, C, 3, padding=1)

        # Encoder: 256->128->64->32
        self.e1a = ResBlock(C, C, emb_dim, dropout)
        self.e1b = ResBlock(C, C, emb_dim, dropout)
        self.d1 = nn.Conv2d(C, C, 3, stride=2, padding=1)

        self.e2a = ResBlock(C, C*2, emb_dim, dropout)
        self.e2b = ResBlock(C*2, C*2, emb_dim, dropout)
        self.d2 = nn.Conv2d(C*2, C*2, 3, stride=2, padding=1)

        self.e3a = ResBlock(C*2, C*4, emb_dim, dropout)
        self.e3b = ResBlock(C*4, C*4, emb_dim, dropout)
        self.d3 = nn.Conv2d(C*4, C*4, 3, stride=2, padding=1)

        # Bottleneck (32x32) — with attention
        self.mid1 = ResBlock(C*4, C*4, emb_dim, dropout)
        self.mid_attn = SelfAttention(C*4, num_heads=4)
        self.mid2 = ResBlock(C*4, C*4, emb_dim, dropout)

        # Decoder: 32->64->128->256
        self.u3 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                nn.Conv2d(C*4, C*4, 3, padding=1))
        self.d3a = ResBlock(C*8, C*4, emb_dim, dropout)  # skip concat
        self.d3b = ResBlock(C*4, C*4, emb_dim, dropout)

        self.u2 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                nn.Conv2d(C*4, C*2, 3, padding=1))
        self.d2a = ResBlock(C*4, C*2, emb_dim, dropout)
        self.d2b = ResBlock(C*2, C*2, emb_dim, dropout)

        self.u1 = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                nn.Conv2d(C*2, C, 3, padding=1))
        self.d1a = ResBlock(C*2, C, emb_dim, dropout)
        self.d1b = ResBlock(C, C, emb_dim, dropout)

        self.out_norm = nn.GroupNorm(min(32, C), C)
        self.conv_out = nn.Conv2d(C, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x_t, t, cond):
        emb = self.time_mlp(timestep_embedding(t, self.conv_in.out_channels))

        x = self.conv_in(torch.cat([x_t, cond], dim=1))

        # Encoder
        h1 = self.e1b(self.e1a(x, emb), emb)       # 256
        h2 = self.e2b(self.e2a(self.d1(h1), emb), emb)  # 128
        h3 = self.e3b(self.e3a(self.d2(h2), emb), emb)  # 64

        # Bottleneck
        hb = self.d3(h3)                             # 32
        hb = self.mid1(hb, emb)
        hb = self.mid_attn(hb)
        hb = self.mid2(hb, emb)

        # Decoder
        x = self.d3b(self.d3a(torch.cat([self.u3(hb), h3], 1), emb), emb)
        x = self.d2b(self.d2a(torch.cat([self.u2(x), h2], 1), emb), emb)
        x = self.d1b(self.d1a(torch.cat([self.u1(x), h1], 1), emb), emb)

        return self.conv_out(F.silu(self.out_norm(x)))


class GaussianDiffusion:
    """DDPM schedule + DDIM sampling for conditional denoising."""
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device='cuda'):
        self.T = T
        self.device = device
        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.betas = betas.float().to(device)
        self.alpha_bar = alpha_bar.float().to(device)
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar).float().to(device)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar).float().to(device)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alpha_bar[t].view(-1, 1, 1, 1)
        sqrt_1ab = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1, 1)
        return sqrt_ab * x0 + sqrt_1ab * noise, noise

    @torch.no_grad()
    def ddim_sample(self, model, cond, shape, steps=50):
        """DDIM deterministic sampling for fast inference."""
        b = shape[0]
        stride = max(1, self.T // steps)
        timesteps = list(range(0, self.T, stride))[::-1]

        x = torch.randn(shape, device=self.device)
        for i, t in enumerate(timesteps):
            t_batch = torch.full((b,), t, device=self.device, dtype=torch.long)
            pred_noise = model(x, t_batch, cond)

            x0_pred = (x - self.sqrt_one_minus_alpha_bar[t] * pred_noise) / self.sqrt_alpha_bar[t]
            x0_pred = x0_pred.clamp(-1, 1)

            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alpha_bar_prev = self.alpha_bar[t_prev]
            else:
                alpha_bar_prev = torch.tensor(1.0, device=self.device)

            x = (torch.sqrt(alpha_bar_prev) * x0_pred +
                 torch.sqrt(1 - alpha_bar_prev) * pred_noise)

        return x0_pred
