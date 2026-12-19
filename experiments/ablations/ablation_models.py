"""
Ablation model variants for Restormer-SWT.
3 variants that remove key novel components:
1. w/o Cross-Attention: Self-attention only in mid-frequency branch
2. w/o HH Gate: Plain conv instead of edge-enhanced gating
3. w/o Cross-Attn + HH Gate: Both removed
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os

MODEL_SRC = "/home/B24CM1068/Vinamra_and_Parneeka/DC/Restormer_SWT"
if MODEL_SRC not in sys.path:
    sys.path.insert(0, MODEL_SRC)

from dwt_utils import SWTProcessor
from model.ll_encoder import LLEncoder
from model.restormer_block import CrossMDTA, GatedDconvFFN


class SelfOnlyBlock(nn.Module):
    def __init__(self, channels, num_heads=8):
        super().__init__()
        self.norm_sa = nn.LayerNorm(channels)
        self.self_attn = CrossMDTA(channels, num_heads)
        self.norm_ffn = nn.LayerNorm(channels)
        self.ffn = GatedDconvFFN(channels)

    def forward(self, x):
        b, c, h, w = x.shape
        norm_x = self.norm_sa(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(b, c, h, w)
        x = x + self.self_attn(norm_x, norm_x)
        norm_x = self.norm_ffn(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(b, c, h, w)
        x = x + self.ffn(norm_x)
        return x


class MidTransformerNoCross(nn.Module):
    """Mid-frequency transformer with self-attention only (no LL cross-attention)."""
    def __init__(self, in_channels, dim, num_blocks):
        super().__init__()
        self.proj_in = nn.Conv2d(in_channels * 2, dim, 3, padding=1)
        self.blocks = nn.ModuleList([SelfOnlyBlock(dim) for _ in range(num_blocks)])
        self.proj_out = nn.Conv2d(dim, in_channels * 2, 3, padding=1)

    def forward(self, lh, hl, ll_features):
        x = torch.cat([lh, hl], dim=1)
        x = self.proj_in(x)
        for block in self.blocks:
            x = block(x)
        x = self.proj_out(x)
        lh_restored, hl_restored = torch.chunk(x, 2, dim=1)
        return lh_restored, hl_restored


class RestormerNoCrossAttn(nn.Module):
    """Ablation: SWT + LL Encoder + Self-Attn Mid + HH Gate (no cross-attention)."""

    def __init__(self, config):
        super().__init__()
        self.swt_proc = SWTProcessor(level=config.SWT_LEVEL)
        c = config.IN_CHANNELS
        dim = config.MID_DIM

        self.ll_encoder = LLEncoder(c, dim)
        self.mid_transformer = MidTransformerNoCross(c, dim, config.NUM_TRANSFORMER_BLOCKS)

        from model.hh_gate import EdgeEnhancedHHGate
        self.hh_gate = EdgeEnhancedHHGate(dim, c)
        self.ll_out_proj = nn.Conv2d(dim, c, 1)

        self.refine = nn.Sequential(
            nn.Conv2d(c * 2, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, c, 3, padding=1),
        )

    def forward(self, x, return_bands=False):
        norm_bands, stds = self.swt_proc.forward_transform(x)
        ll_features = self.ll_encoder(norm_bands['LL'])
        ll_out = self.ll_out_proj(ll_features)
        lh_restored, hl_restored = self.mid_transformer(
            norm_bands['LH'], norm_bands['HL'], ll_features)
        hh_clean = self.hh_gate(norm_bands['HH'], ll_features)

        restored_bands = {'LL': ll_out, 'LH': lh_restored,
                          'HL': hl_restored, 'HH': hh_clean}
        swt_output = self.swt_proc.inverse_transform(restored_bands, stds)
        output = swt_output + self.refine(torch.cat([swt_output, x], dim=1))
        if return_bands:
            return output, restored_bands, norm_bands
        return output


# =====================================================================
# VARIANT 3: w/o HH Gate (plain conv for HH band)
# =====================================================================
class PlainHHConv(nn.Module):
    """Simple convolutional HH processing (no LL-guided gating)."""
    def __init__(self, ll_dim, hh_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(hh_dim, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, hh_dim, 3, padding=1),
        )

    def forward(self, hh, ll_features):
        return self.conv(hh)


class RestormerNoHHGate(nn.Module):
    """Ablation: SWT + LL Encoder + Cross-Attn Mid + Plain HH Conv (no gate)."""

    def __init__(self, config):
        super().__init__()
        self.swt_proc = SWTProcessor(level=config.SWT_LEVEL)
        c = config.IN_CHANNELS
        dim = config.MID_DIM

        self.ll_encoder = LLEncoder(c, dim)
        from model.mid_transformer import MidFrequencyTransformer
        self.mid_transformer = MidFrequencyTransformer(c, dim, config.NUM_TRANSFORMER_BLOCKS)
        self.hh_conv = PlainHHConv(dim, c)
        self.ll_out_proj = nn.Conv2d(dim, c, 1)

        self.refine = nn.Sequential(
            nn.Conv2d(c * 2, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, c, 3, padding=1),
        )

    def forward(self, x, return_bands=False):
        norm_bands, stds = self.swt_proc.forward_transform(x)
        ll_features = self.ll_encoder(norm_bands['LL'])
        ll_out = self.ll_out_proj(ll_features)
        lh_restored, hl_restored = self.mid_transformer(
            norm_bands['LH'], norm_bands['HL'], ll_features)
        hh_clean = self.hh_conv(norm_bands['HH'], ll_features)

        restored_bands = {'LL': ll_out, 'LH': lh_restored,
                          'HL': hl_restored, 'HH': hh_clean}
        swt_output = self.swt_proc.inverse_transform(restored_bands, stds)
        output = swt_output + self.refine(torch.cat([swt_output, x], dim=1))
        if return_bands:
            return output, restored_bands, norm_bands
        return output


# =====================================================================
# VARIANT 4: w/o Cross-Attn + HH Gate (both removed)
# =====================================================================
class RestormerNoCrossNoGate(nn.Module):
    """Ablation: SWT + LL Encoder + Self-Attn Mid + Plain HH Conv."""

    def __init__(self, config):
        super().__init__()
        self.swt_proc = SWTProcessor(level=config.SWT_LEVEL)
        c = config.IN_CHANNELS
        dim = config.MID_DIM

        self.ll_encoder = LLEncoder(c, dim)
        self.mid_transformer = MidTransformerNoCross(c, dim, config.NUM_TRANSFORMER_BLOCKS)
        self.hh_conv = PlainHHConv(dim, c)
        self.ll_out_proj = nn.Conv2d(dim, c, 1)

        self.refine = nn.Sequential(
            nn.Conv2d(c * 2, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, c, 3, padding=1),
        )

    def forward(self, x, return_bands=False):
        norm_bands, stds = self.swt_proc.forward_transform(x)
        ll_features = self.ll_encoder(norm_bands['LL'])
        ll_out = self.ll_out_proj(ll_features)
        lh_restored, hl_restored = self.mid_transformer(
            norm_bands['LH'], norm_bands['HL'], ll_features)
        hh_clean = self.hh_conv(norm_bands['HH'], ll_features)

        restored_bands = {'LL': ll_out, 'LH': lh_restored,
                          'HL': hl_restored, 'HH': hh_clean}
        swt_output = self.swt_proc.inverse_transform(restored_bands, stds)
        output = swt_output + self.refine(torch.cat([swt_output, x], dim=1))
        if return_bands:
            return output, restored_bands, norm_bands
        return output


# =====================================================================
# VARIANT 5: w/o Refinement Only (keep SWT + all branches, remove Stage 4)
# =====================================================================
class RestormerNoRefinement(nn.Module):
    """Ablation: SWT + LL Encoder + Cross-Attn Mid + HH Gate, NO refinement CNN."""

    def __init__(self, config):
        super().__init__()
        self.swt_proc = SWTProcessor(level=config.SWT_LEVEL)
        c = config.IN_CHANNELS
        dim = config.MID_DIM

        self.ll_encoder = LLEncoder(c, dim)
        from model.mid_transformer import MidFrequencyTransformer
        self.mid_transformer = MidFrequencyTransformer(c, dim, config.NUM_TRANSFORMER_BLOCKS)
        from model.hh_gate import EdgeEnhancedHHGate
        self.hh_gate = EdgeEnhancedHHGate(dim, c)
        self.ll_out_proj = nn.Conv2d(dim, c, 1)
        # No refinement CNN

    def forward(self, x, return_bands=False):
        norm_bands, stds = self.swt_proc.forward_transform(x)
        ll_features = self.ll_encoder(norm_bands['LL'])
        ll_out = self.ll_out_proj(ll_features)
        lh_restored, hl_restored = self.mid_transformer(
            norm_bands['LH'], norm_bands['HL'], ll_features)
        hh_clean = self.hh_gate(norm_bands['HH'], ll_features)

        restored_bands = {'LL': ll_out, 'LH': lh_restored,
                          'HL': hl_restored, 'HH': hh_clean}
        output = self.swt_proc.inverse_transform(restored_bands, stds)
        # No refinement step — direct iSWT output
        if return_bands:
            return output, restored_bands, norm_bands
        return output


# =====================================================================
# Factory
# =====================================================================
ABLATION_MODELS = {
    "no_cross_attn":    RestormerNoCrossAttn,
    "no_hh_gate":       RestormerNoHHGate,
    "no_cross_no_gate": RestormerNoCrossNoGate,
    "no_refinement":    RestormerNoRefinement,
}

ABLATION_NAMES = {
    "no_cross_attn":    "w/o Cross-Attention",
    "no_hh_gate":       "w/o HH Gate",
    "no_cross_no_gate": "w/o Cross-Attn + HH Gate",
    "no_refinement":    "w/o Refinement Only",
}
