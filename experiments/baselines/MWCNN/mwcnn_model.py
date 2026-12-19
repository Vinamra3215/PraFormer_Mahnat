"""
MWCNN (Multi-level Wavelet CNN) — Adapted from shaonianruntu/MWCNN
====================================================================
Original: "Multi-level Wavelet-CNN for Image Restoration" (CVPR 2018, Liu et al.)
Adapted for single-channel grayscale MRI denoising.
"""
import torch
import torch.nn as nn


# ── Haar DWT / IWT (from original repo) ──────────────────────────────────────
def dwt_init(x):
    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4
    return torch.cat((x_LL, x_HL, x_LH, x_HH), 1)


def iwt_init(x):
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    out_batch = in_batch
    out_channel = int(in_channel / (r ** 2))
    out_height = r * in_height
    out_width = r * in_width
    x1 = x[:, 0:out_channel, :, :] / 2
    x2 = x[:, out_channel:out_channel * 2, :, :] / 2
    x3 = x[:, out_channel * 2:out_channel * 3, :, :] / 2
    x4 = x[:, out_channel * 3:out_channel * 4, :, :] / 2
    h = torch.zeros([out_batch, out_channel, out_height, out_width],
                    dtype=x.dtype, device=x.device)
    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4
    return h


class DWT(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return dwt_init(x)


class IWT(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return iwt_init(x)


# ── Building blocks ──────────────────────────────────────────────────────────
def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size,
                     padding=(kernel_size // 2), bias=bias)


class BBlock(nn.Module):
    def __init__(self, conv, in_channels, out_channels, kernel_size,
                 bias=True, bn=False, act=nn.ReLU(True)):
        super().__init__()
        m = [conv(in_channels, out_channels, kernel_size, bias=bias)]
        if bn:
            m.append(nn.BatchNorm2d(out_channels))
        m.append(act)
        self.body = nn.Sequential(*m)

    def forward(self, x):
        return self.body(x)


# ── MWCNN Model ──────────────────────────────────────────────────────────────
class MWCNN(nn.Module):
    """
    MWCNN for single-channel MRI denoising.
    3-level U-Net with Haar DWT downsampling and IWT upsampling.

    Architecture (for in_channels=1):
        Encoder L1: DWT(1ch) -> 4ch  -> Conv 4->160  -> 3x Conv 160->160
        Encoder L2: DWT(160) -> 640ch -> Conv 640->256 -> 3x Conv 256->256
        Bottleneck: DWT(256) -> 1024ch -> Conv 1024->256 -> 6x Conv 256->256 -> Conv 256->1024
        Decoder L2: IWT(1024)->256 + skip -> 3x Conv 256->256 -> Conv 256->640
        Decoder L1: IWT(640)->160 + skip  -> 3x Conv 160->160 -> Conv 160->4
        Output:     IWT(4) -> 1ch
    """
    def __init__(self, in_channels=1, n_feats=64, conv=default_conv):
        super().__init__()

        act = nn.ReLU(True)
        self.DWT = DWT()
        self.IWT = IWT()

        n = 3  # number of conv blocks per level

        # Level 1 encoder: in_channels*4 -> 160
        m_head = [BBlock(conv, in_channels * 4, 160, 3, act=act)]
        d_l1 = [BBlock(conv, 160, 160, 3, act=act) for _ in range(n)]

        # Level 2 encoder: 640 -> n_feats*4
        d_l2 = [BBlock(conv, 640, n_feats * 4, 3, act=act)]
        d_l2 += [BBlock(conv, n_feats * 4, n_feats * 4, 3, act=act) for _ in range(n)]

        # Bottleneck (Level 3): n_feats*16 -> n_feats*4 -> n_feats*16
        pro_l3 = [BBlock(conv, n_feats * 16, n_feats * 4, 3, act=act)]
        pro_l3 += [BBlock(conv, n_feats * 4, n_feats * 4, 3, act=act) for _ in range(n * 2)]
        pro_l3.append(BBlock(conv, n_feats * 4, n_feats * 16, 3, act=act))

        # Level 2 decoder: n_feats*4 -> 640
        i_l2 = [BBlock(conv, n_feats * 4, n_feats * 4, 3, act=act) for _ in range(n)]
        i_l2.append(BBlock(conv, n_feats * 4, 640, 3, act=act))

        # Level 1 decoder: 160 -> in_channels*4
        i_l1 = [BBlock(conv, 160, 160, 3, act=act) for _ in range(n)]
        m_tail = [conv(160, in_channels * 4, 3)]

        self.head = nn.Sequential(*m_head)
        self.d_l1 = nn.Sequential(*d_l1)
        self.d_l2 = nn.Sequential(*d_l2)
        self.pro_l3 = nn.Sequential(*pro_l3)
        self.i_l2 = nn.Sequential(*i_l2)
        self.i_l1 = nn.Sequential(*i_l1)
        self.tail = nn.Sequential(*m_tail)

    def forward(self, x):
        # Encoder level 1
        x1 = self.d_l1(self.head(self.DWT(x)))
        # Encoder level 2
        x2 = self.d_l2(self.DWT(x1))
        # Bottleneck level 3 + skip from level 2
        x_ = self.IWT(self.pro_l3(self.DWT(x2))) + x2
        # Decoder level 2 + skip from level 1
        x_ = self.IWT(self.i_l2(x_)) + x1
        # Decoder level 1 + global residual
        x = self.IWT(self.tail(self.i_l1(x_))) + x
        return x


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = MWCNN(in_channels=1, n_feats=64)
    print(f"MWCNN params: {count_params(model):,}")
    x = torch.randn(1, 1, 256, 256)
    y = model(x)
    print(f"Input: {x.shape} -> Output: {y.shape}")
