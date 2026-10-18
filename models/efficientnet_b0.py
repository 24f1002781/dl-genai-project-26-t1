import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from src.utils import conv_block

class EffUNet(nn.Module):
    """EfficientNet-B0 encoder (ImageNet) + U-Net decoder."""
    def __init__(self, pretrained=True, out=4):
        super().__init__()
        b = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        self.encoder = b.features
        self.center = conv_block(320, 256); self.dec3 = conv_block(256 + 112, 192)
        self.dec2 = conv_block(192 + 40, 128); self.dec1 = conv_block(128 + 24, 96)
        self.dec0 = conv_block(96 + 16, 64); self.head = nn.Conv2d(64, out, 1)
    def up(self, x, s):
        return torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1)
    def forward(self, x):
        sz = x.shape[-2:]; f = self.encoder
        s0 = f[1](f[0](x)); s1 = f[2](s0); s2 = f[3](s1); s3 = f[5](f[4](s2)); s4 = f[7](f[6](s3))
        x = self.center(s4); x = self.dec3(self.up(x, s3)); x = self.dec2(self.up(x, s2))
        x = self.dec1(self.up(x, s1)); x = self.dec0(self.up(x, s0))
        return self.head(F.interpolate(x, size=sz, mode="bilinear", align_corners=False))

def build():
    return EffUNet(pretrained=True)