import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import resnet34
from src.utils import conv_block

class ResNetUNet(nn.Module):
    """ResNet-34 encoder + U-Net decoder. pretrained=False -> random weights (from scratch)."""
    def __init__(self, pretrained, out=4):
        super().__init__()
        if pretrained:
            from torchvision.models import ResNet34_Weights
            b = resnet34(weights=ResNet34_Weights.DEFAULT)
        else:
            b = resnet34(weights=None)
        self.conv1, self.bn1, self.relu, self.maxpool = b.conv1, b.bn1, b.relu, b.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = b.layer1, b.layer2, b.layer3, b.layer4
        self.center = conv_block(512, 256); self.dec3 = conv_block(512, 192)
        self.dec2 = conv_block(320, 128); self.dec1 = conv_block(192, 96)
        self.dec0 = conv_block(160, 64); self.head = nn.Conv2d(64, out, 1)
    def up(self, x, s):
        return torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1)
    def forward(self, x):
        sz = x.shape[-2:]
        s0 = self.relu(self.bn1(self.conv1(x))); s1 = self.layer1(self.maxpool(s0))
        s2 = self.layer2(s1); s3 = self.layer3(s2); s4 = self.layer4(s3)
        x = self.center(s4); x = self.dec3(self.up(x, s3)); x = self.dec2(self.up(x, s2))
        x = self.dec1(self.up(x, s1)); x = self.dec0(self.up(x, s0))
        return self.head(F.interpolate(x, size=sz, mode="bilinear", align_corners=False))

def build():
    return ResNetUNet(pretrained=False)