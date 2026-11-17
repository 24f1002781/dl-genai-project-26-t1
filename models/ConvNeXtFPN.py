import torch, torch.nn as nn
import segmentation_models_pytorch as smp

class ConvNeXtFPN(nn.Module):
    """ConvNeXtV2-Tiny encoder (ImageNet-22k -> 1k) + FPN decoder (segmentation_models_pytorch)."""
    def __init__(self, pretrained=True, out=4):
        super().__init__()
        self.m = smp.create_model(
            "fpn",                                                     # FPN decoder (multi-scale feature pyramid)
            encoder_name="tu-convnextv2_tiny.fcmae_ft_in22k_in1k",     # timm ConvNeXtV2-Tiny encoder
            encoder_weights="imagenet" if pretrained else None,        # pretrained weights or random init
            in_channels=3,                                             # the loader gives 3-channel normalised images
            classes=out,                                               # 4 defect masks
        )
        self.encoder = self.m.encoder                                  # exposed for the encoder/decoder LR split
    def forward(self, x):
        return self.m(x)                                               # logits at full 128 x 800 resolution

def build():
    return ConvNeXtFPN(pretrained=True)