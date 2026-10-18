from .scratch_resnet34 import ResNetUNet

def build():
    return ResNetUNet(pretrained=True)   # loads ImageNet weights