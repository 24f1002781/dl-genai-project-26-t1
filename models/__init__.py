from . import scratch_resnet34, pretrained_resnet34, efficientnet_b0

_REG = {"scratch_resnet34": scratch_resnet34.build,
        "pretrained_resnet34": pretrained_resnet34.build,
        "efficientnet_b0": efficientnet_b0.build}

def get_model(name):
    return _REG[name]()