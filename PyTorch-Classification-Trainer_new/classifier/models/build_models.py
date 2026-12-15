# -*- coding: utf-8 -*-
"""
Model factory for classification backbones.

Supported backbones:
- resnet18/resnet34/resnet50
- mobilenet_v2
- googlenet
- inception_v3
- vgg11/vgg13/vgg16/vgg19
- ghostnet_*            (via timm)
- mobilenetv4_*         (via timm)
"""

import os
from collections import OrderedDict

import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url
from torchvision import models

try:
    from torchvision.models import (
        GoogLeNet_Weights,
        Inception_V3_Weights,
        MobileNet_V2_Weights,
        ResNet18_Weights,
        ResNet34_Weights,
        ResNet50_Weights,
        VGG11_Weights,
        VGG13_Weights,
        VGG16_Weights,
        VGG19_Weights,
    )
except ImportError:
    GoogLeNet_Weights = None
    Inception_V3_Weights = None
    MobileNet_V2_Weights = None
    ResNet18_Weights = None
    ResNet34_Weights = None
    ResNet50_Weights = None
    VGG11_Weights = None
    VGG13_Weights = None
    VGG16_Weights = None
    VGG19_Weights = None

try:
    from torchvision.models.resnet import model_urls as resnet_model_urls
except ImportError:
    resnet_model_urls = {}


ROOT = os.path.dirname(__file__)
MODEL_URL = {
    "mobilenet_v2": os.path.join(ROOT, "pretrained", "mobilenet_v2-b0353104.pth"),
    "resnet18": os.path.join(ROOT, "pretrained", "resnet18-5c106cde.pth"),
    "resnet34": os.path.join(ROOT, "pretrained", "resnet34-333f7ec4.pth"),
}

TORCHVISION_WEIGHT_ENUM = {
    "resnet18": ResNet18_Weights,
    "resnet34": ResNet34_Weights,
    "resnet50": ResNet50_Weights,
    "mobilenet_v2": MobileNet_V2_Weights,
    "googlenet": GoogLeNet_Weights,
    "inception_v3": Inception_V3_Weights,
    "vgg11": VGG11_Weights,
    "vgg13": VGG13_Weights,
    "vgg16": VGG16_Weights,
    "vgg19": VGG19_Weights,
}


def get_pretrained(net_type, pretrained):
    if pretrained is True and net_type in MODEL_URL:
        return MODEL_URL[net_type]
    return pretrained


def get_models(net_type, input_size, num_classes, width_mult=1.0, is_train=True, pretrained=True, **kwargs):
    """
    Args:
        net_type: backbone name.
        input_size: unused by most backbones, kept for trainer compatibility.
        num_classes: classification classes.
        width_mult: width multiplier for mobilenet_v2.
        is_train: reserved for compatibility.
        pretrained: bool or checkpoint path.
    """
    net_type_lower = net_type.lower()

    if net_type_lower.startswith("resnet"):
        return resnet_model(
            net_type=net_type_lower,
            num_classes=num_classes,
            pretrained=get_pretrained(net_type_lower, pretrained),
        )
    if net_type_lower == "mobilenet_v2":
        return mobilenet_v2(
            num_classes=num_classes,
            width_mult=width_mult,
            pretrained=get_pretrained(net_type_lower, pretrained),
        )
    if net_type_lower == "googlenet":
        return googlenet(num_classes=num_classes, pretrained=pretrained)
    if net_type_lower == "inception_v3":
        return inception_v3(num_classes=num_classes, pretrained=pretrained)
    if net_type_lower.startswith("vgg"):
        return vgg_model(net_type=net_type_lower, num_classes=num_classes, pretrained=pretrained)
    if net_type_lower.startswith("ghostnet") or net_type_lower.startswith("mobilenetv4"):
        return timm_model(net_type=net_type_lower, num_classes=num_classes, pretrained=pretrained)

    raise Exception(
        "Error: net_type:{} not supported. "
        "Supported backbones: resnet18/resnet34/resnet50, mobilenet_v2, googlenet, inception_v3, "
        "vgg11/vgg13/vgg16/vgg19, ghostnet_*, mobilenetv4_*".format(net_type)
    )


def _load_local_checkpoint(model, pretrained):
    state_dict = torch.load(pretrained, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if isinstance(state_dict, dict) and all(k.startswith("model.") for k in state_dict.keys()):
        state_dict = {k[6:]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    return model


def _resolve_torchvision_weights(net_type, pretrained):
    if isinstance(pretrained, str):
        return None
    if not pretrained:
        return None
    weights_enum = TORCHVISION_WEIGHT_ENUM.get(net_type)
    if weights_enum is None:
        return None
    return weights_enum.DEFAULT


def _build_torchvision_model(builder, net_type, pretrained=False, **kwargs):
    weights = _resolve_torchvision_weights(net_type, pretrained)
    try:
        return builder(weights=weights, **kwargs)
    except TypeError:
        pass
    try:
        return builder(pretrained=bool(pretrained) and not isinstance(pretrained, str), **kwargs)
    except TypeError:
        return builder(**kwargs)


def resnet_model(net_type, num_classes, pretrained=True):
    builders = {
        "resnet18": (models.resnet18, 512, 1),
        "resnet34": (models.resnet34, 512, 1),
        "resnet50": (models.resnet50, 512, 4),
    }
    if net_type not in builders:
        raise Exception("Error: net_type:{}".format(net_type))

    builder, out_channels, expansion = builders[net_type]
    backbone = _build_torchvision_model(builder, net_type, pretrained=False)

    if isinstance(pretrained, str) and os.path.exists(pretrained):
        backbone = _load_local_checkpoint(backbone, pretrained)
    elif pretrained:
        weights = _resolve_torchvision_weights(net_type, True)
        if weights is not None:
            backbone = _build_torchvision_model(builder, net_type, pretrained=True)
        elif net_type in resnet_model_urls:
            backbone.load_state_dict(load_state_dict_from_url(resnet_model_urls[net_type]))

    if num_classes:
        backbone.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        backbone.fc = nn.Linear(out_channels * expansion, num_classes)
    else:
        model_dict = OrderedDict(backbone.named_children())
        model_dict.pop("avgpool")
        model_dict.pop("fc")
        backbone = nn.Sequential(model_dict)
    return backbone


def mobilenet_v2(num_classes=None, width_mult=1.0, pretrained=False):
    model = _build_torchvision_model(
        models.mobilenet_v2,
        "mobilenet_v2",
        pretrained=bool(pretrained) and not isinstance(pretrained, str),
        width_mult=width_mult,
    )
    if isinstance(pretrained, str) and os.path.exists(pretrained):
        model = _load_local_checkpoint(model, pretrained)
    if num_classes:
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(model.last_channel, num_classes),
        )
    else:
        model_dict = OrderedDict(model.named_children())
        model_dict.pop("classifier")
        model = nn.Sequential(model_dict)
    return model


def googlenet(num_classes=None, pretrained=False):
    model = _build_torchvision_model(
        models.googlenet,
        "googlenet",
        pretrained=pretrained,
        aux_logits=False,
    )
    if isinstance(pretrained, str) and os.path.exists(pretrained):
        model = _load_local_checkpoint(model, pretrained)
    if num_classes:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model_dict = OrderedDict(model.named_children())
        model_dict.pop("dropout")
        model_dict.pop("fc")
        model = nn.Sequential(model_dict)
    return model


def inception_v3(num_classes=None, pretrained=False):
    model = _build_torchvision_model(
        models.inception_v3,
        "inception_v3",
        pretrained=pretrained,
        aux_logits=False,
    )
    if isinstance(pretrained, str) and os.path.exists(pretrained):
        model = _load_local_checkpoint(model, pretrained)
    if num_classes:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model_dict = OrderedDict(model.named_children())
        model_dict.pop("dropout")
        model_dict.pop("fc")
        model = nn.Sequential(model_dict)
    return model


def vgg_model(net_type, num_classes=None, pretrained=False):
    builders = {
        "vgg11": models.vgg11,
        "vgg13": models.vgg13,
        "vgg16": models.vgg16,
        "vgg19": models.vgg19,
    }
    if net_type not in builders:
        raise Exception("Error: net_type:{}".format(net_type))

    model = _build_torchvision_model(builders[net_type], net_type, pretrained=pretrained)
    if isinstance(pretrained, str) and os.path.exists(pretrained):
        model = _load_local_checkpoint(model, pretrained)
    if num_classes:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def timm_model(net_type, num_classes=None, pretrained=True):
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required for {}. Install it with: pip install timm".format(net_type)
        ) from exc

    model = timm.create_model(
        net_type,
        pretrained=bool(pretrained) and not isinstance(pretrained, str),
        num_classes=num_classes if num_classes else 0,
    )
    if isinstance(pretrained, str) and os.path.exists(pretrained):
        model = _load_local_checkpoint(model, pretrained)
    return model


if __name__ == "__main__":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    batch_size = 2
    num_classes = 4
    input_size = [112, 112]
    x = torch.randn(batch_size, 3, input_size[0], input_size[1]).to(device)

    test_models = [
        "resnet18",
        "mobilenet_v2",
        "vgg16",
        "ghostnet_100",
        "mobilenetv4_conv_small",
    ]
    for net_type in test_models:
        model = get_models(net_type, input_size, num_classes, pretrained=False).to(device)
        model.eval()
        with torch.no_grad():
            out = model(x)
        print("{} -> {}".format(net_type, tuple(out.shape)))
