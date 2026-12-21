"""Season classifier: pretrained CNN backbone + two heads.

- classification head: 4 seasons (what we actually want)
- regression head: the measured L* and hue angle (an auxiliary target that
  teaches the network *why* a face is a given season, and makes it less
  brittle on faces near a boundary)
"""
from __future__ import annotations

import warnings

import torch
from torch import nn
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _backbone(arch: str, pretrained: bool):
    def build(fn, weights):
        if pretrained:
            try:
                return fn(weights=weights)
            except Exception as e:  # offline, blocked download, etc.
                warnings.warn(f"Could not load pretrained {arch} weights ({e}); training from scratch.")
        return fn(weights=None)

    if arch == "resnet18":
        m = build(models.resnet18, models.ResNet18_Weights.DEFAULT)
        feat = m.fc.in_features
        m.fc = nn.Identity()
    elif arch == "mobilenet_v3_small":
        m = build(models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT)
        feat = m.classifier[0].in_features
        m.classifier = nn.Identity()
    elif arch == "efficientnet_b0":
        m = build(models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT)
        feat = m.classifier[1].in_features
        m.classifier = nn.Identity()
    else:
        raise ValueError(f"Unknown arch {arch}")
    return m, feat


class SeasonNet(nn.Module):
    def __init__(self, arch: str = "resnet18", pretrained: bool = True, n_classes: int = 4):
        super().__init__()
        self.backbone, feat = _backbone(arch, pretrained)
        self.drop = nn.Dropout(0.2)
        self.cls = nn.Linear(feat, n_classes)
        self.reg = nn.Linear(feat, 2)

    def forward(self, x):
        f = self.drop(self.backbone(x))
        return self.cls(f), self.reg(f)


class IlluminationJitter:
    """Re-light the WHOLE photo (global gain + color temperature tint) while the
    label stays the same. That says "same person, different lamp", which is what
    we want the model to ignore. It is different from torchvision ColorJitter,
    whose hue/saturation shifts change the skin itself and would corrupt labels.
    Trade-off: it also hides some real light/deep signal, so compare runs with
    and without it using the stress test in 06_evaluate.py."""

    def __init__(self, gain=(0.85, 1.15), tint=0.06, p=0.8):
        self.gain, self.tint, self.p = gain, tint, p

    def __call__(self, img):
        import numpy as np
        from PIL import Image
        if np.random.rand() > self.p:
            return img
        x = np.asarray(img).astype(np.float32)
        t = np.random.uniform(-self.tint, self.tint)           # + warm, - cool
        x *= np.random.uniform(*self.gain) * np.array([1 + t, 1.0, 1 - t], dtype=np.float32)
        return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))


def build_transforms(img_size: int, train: bool, light_aug: bool = False):
    # Only geometric augmentation by default. No ColorJitter: the label *is*
    # the skin color, so random hue/saturation changes would make labels wrong.
    norm = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return transforms.Compose([
            *([IlluminationJitter()] if light_aug else []),
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(8),
            *norm,
        ])
    return transforms.Compose([transforms.Resize((img_size, img_size)), *norm])


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SeasonNet(ckpt["arch"], pretrained=False, n_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
