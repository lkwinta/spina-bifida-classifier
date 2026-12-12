"""MedicalNet ResNet-18 models for binary classification of 3D images."""

from collections import OrderedDict

import torch.nn as nn
from monai.networks.nets import resnet18


def make_backbone(pretrained=True):
    return resnet18(
        pretrained=pretrained,
        spatial_dims=3,
        n_input_channels=1,
        feed_forward=False,
        shortcut_type="A",
        bias_downsample=True,
    )


class ResNetClassifier(nn.Module):
    """Fine-tune the complete pretrained backbone and a new binary head."""

    def __init__(self, backbone):
        super().__init__()
        # With feed_forward=False MONAI has no registered fc child, so slicing
        # children()[:-2] would also remove layer4. Keep all four blocks explicitly.
        self.backbone = nn.Sequential(
            OrderedDict(
                (name, getattr(backbone, name))
                for name in (
                    "conv1",
                    "bn1",
                    "act",
                    "maxpool",
                    "layer1",
                    "layer2",
                    "layer3",
                    "layer4",
                )
            )
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(512, 1)

    def forward(self, x):
        features = self.backbone(x)
        features = self.pool(features).flatten(1)
        return self.fc(features)


class SpatialAttention3D(nn.Module):
    def __init__(self, channels=512):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv3d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        attention_map = self.attention(x)
        return x * attention_map, attention_map


class AttentionResNet(ResNetClassifier):
    """Fine-tune the complete backbone, spatial attention and binary head."""

    def __init__(self, backbone):
        super().__init__(backbone)
        self.attention = SpatialAttention3D(512)

    def forward(self, x):
        logits, _ = self.forward_with_attention(x)
        return logits

    def forward_with_attention(self, x):
        """Return logits and the spatial attention map in a single pass."""
        features = self.backbone(x)
        features, attention_map = self.attention(features)
        features = self.pool(features).flatten(1)
        logits = self.fc(features)
        return logits, attention_map


class FineTunedResNet(ResNetClassifier):
    """Train only layer4 and fc; keep earlier blocks and their BatchNorm frozen."""

    def __init__(self, backbone):
        super().__init__(backbone)
        self.backbone.requires_grad_(False)
        self.backbone.layer4.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.backbone.layer4.train(mode)
        return self
