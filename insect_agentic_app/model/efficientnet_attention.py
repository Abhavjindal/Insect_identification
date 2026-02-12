import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet


# ======================
# CBAM ATTENTION MODULE
# ======================
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        out = avg_out + max_out
        return self.sigmoid(out).unsqueeze(2).unsqueeze(3)


class CBAM(nn.Module):
    def __init__(self, in_channels):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels)

    def forward(self, x):
        ca = self.channel_attention(x)
        return x * ca


# ======================
# MAIN MODEL
# ======================
class EfficientNetCBAM(nn.Module):
    def __init__(self, num_classes):
        super(EfficientNetCBAM, self).__init__()

        self.backbone = EfficientNet.from_pretrained("efficientnet-b0")
        in_features = self.backbone._fc.in_features

        self.cbam = CBAM(in_features)

        self.backbone._fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        features = self.backbone.extract_features(x)
        features = self.cbam(features)
        features = self.backbone._avg_pooling(features)
        features = features.flatten(start_dim=1)

        output = self.backbone._fc(features)

        return output, features  # return embeddings too
