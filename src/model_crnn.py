# src/model_crnn.py
import torch
import torch.nn as nn
import torchvision.models as models
from src.config import NUM_CLASSES

# ======================
#  RESNET-CRNN MODEL
# ======================

class ResNetFeatureExtractor(nn.Module):
    """
    Uses a ResNet-34 backbone (pretrained on ImageNet) as feature extractor.
    Output feature map is (B, 512, H', W'), where H' ~ 1.
    """

    def __init__(self, pretrained=True):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

        # Modify first conv layer for 1-channel (grayscale) input
        conv1 = resnet.conv1
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            self.conv1.weight = nn.Parameter(conv1.weight.sum(dim=1, keepdim=True))  # avg over RGB channels

        # Keep all layers except avgpool + fc
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        # Input: (B, 1, 32, W)
        x = self.conv1(x)     # -> (B, 64, H/2, W/2)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)   # -> (B, 64, H/4, W/4)

        x = self.layer1(x)    # -> (B, 64, H/4, W/4)
        x = self.layer2(x)    # -> (B, 128, H/8, W/8)
        x = self.layer3(x)    # -> (B, 256, H/16, W/16)
        x = self.layer4(x)    # -> (B, 512, H/32, W/32)

        return x


class BidirectionalLSTM(nn.Module):
    """
    A single BiLSTM block with input -> hidden -> output transformation.
    """

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, bidirectional=True)
        self.linear = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        recurrent, _ = self.rnn(x)      # x: (T, B, input_size)
        output = self.linear(recurrent) # -> (T, B, output_size)
        return output


class CRNN(nn.Module):
    """
    Full CRNN model: ResNet feature extractor + 2x BiLSTM + Linear + CTC.
    """

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()

        # CNN backbone
        self.feature_extractor = ResNetFeatureExtractor(pretrained=pretrained)

        # Sequence model
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))  # collapse height to 1
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, 128, 128),
            BidirectionalLSTM(128, 128, num_classes)
        )

    def forward(self, x):
        # x: (B, 1, 32, W)
        conv_features = self.feature_extractor(x)    # (B, 512, H', W')
        x = self.adaptive_pool(conv_features)        # (B, 512, 1, W')
        x = x.squeeze(2)                            # (B, 512, W')
        x = x.permute(2, 0, 1)                      # (W', B, 512) for LSTM
        output = self.rnn(x)                        # (W', B, num_classes)
        return output


# ======================
#  TEST / DEBUG BLOCK
# ======================
if __name__ == "__main__":
    model = CRNN()
    dummy = torch.randn(2, 1, 32, 400)  # batch=2, grayscale, height=32
    out = model(dummy)
    print("Output shape:", out.shape)
    # Expected: (time_steps, batch, num_classes)
