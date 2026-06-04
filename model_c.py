import torch.nn as nn

class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积模块
    包含 Depthwise 卷积 + Pointwise 卷积，极大减少参数量和计算量。
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # Depthwise 卷积：每个输入通道单独卷积 (groups=in_channels)
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, stride=stride,
                                   padding=1, groups=in_channels)
        # Pointwise 卷积：1×1 卷积，混合通道信息
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)   # 空间特征提取，不改变通道数
        x = self.pointwise(x)   # 通道融合，改变通道数
        x = self.bn(x)
        x = self.relu(x)
        return x


class ModelC(nn.Module):
    """
    轻量级 CNN（Model C），基于深度可分离卷积（MobileNet 风格）
    输入：灰度图像 (1, 100, 100)
    输出：10 个类别的 logits
    优点：参数量少，推理速度快，适合移动端/实时场景。
    """
    def __init__(self, num_classes=10):
        super(ModelC, self).__init__()
        # 标准卷积：1 → 32，stride=2 下采样，100 → 50
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        # 深度可分离卷积块，逐步增加通道数并下采样
        self.ds1 = DepthwiseSeparableConv(32, 64, stride=2)   # 50 → 25
        self.ds2 = DepthwiseSeparableConv(64, 128, stride=2)  # 25 → 13
        self.ds3 = DepthwiseSeparableConv(128, 256, stride=2) # 13 → 7
        # 全局平均池化，将 7×7×256 压缩为 1×1×256
        self.gap = nn.AdaptiveAvgPool2d(1)
        # 全连接分类器（只有一层，轻量）
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.conv1(x)   # (batch, 32, 50, 50)
        x = self.ds1(x)     # (batch, 64, 25, 25)
        x = self.ds2(x)     # (batch, 128, 13, 13)
        x = self.ds3(x)     # (batch, 256, 7, 7)
        x = self.gap(x)     # (batch, 256, 1, 1)
        x = x.view(x.size(0), -1)  # 展平为 (batch, 256)
        x = self.classifier(x)     # (batch, 10)
        return x