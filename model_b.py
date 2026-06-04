import torch.nn as nn

class ResidualBlock(nn.Module):
    """
    残差块（Residual Block）
    包含两个卷积层，并通过跳跃连接将输入加到输出上，缓解梯度消失。
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 第一层卷积：保持空间尺寸不变（padding=1）
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)    # 批量归一化
        self.relu = nn.ReLU(inplace=True)          # ReLU 激活

        # 第二层卷积
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 跳跃连接：当输入输出通道数不同时，使用 1×1 卷积调整通道
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),  # 1×1 卷积改变通道数
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # 主路径：conv1 -> bn1 -> relu -> conv2 -> bn2
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # 添加跳跃连接（残差）
        out += self.shortcut(x)
        # 最后再经过 ReLU
        out = self.relu(out)
        return out


class ModelB(nn.Module):
    """
    带残差连接的深度 CNN（Model B）
    输入：灰度图像 (1, 100, 100)
    输出：10 个类别的 logits
    """
    def __init__(self, num_classes=10):
        super(ModelB, self).__init__()

        # 初始卷积块：1 → 32，下采样 2 倍（100→50）
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),   # 保持尺寸
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)                   # 50×50
        )

        # 残差块1：32 → 64，池化后尺寸 25×25
        self.block1 = ResidualBlock(32, 64)
        self.pool1 = nn.MaxPool2d(2)

        # 残差块2：64 → 128，池化后尺寸 13×13（向下取整）
        self.block2 = ResidualBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        # 残差块3：128 → 256，池化后尺寸 7×7
        self.block3 = ResidualBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        # 全局平均池化：将 7×7×256 压缩为 1×1×256
        self.gap = nn.AdaptiveAvgPool2d(1)

        # 分类器：两个全连接层
        self.classifier = nn.Sequential(
            nn.Flatten(),                     # 展平 (batch, 256)
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.5),                  # 随机失活 50%
            nn.Linear(256, num_classes)       # 输出 10 类
        )

    def forward(self, x):
        # 初始卷积 + 池化
        x = self.conv1(x)
        # 残差块1 + 池化
        x = self.block1(x)
        x = self.pool1(x)
        # 残差块2 + 池化
        x = self.block2(x)
        x = self.pool2(x)
        # 残差块3 + 池化
        x = self.block3(x)
        x = self.pool3(x)
        # 全局平均池化
        x = self.gap(x)
        # 分类
        x = self.classifier(x)
        return x