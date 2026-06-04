import torch.nn as nn

class ModelA(nn.Module):
    """
    轻量级 CNN 模型（Model A）
    输入：灰度图像 (1, 100, 100)
    输出：10 个类别的 logits
    """
    def __init__(self, num_classes=10):
        super(ModelA, self).__init__()

        # 特征提取部分：3 个卷积块，每个块包含 Conv2D + BN + ReLU + MaxPool
        self.features = nn.Sequential(
            # 第一卷积块：输入通道 1，输出通道 32
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 保持宽高不变 (100×100)
            nn.ReLU(),                                     # 激活函数
            nn.BatchNorm2d(32),                            # 批量归一化，加速收敛
            nn.MaxPool2d(2, 2),                            # 2倍下采样，尺寸 100→50

            # 第二卷积块：32 → 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),   # 50×50
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2, 2),                            # 50→25

            # 第三卷积块：64 → 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # 25×25
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2),                            # 25→12（向下取整）
        )
        # 经过三次池化后特征图尺寸为 128 × 12 × 12 = 18432

        # 分类器部分：全连接层 + Dropout
        self.classifier = nn.Sequential(
            nn.Flatten(),                                   # 展平特征图 (batch, 18432)
            nn.Linear(128 * 12 * 12, 256),                  # 全连接层：18432 → 256
            nn.ReLU(),
            nn.Dropout(0.5),                                # 随机失活 50%，防止过拟合
            nn.Linear(256, num_classes)                     # 输出层：256 → 10（类别数）
        )

    def forward(self, x):
        """
        前向传播：依次经过特征提取和分类器
        """
        x = self.features(x)   # 输入 (batch,1,100,100) → 特征图 (batch,128,12,12)
        x = self.classifier(x) # → logits (batch,10)
        return x