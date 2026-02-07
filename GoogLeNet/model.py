# @Author  : WzDqC
# @Time    : 2026/2/7 22:07
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.utils.data as Data
from torchsummary import summary
from torchvision import transforms
from torchvision.datasets import FashionMNIST as FM

class Inception(nn.Module):
    def __init__(self, in_channels, out1, out2, out3, out4):
        super(Inception, self).__init__()
        self.ReLU = nn.ReLU()

        #路径1, 单1×1卷积层
        self.p1_1 = nn.Conv2d(in_channels, out1, 1)

        #路径2, 1×1卷积层, 3×3卷积
        self.p2_1 = nn.Conv2d(in_channels, out2[0], 1)
        self.p2_2 = nn.Conv2d(in_channels, out2[1], 3, 1, 1)

        #路径3, 1×1卷积层, 5×5卷积
        self.p3_1 = nn.Conv2d(in_channels, out3[0], 1)
        self.p3_2 = nn.Conv2d(in_channels, out3[1], 5, 1, 2)

        #路径4, 3×3MaxPool, 1×1卷积
        self.p4_1 = nn.MaxPool2d(3, 1, 1)
        self.p4_2 = nn.Conv2d(in_channels, out4, 1)

    def forward(self, x):
        p1 = self.ReLU(self.p1_1(x))
        p2 = self.ReLU(self.p2_2(self.ReLU(self.p2_1(x))))
        p3 = self.ReLU(self.p3_2(self.ReLU(self.p3_1(x))))
        p4 = self.ReLU(self.p4_2(self.p4_1(x)))

        return torch.cat([p1, p2, p3, p4], 1)