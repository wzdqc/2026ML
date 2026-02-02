# @Author  : WzDqC
# @Time    : 2026/2/2 18:25
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchsummary import summary

class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        #第一层输入层
        #第二层卷积层
        self.c1 = nn.Conv2d(1, 6,
                            5, 1, 2)
        #Sigmoid激活函数
        self.sig = nn.Sigmoid()
        #第三层平均池化层
        self.s2 = nn.AvgPool2d(2, 2)
        #第四层卷积层
        self.c3 = nn.Conv2d(6, 16,
                            5, 1, 0)
        #第五层平均池化层
        self.s4 = nn.AvgPool2d(2, 2)
        #展平
        self.flatten = nn.Flatten()
        #第6～8全连接层
        self.f5 = nn.Linear(5 * 5 * 16, 120)
        self.f6 = nn.Linear(120, 84)
        self.f7 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.sig(self.c1(x))
        x = self.s2(x)
        x = self.sig(self.c3(x))
        x = self.s4(x)
        x = self.flatten(x)
        x = self.f5(x)
        x = self.f6(x)
        x = self.f7(x)
        return x

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LeNet().to(device)
    print(summary(model, (1, 28, 28)))