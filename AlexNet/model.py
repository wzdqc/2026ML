# @Author  : WzDqC
# @Time    : 2026/2/5 12:35
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import copy
import time
import torch
import numpy as np
import pandas as pd
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.utils.data as Data
from torchsummary import summary
from torchvision import transforms
from torchvision.datasets import FashionMNIST as FM

class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()
        self.ReLU = nn.ReLU()
        self.c1 = nn.Conv2d(1, 96,
                            11, 4)
        self.s2 = nn.MaxPool2d(3, 2)
        self.c3 = nn.Conv2d(96, 256,
                            5, 1, 2)
        self.s4 = nn.MaxPool2d(3, 2)
        self.c5 = nn.Conv2d(256, 384,
                            3, 1, 1)
        self.c6 = nn.Conv2d(384, 384,
                            3, 1, 1)
        self.c7 = nn.Conv2d(384, 256,
                            3, 1, 1)
        self.s8 = nn.MaxPool2d(3, 2)
        self.flatten = nn.Flatten()
        self.f1 = nn.Linear(6 * 6 * 256, 4096)
        self.f2 = nn.Linear(4096, 4096)
        self.f3 = nn.Linear(4096, 10)

    def forward(self, x):
        x = self.ReLU(self.c1(x))
        x = self.s2(x)
        x = self.ReLU(self.c3(x))
        x = self.s4(x)
        x = self.ReLU(self.c5(x))
        x = self.ReLU(self.c6(x))
        x = self.ReLU(self.c7(x))
        x = self.s8(x)

        x = self.flatten(x)

        x = self.ReLU(self.f1(x))
        x = F.dropout(x, 0.5)
        x = self.ReLU(self.f2(x))
        x = F.dropout(x, 0.5)
        x = self.f3(x)

        return x

if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AlexNet().to(device)
    print(summary(model, (1, 227, 227)))