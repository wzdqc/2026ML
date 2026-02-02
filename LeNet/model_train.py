# @Author  : WzDqC
# @Time    : 2026/2/2 22:50
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
from torch import nn
from model import LeNet
import matplotlib.pyplot as plt
import torch.utils.data as Data
from torchsummary import summary
from torchvision import transforms
from torchvision.datasets import FashionMNIST as FM


def train_val_data_process():
    t_data = FM(root="./data",
                train=True,
                transform=transforms.Compose([transforms.Resize(size = 28), transforms.ToTensor()]),
                download=True)

    t_data, v_data = Data.random_split(t_data,
                                       [round(0.8 * len(t_data)),
                                        round(0.2 * len(t_data))])

    t_dataloader = Data.DataLoader(t_data,
                                   batch_size=128,
                                   shuffle=True,
                                   num_workers = 8)

    v_dataloader = Data.DataLoader(v_data,
                                   batch_size=128,
                                   shuffle=True,
                                   num_workers=8)

    return t_dataloader, v_dataloader

train_val_data_process()