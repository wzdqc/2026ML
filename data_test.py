# @Author  : WzDqC
# @Time    : 2026/1/31 15:50
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

class MyDataset(Dataset):

    def __init__(self):
        txt_data = np.loadtxt("./sample_data.txt", delimiter=",")
        self._x = txt_data[:, :2] #取前两列
        self._y = txt_data[:, 2] #取第三列
        self._len = len(txt_data)

    def __getitem__(self, index):
        return self._x[index], self._y[index]

    def __len__(self):
        return self._len

data = MyDataset()
print(len(data))
dataloader = DataLoader(data, batch_size = 4, shuffle = True)
#Training -> True
#Testing -> False

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 32),
            nn.Sigmoid(),
            nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x)

layer = nn.Linear(32, 64) #输入dim, 输出dim
print(layer.weight.shape)
print(layer.bias.shape)