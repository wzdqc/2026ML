# @Author  : WzDqC
# @Time    : 2026/2/2 19:38
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
from torch import nn
from torchsummary import summary
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import FashionMNIST as FM
import matplotlib.pyplot as plt
t_data = FM(root = "./data",
            train = True,
            transform = transforms.Compose([transforms.Resize(size = 224), transforms.ToTensor()]),
            download = True)

t_loader = Data.DataLoader(dataset = t_data,
                           batch_size = 64,
                           shuffle = True,
                           num_workers = 0)

for step, (b_x, b_y) in enumerate(t_loader):
    if step > 0:
        break
batch_x = b_x.squeeze().numpy()
batch_y = b_y.numpy()
class_label = t_data.classes
print(class_label)

plt.figure(figsize = (12, 5))
for ii in np.arange(len(batch_y)):
    plt.subplot(4, 16, ii + 1)
    plt.imshow(batch_x[ii, :, :], cmap = plt.cm.gray)
    plt.title(class_label[batch_y[ii]], size = 10)
    plt.axis("off")
    plt.subplots_adjust(wspace = 0.05)
plt.show()