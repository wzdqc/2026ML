# @Author  : WzDqC
# @Time    : 2026/1/31 01:19
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import torch
import numpy as np
#RGB图像 -> 三维张量(高/宽/颜色通道)

#小写tensor基于内容创建张量, 类型随内容
tensor01 = torch.tensor(10, dtype=torch.float) #用dtype可指定类型
print(tensor01)
print(tensor01.size())
print(tensor01.dtype) #在numpy中为float64, torch中为float32
print(tensor01.item()) #张量转换为标量

tensor02 = torch.tensor([1, 2, 3])
print(tensor02)
print(tensor02.size())

tensor03 = torch.tensor(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
print(tensor03)
print(tensor03.size())

#大写Tensor基于形状创建张量, 默认float32类型
torch04 = torch.LongTensor(3, 4, 4) #3个4×4的矩阵, 用LongTensor指定为int64类型
print(torch04)
print(torch04.size())
print(torch04.dtype)

tensor05 = torch.arange(10, 30, 2) #左闭右开
tensor06 = torch.linspace(10, 30, 6)
#左右都闭, 最后一个为元素个数, 不是步长
print(tensor05)
print(tensor06)

tensor07 = torch.logspace(1, 5, 3, 2)
#在1,5左右都闭区间上生成3个数, 以2为底, 生成的3个数为指数创建张量
print(tensor07)
tensor08 = torch.full((2, 4), 3) #用3填充2×4矩阵
print(tensor08)
tensor09 = torch.eye(3) #创建3×3单位矩阵
print(tensor09)
tensor10 = torch.randperm(11) #把0~10进行洗牌
print(tensor10)

#查看和指定随机数种子
print(torch.random.initial_seed())
torch.manual_seed(42)

tensor11 = torch.rand(2, 3)
print(tensor11)
arr01 = tensor11.numpy() #tensor转换为array
arr02 = tensor11.numpy().copy() #使用copy避免共享内存
print(arr01)
arr01[:, 0] = 10 #把第一列改为10
print(arr01)
print(tensor11) #改变arr01的同时也改变了tensor11, 二者共享内存
print(arr02)

arr03 = np.random.randn(3, 2)
tensor12 = torch.tensor(arr03) #array转换为tensor, 此方法默认不共享内存
tensor13 = torch.from_numpy(arr03) #此方法默认共享内存
print(tensor12)