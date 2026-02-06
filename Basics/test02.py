# @Author  : WzDqC
# @Time    : 2026/1/31 14:48
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
#add()/sub()/mul()/div() 加减乘除(不修改原数据, 结尾加_才能修改原数据)
# ** 取幂, 或pow()
# - 取负号, 或neg()
# 开方, sqrt()
# 以e为底求幂, exp()
# 以e为底求对数, log()
tensor01 = torch.randint(1, 9, (2, 3))
print(tensor01)
tensor01.add(10)
print(tensor01)
tensor01.add_(10)
print(tensor01)

x = torch.tensor([[1, 0], [-1, 1]],
                 requires_grad = True, dtype = torch.float)
print(x)
z = x.pow(2).sum() #把每一个元素平方再求和
z.backward() #求梯度(梯度 = 偏导)
print(x.grad)