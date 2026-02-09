# @Author  : WzDqC
# @Time    : 2026/2/2 22:50
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import copy
import time
import torch
import pandas as pd
from torch import nn
from model import GoogLeNet, Inception
import matplotlib.pyplot as plt
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import ImageFolder

def train_val_data_process():
    #定义数据集路径
    ROOT = r"hymenoptera_data"

    #归一化
    normalize = transforms.Normalize([0.532, 0.473, 0.345],
                                     [0.276, 0.248, 0.278])

    #定义数据集处理方法(GoogLeNet太强, 要对图片进行一些变换处理)
    t_transform = transforms.Compose([transforms.Resize((224, 224)),
                                      transforms.RandomResizedCrop(224), #随机裁剪并在不同比例下缩放
                                      transforms.RandomHorizontalFlip(), #数据集太小, 增加一点flip
                                      transforms.RandomRotation(15), #随机旋转 +- 15度
                                      transforms.ColorJitter(brightness=0.2, contrast=0.2), #随机调整亮度和对比度
                                      transforms.ToTensor(),
                                      normalize])

    v_transform = transforms.Compose([transforms.Resize((224, 224)),
                                      transforms.ToTensor(),
                                      normalize])

    #加载数据集
    t_data = ImageFolder(os.path.join(ROOT, "train"), transform = t_transform)
    v_data = ImageFolder(os.path.join(ROOT, "val"), transform = v_transform)

    t_dataloader = Data.DataLoader(t_data,
                                   batch_size = 16,
                                   shuffle = True,
                                   num_workers = 0)

    v_dataloader = Data.DataLoader(v_data,
                                   batch_size = 16,
                                   shuffle = False, #验证集无所谓T或F, 设成T增加计算量
                                   num_workers = 0)

    return t_dataloader, v_dataloader

def train_model_process(model, t_dataloader, v_dataloader, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #Adam为优化器, 梯度下降法的变种优化版本
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.001, weight_decay = 5e-3) #weight_decay防止过拟合
    #每10个epoch, lr减半
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = 10, gamma = 0.5)

    #分类问题用交叉熵损失函数, 回归用均方误差
    criterion = nn.CrossEntropyLoss(label_smoothing = 0.1) #标签平滑, 抑制过拟合
    #把模型放入设备
    model = model.to(device)
    #复制当前模型的参数
    best_model_wts = copy.deepcopy(model.state_dict())

    #初始化参数
    #最高精度
    best_acc = 0.0
    #训练集损失函数列表
    train_losses = []
    #验证集损失函数列表
    val_losses = []
    # 训练集精度列表
    train_accs = []
    # 验证集精度列表
    val_accs = []

    #当前时间
    since = time.time()

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1} / {num_epochs}")
        print("-" * 10)

        #初始化参数
        train_loss = 0.0
        train_acc = 0
        val_loss = 0.0
        val_acc = 0
        #样本数量
        train_num = 0
        val_num = 0


        # 设置为训练模式
        model.train()
        #对每一个batch训练和计算
        for step, (b_x, b_y) in enumerate(t_dataloader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            #前向传播, output是一组概率, 如[0.4, 0.3, etc.]
            output = model(b_x)
            #找到组内最大概率的下标
            pre_label = torch.argmax(output, dim = 1)

            loss = criterion(output, b_y)

            #梯度初始化
            optimizer.zero_grad()
            #反向传播计算
            loss.backward()
            #利用反向传播来更新参数
            optimizer.step()
            #累加损失函数
            #整个epoch总loss:每个batch平均loss × 一个batch内的数量(最后一个batch可能不满64)
            train_loss += loss.item() * b_x.size(0)
            #预测正确则精度+1
            train_acc += torch.sum(pre_label == b_y)
            #累加用于训练的样本数, 防止部分样本没读取但计入
            train_num += b_x.size(0)
        #设置为评估模式
        model.eval()
        #关闭梯度计算, 不记录过程
        with torch.no_grad():
            for step, (b_x, b_y) in enumerate(v_dataloader):
                b_x = b_x.to(device)
                b_y = b_y.to(device)

                output = model(b_x)
                pre_label = torch.argmax(output, dim = 1)
                loss = criterion(output, b_y)
                val_loss += loss.item() * b_x.size(0)
                val_acc += torch.sum(pre_label == b_y)
                val_num += b_x.size(0)


        train_losses.append(train_loss / train_num)
        train_accs.append(train_acc.double().item() / train_num)
        val_losses.append(val_loss / val_num)
        val_accs.append(val_acc.double().item() / val_num) #item把张量转化为标量

        print(f"{epoch + 1} Train Loss: {train_losses[-1]:.4f} Train Acc: {train_accs[-1]:.4f}")
        print(f"{epoch + 1} Val Loss: {val_losses[-1]:.4f} Val Acc: {val_accs[-1]:.4f}")

        #寻找最高精度的参数
        if val_accs[-1] > best_acc:
            #保存当前的最高精度
            best_acc = val_accs[-1]
            #保存当前的最优参数
            best_model_wts = copy.deepcopy(model.state_dict())

        #训练用时
        time_used = time.time() - since
        print(f"总用时: {time_used // 60:.0f}m {time_used % 60:.0f}s")

        #调整lr
        scheduler.step()

    #选择最优参数
    #加载最高精度下的参数
    torch.save(best_model_wts, "best_model.pth")
    train_process = pd.DataFrame({"epoch": range(num_epochs),
                                  "train_loss": train_losses,
                                  "train_acc": train_accs,
                                  "val_loss": val_losses,
                                  "val_acc": val_accs})

    return train_process

def matplot_acc_loss(train_process):
    plt.figure(figsize = (12,4))

    plt.subplot(1, 2, 1)
    plt.plot(train_process["epoch"], train_process.train_loss, "ro-", label = "Train Loss")
    plt.plot(train_process["epoch"], train_process.val_loss, "bs-", label="Val Loss")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(train_process["epoch"], train_process.train_acc, "ro-", label="Train Acc")
    plt.plot(train_process["epoch"], train_process.val_acc, "bs-", label="Val Acc")
    plt.legend()
    plt.xlabel("Epoch")
    plt.ylabel("Acc")
    plt.show()

if __name__ == '__main__':
    #模型实例化
    GoogLeNet = GoogLeNet(Inception)
    t_dataloader, v_dataloader = train_val_data_process()
    train_process = train_model_process(GoogLeNet, t_dataloader, v_dataloader, 50)
    matplot_acc_loss(train_process)