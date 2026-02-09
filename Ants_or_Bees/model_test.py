# @Author  : WzDqC
# @Time    : 2026/2/4 18:30
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from model import GoogLeNet, Inception
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import ImageFolder
def test_data_process():

    ROOT_VAL = r"hymenoptera_data\val"

    normalize = transforms.Normalize([0.532, 0.473, 0.345],
                                     [0.276, 0.248, 0.278])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])

    test_data = ImageFolder(ROOT_VAL, transform=test_transform)

    test_dataloader = Data.DataLoader(test_data,
                                   batch_size = 32,
                                   shuffle = False,
                                   num_workers = 0)

    return test_dataloader

def test_model_process(model, test_dataloader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    test_acc = 0.0
    test_num = 0

    with torch.no_grad():
        model.eval()
        for test_data_x, test_data_y in test_dataloader:
            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)

            output = model(test_data_x)
            pre_label = torch.argmax(output, dim = 1)
            test_acc += torch.sum(pre_label == test_data_y)
            test_num += test_data_x.size(0)

    test_acc = test_acc.double().item() / test_num
    print(f"Test Acc: {test_acc}")

if __name__ == '__main__':
    model = GoogLeNet(Inception)
    model.load_state_dict(torch.load("best_model.pth"))
    test_dataloader = test_data_process()
    test_model_process(model, test_dataloader)
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = model.to(device)
    #
    # classes = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    #            "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
    #
    # with torch.no_grad():
    #     model.eval()
    #     for b_x, b_y in test_dataloader:
    #         b_x = b_x.to(device)
    #         b_y = b_y.to(device)
    #
    #         output = model(b_x)
    #         pre_label = torch.argmax(output, dim = 1)
    #         result = pre_label.item()
    #         label = b_y.item()
    #
    #         print(f"Prediction: {classes[result]} <----> Label: {classes[label]}")