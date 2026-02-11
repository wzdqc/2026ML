# @Author  : WzDqC
# @Time    : 2026/2/9 20:50
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from PIL import Image
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import transforms
from model import GoogLeNet, Inception

if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = GoogLeNet(Inception)
    model.load_state_dict(torch.load("best_model.pth", map_location = device))
    model = model.to(device)
    model.eval()

    classes = ["Apple", "Banana", "Mango", "Pear", "Tomato"]

    raw_image = Image.open("image_3.jpeg").convert('RGB')

    #归一化
    normalize = transforms.Normalize([0.800, 0.656, 0.490],
                                     [0.212, 0.285, 0.342])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize
    ])

    image_tensor = test_transform(raw_image).unsqueeze(0).to(device) #unsqueeze增加批次通道

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim = 1)
        conf, pre_label = torch.max(probabilities, dim = 1)

        result_idx = pre_label.item()
        confidence = conf.item() * 100

    print(f"Prediction is: {classes[result_idx]}")
    print(f"Confidence: {confidence:.2f}%")

    plt.imshow(raw_image)
    plt.title(f"Prediction: {classes[result_idx]} ({confidence:.2f}%)")
    plt.axis('off')
    plt.show()