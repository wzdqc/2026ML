# @Author  : WzDqC
# @Time    : 2026/2/11 18:29
import os
import random
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from shutil import copy

def mkfile(file):
    if not os.path.exists(file):
        os.makedirs(file)

file_path = "Fruits_data"
fruit_class = [cla for cla in os.listdir(file_path)]

mkfile("data/train")
for cla in fruit_class:
    mkfile("data/train/" + cla)

mkfile("data/val")
for cla in fruit_class:
    mkfile("data/val/" + cla)

split_rate = 0.1

for cla in fruit_class:
    cla_path = file_path + "/" + cla + "/"
    images = os.listdir(cla_path)
    num = len(images)
    eval_index = random.sample(images, k = int(num * split_rate))
    for index, image in enumerate(images):
        if image in eval_index:
            image_path = cla_path + image
            new_path = "data/valv/" + cla
            copy(image_path, new_path)

        else:
            image_path = cla_path + image
            new_path = "data/train/" + cla
            copy(image_path, new_path)
        print(f"\r[{cla}] processing [{index + 1}/{num}]", end = "")

    print()
print("processing done")