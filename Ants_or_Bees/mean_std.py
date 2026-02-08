# @Author  : WzDqC
# @Time    : 2026/2/8 23:09
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
from PIL import Image
folder_path = "hymenoptera_data"

total_pixels = 0
sum_normalized_pixels_values = np.zeros(3)

for root, dirs, files in os.walk(folder_path):
    for filename in files:
        if filename.endswith((".jpg", ".png", ".jpeg", ".bmp")):
            image_path = os.path.join(root, filename)
            image = Image.open(image_path)
            image_array = np.array(image)

            normalized_image_array = image_array / 255.0

            total_pixels += normalized_image_array.shape[0] * normalized_image_array.shape[1]
            sum_normalized_pixels_values += np.sum(normalized_image_array, axis = (0, 1))

mean = sum_normalized_pixels_values / total_pixels

sum_squared_diff = np.zeros(3)

for root, dirs, files in os.walk(folder_path):
    for filename in files:
        if filename.endswith((".jpg", ".png", ".jpeg", ".bmp")):
            image_path = os.path.join(root, filename)
            image = Image.open(image_path)
            image_array = np.array(image)

            normalized_image_array = image_array / 255.0
            # print(normalized_image_array.shape)
            # print(mean.shape)
            # print(image_path)

            try:
                diff = (normalized_image_array - mean) ** 2
                sum_squared_diff += np.sum(diff, axis = (0, 1))
            except:
                print("捕获到自定义异常")

variance = sum_squared_diff / total_pixels
std = np.sqrt(variance)
print(f"Mean: {mean}")
print(f"Std: {std}")
