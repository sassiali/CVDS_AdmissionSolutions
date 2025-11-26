import csv
import numpy as np
from typing import Set, Tuple, List
import torch
import torch.utils
import torch.utils.data
import torch.nn as nn
import torchvision
NoneType = type(None)
import matplotlib.pyplot as plt
from IPython.display import display, clear_output
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.models import vgg11, mobilenet_v2
import torchvision.transforms as transforms
import time

print(np.__version__)
print(torch.__version__)
print(torchvision.__version__)
print(plt.__version__)
print(Image.__version__)

x = torch.rand((3, 224, 224))
print(x.shape)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

try:
    img = Image.open("example.jpg")
    img_tensor = transform(img)
    print(img_tensor.shape)
except FileNotFoundError:
    print("Image 'example.jpg' non trouvée.")

model_vgg = vgg11(pretrained=False)
model_mobilenet = mobilenet_v2(pretrained=False)
print(model_vgg)
print(model_mobilenet)

mean_val = torch.mean(x)
print(mean_val)
