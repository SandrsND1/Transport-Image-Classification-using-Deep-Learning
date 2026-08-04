import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
#3
#Data loader
data_dir = "Project ML/dataset"


image_size = 224

# Средние и стандартные отклонения для ImageNet (используются для нормализации)
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
#Аугментация 
train_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomHorizontalFlip(p=0.5),          # случайное отражение по горизонтали
    transforms.RandomRotation(15),                   # поворот до 15 градусов
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),                           # преобразуем в тензор [0, 1]
    transforms.Normalize(mean=mean, std=std)         # нормализуем
])

val_test_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

# Создаём датасеты
train_dataset = datasets.ImageFolder(root=f"{data_dir}/train", transform=train_transform)
val_dataset = datasets.ImageFolder(root=f"{data_dir}/val", transform=val_test_transform)
test_dataset = datasets.ImageFolder(root=f"{data_dir}/test", transform=val_test_transform)

# Выводим количество классов и названия
print(f"Классы: {train_dataset.classes}")
print(f"Количество классов: {len(train_dataset.classes)}")
print(f"Количество изображений в train: {len(train_dataset)}")
print(f"Количество изображений в val: {len(val_dataset)}")
print(f"Количество изображений в test: {len(test_dataset)}")

batch_size = 32   

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

def imshow(img, title=None):
    """Показывает изображение после денормализации."""
    img = img.numpy().transpose((1, 2, 0))
    # денормализация
    img = img * np.array(std) + np.array(mean)
    img = np.clip(img, 0, 1)
    plt.imshow(img)
    if title:
        plt.title(title)
    plt.show()

if __name__ == '__main__':
    # Возьмём один батч из train_loader
    data_iter = iter(train_loader)
    images, labels = next(data_iter)

    # Покажем первые 4 изображения
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for i in range(4):
        img = images[i].numpy().transpose((1, 2, 0))
        img = img * np.array(std) + np.array(mean)
        img = np.clip(img, 0, 1)
        axes[i].imshow(img)
        axes[i].set_title(f"Class: {train_dataset.classes[labels[i]]}")
        axes[i].axis('off')
    plt.show()