import torch
import torch.nn as nn
import torchvision.models as models
from loader import train_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используем устройство: {device}")

# Загружаем предобученный ResNet50
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

# Заморозим все слои, чтобы сначала обучить только новый классификатор
for param in model.parameters():
    param.requires_grad = False

# Заменяем последний полносвязный слой (fc) на новый для 7 классов
num_features = model.fc.in_features  # у ResNet50 это 2048
model.fc = nn.Linear(num_features, 7)

model = model.to(device)

#Сравнивает предсказание с правильным ответом
criterion = nn.CrossEntropyLoss()

# Обучаем только параметры нового слоя
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

# Если в будущем разморозим всю сеть, понадобится другой оптимизатор
# optimizer_full = torch.optim.Adam(model.parameters(), lr=1e-5)

if __name__ == '__main__':
    data_iter = iter(train_loader)
    images, labels = next(data_iter)
    images, labels = images.to(device), labels.to(device)

    outputs = model(images)
    print(outputs.shape)  # должно быть [batch_size, 7]