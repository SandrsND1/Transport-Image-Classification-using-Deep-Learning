import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import time
import copy

from loader import train_loader, val_loader, test_loader
from modelResNet import model, criterion, device

# Функция для обучения одной эпохи
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

# Функция для валидации/тестирования
def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data).item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

# Основной цикл обучения
def train_model(model, train_loader, val_loader, criterion, optimizer, device, scheduler=None, num_epochs=25, patience=5):
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    patience_counter = 0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 20)

        # Обучение
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f'Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}')

        # Валидация
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')

        # Если задан планировщик, обновляем его (если ReduceLROnPlateau, передаём val_loss)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # Сохраняем лучшую модель по валидационной точности
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), 'best_model.pth')
            print(f'Сохранена лучшая модель с точностью: {best_acc:.4f}')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Ранняя остановка на эпохе {epoch+1}')
                break

        print()

    time_elapsed = time.time() - since
    print(f'Обучение завершено за {time_elapsed // 60:.0f}м {time_elapsed % 60:.0f}с')
    print(f'Лучшая точность на валидации: {best_acc:.4f}')

    # Загружаем лучшие веса
    model.load_state_dict(best_model_wts)
    return model

if __name__ == '__main__':
    # ========== Этап 1: обучаем только последний слой ==========
    print("=== Этап 1: Обучение только классификатора ===")
    # Убеждаемся, что все слои, кроме fc, заморожены
    for param in model.parameters():
        param.requires_grad = False
    model.fc.requires_grad_(True)

    # Оптимизатор только для fc
    optimizer_stage1 = optim.Adam(model.fc.parameters(), lr=0.001)
    # Планировщик: уменьшаем lr в 10 раз, если валидационная потеря не улучшается 3 эпохи
    scheduler_stage1 = lr_scheduler.ReduceLROnPlateau(optimizer_stage1, mode='min', patience=3, factor=0.1)

    # Обучаем 10 эпох (можно настроить)
    model = train_model(model, train_loader, val_loader, criterion, optimizer_stage1, device,
                        scheduler=scheduler_stage1, num_epochs=10, patience=5)

    # ========== Этап 2: размораживаем все слои и дообучаем ==========
    print("\n=== Этап 2: Дообучение всей модели ===")
    # Размораживаем все слои
    for param in model.parameters():
        param.requires_grad = True

    # Уменьшаем скорость обучения
    optimizer_stage2 = optim.Adam(model.parameters(), lr=1e-5)
    # Можно также настроить планировщик
    scheduler_stage2 = lr_scheduler.ReduceLROnPlateau(optimizer_stage2, mode='min', patience=3, factor=0.1)

    # Дообучаем ещё 15 эпох (можно настроить)
    model = train_model(model, train_loader, val_loader, criterion, optimizer_stage2, device,
                        scheduler=scheduler_stage2, num_epochs=15, patience=5)

    # ========== Финальная оценка на тестовой выборке ==========
    print("\n=== Оценка на тестовой выборке ===")
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f'Test Loss: {test_loss:.4f} Test Acc: {test_acc:.4f}')