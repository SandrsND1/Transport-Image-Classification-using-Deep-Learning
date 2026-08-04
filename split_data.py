import os
import shutil
import random
from pathlib import Path
#1
#Код нужен только чтобы разбить данные по папкам

source_dir = Path("Project ML/Vehicles")

output_dir = Path("Project ML/dataset")

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# Создаём выходные папки
(train_dir := output_dir / "train").mkdir(parents=True, exist_ok=True)
(val_dir := output_dir / "val").mkdir(parents=True, exist_ok=True)
(test_dir := output_dir / "test").mkdir(parents=True, exist_ok=True)

for class_folder in source_dir.iterdir():
    if not class_folder.is_dir():
        continue
    
    # Собираем все изображения (можно добавить другие расширения)
    images = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.png")) + list(class_folder.glob("*.jpeg"))
    if not images:
        print(f"In folder {class_folder.name} no image, skip.")
        continue
    
    random.shuffle(images)
    n_train = int(len(images) * train_ratio)
    n_val = int(len(images) * val_ratio)
    
    train_images = images[:n_train]
    val_images = images[n_train:n_train + n_val]
    test_images = images[n_train + n_val:]
    
    # Создаём подпапки для этого класса в train/val/test
    (train_dir / class_folder.name).mkdir(exist_ok=True)
    (val_dir / class_folder.name).mkdir(exist_ok=True)
    (test_dir / class_folder.name).mkdir(exist_ok=True)
    
    for img in train_images:
        shutil.copy(img, train_dir / class_folder.name / img.name)
    for img in val_images:
        shutil.copy(img, val_dir / class_folder.name / img.name)
    for img in test_images:
        shutil.copy(img, test_dir / class_folder.name / img.name)
    
    print(f"Class {class_folder.name}: {len(train_images)} train, {len(val_images)} val, {len(test_images)} test")