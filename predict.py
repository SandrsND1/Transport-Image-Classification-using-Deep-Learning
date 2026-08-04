import torch
import torchvision.models as models
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os

# ── настройки ──
MODEL_PATH  = "Project ML/best_model copy.pth"
IMAGE_DIR   = "Project ML/New vehicles"
NUM_CLASSES = 7
CLASS_NAMES = ["Auto Rickshaws", "Bikes", "Cars", "Motorcycles", "Planes", "Ships", "Trains"]

# ── трансформация (такая же, как val/test в loader.py) ─────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ── загрузка модели ────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

print(f"Модель загружена: {MODEL_PATH}")
print(f"Устройство: {device}\n")

# ── предсказание для одного изображения ───────────────────────────────────
def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        conf, pred = torch.max(probs, 0)
    return CLASS_NAMES[pred.item()], conf.item(), img, probs

# ── обход папки New vehicles ───────────────────────────────────────────────
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if os.path.splitext(f)[1].lower() in EXTENSIONS
]

if not image_files:
    print(f"В папке '{IMAGE_DIR}' нет изображений. Добавьте фото и запустите снова.")
else:
    cols = min(4, len(image_files))
    rows = (len(image_files) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = [axes] if rows == 1 and cols == 1 else axes
    axes_flat = [ax for row in (axes if rows > 1 else [axes]) for ax in (row if cols > 1 else [row])]

    for idx, fname in enumerate(image_files):
        path = os.path.join(IMAGE_DIR, fname)
        label, confidence, img, probs = predict(path)

        print(f"{fname:40s}  →  {label} ({confidence*100:.1f}%)")
        for i, (cls, p) in enumerate(zip(CLASS_NAMES, probs)):
            print(f"    {cls:<20s} {p*100:5.1f}%")
        print()

        ax = axes_flat[idx]
        ax.imshow(img)
        ax.set_title(f"{label}\n{confidence*100:.1f}%", fontsize=10)
        ax.axis("off")

    # скрываем лишние ячейки
    for idx in range(len(image_files), len(axes_flat)):
        axes_flat[idx].axis("off")

    plt.tight_layout()
    plt.show()
