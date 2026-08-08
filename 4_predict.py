import cv2
import numpy as np
import torch
import torch.nn as nn
from labels import CLASSES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_PATH = "dataset/Test/00044.png"

# ─── MODEL ──────────────────────────────────────────────────────────────────────
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 43)
        )
    def forward(self, x):
        return self.net(x)

# ─── LOAD MODEL ─────────────────────────────────────────────────────────────────
model = CNN().to(device)
model.load_state_dict(torch.load("model/best_model.pth", map_location=device))
model.eval()

# ─── PREPROCESS ─────────────────────────────────────────────────────────────────
img = cv2.imread(IMG_PATH)
img = cv2.resize(img, (32, 32))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = img.astype(np.float32) / 255.0
img = img.transpose(2, 0, 1)
img = np.expand_dims(img, axis=0)
img = torch.tensor(img, dtype=torch.float32).to(device)

# ─── PREDICT ────────────────────────────────────────────────────────────────────
with torch.no_grad():
    out        = model(img)
    probs      = torch.softmax(out, dim=1)[0]
    pred       = probs.argmax().item()
    confidence = probs[pred].item() * 100

# ─── OUTPUT ─────────────────────────────────────────────────────────────────────
print("=" * 45)
print(f"  Predicted Class : {pred}")
print(f"  Traffic Sign    : {CLASSES[pred]}")
print(f"  Confidence      : {confidence:.1f}%")
print("=" * 45)

# Top 5
print("\nTop 5 Predictions:")
print("-" * 45)
top5 = probs.argsort(descending=True)[:5]
for rank, idx in enumerate(top5, 1):
    idx  = idx.item()
    prob = probs[idx].item() * 100
    print(f"  {rank}. {CLASSES[idx]:40s} {prob:.1f}%")
print("-" * 45)