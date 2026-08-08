import numpy as np
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# SAME MODEL AS train.py
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(

            nn.Conv2d(3,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64,128,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),

            nn.Linear(128*4*4,256),
            nn.ReLU(),

            nn.Dropout(0.4),

            nn.Linear(256,43)
        )

    def forward(self,x):
        return self.net(x)

# Load model
model = CNN().to(device)
model.load_state_dict(torch.load("model/best_model.pth", map_location=device))
model.eval()

# Load validation data
X_val = torch.tensor(np.load("dataset/X_val.npy"), dtype=torch.float32).to(device)
y_val = torch.tensor(np.load("dataset/y_val.npy"), dtype=torch.long).to(device)

# Evaluate
with torch.no_grad():
    out = model(X_val)
    pred = out.argmax(1)

    acc = (pred == y_val).sum().item() / len(y_val) * 100

print("Validation Accuracy =", acc)