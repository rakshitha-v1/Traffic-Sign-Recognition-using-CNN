import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os

os.makedirs("model", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

X_train = torch.tensor(np.load("dataset/X_train.npy"), dtype=torch.float32)
X_val   = torch.tensor(np.load("dataset/X_val.npy"), dtype=torch.float32)

y_train = torch.tensor(np.load("dataset/y_train.npy"), dtype=torch.long)
y_val   = torch.tensor(np.load("dataset/y_val.npy"), dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train,y_train),
    batch_size=128,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val,y_val),
    batch_size=128
)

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

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

best_acc = 0

for epoch in range(10):

    model.train()

    correct = 0
    total = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        output = model(X_batch)

        loss = criterion(output, y_batch)

        loss.backward()
        optimizer.step()

        pred = output.argmax(1)

        correct += (pred == y_batch).sum().item()
        total += y_batch.size(0)

    train_acc = correct / total * 100

    model.eval()

    with torch.no_grad():

        Xv = X_val.to(device)
        yv = y_val.to(device)

        out = model(Xv)

        pred = out.argmax(1)

        val_acc = (pred == yv).sum().item() / len(yv) * 100

    print(f"Epoch {epoch+1}/10  Train:{train_acc:.2f}%  Val:{val_acc:.2f}%")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(),"model/best_model.pth")

print("Best Accuracy:", best_acc)