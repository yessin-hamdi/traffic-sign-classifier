import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset import full_train_loader   # all 26,640 training images; no validation, no test
from model import TrafficSignCNN

SEED = 42
EPOCHS = 27   # best epoch found by early stopping on the validation split (v5, see history_v5_val.csv)
REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = REPO_ROOT / 'models' / 'model_v5_full.pth'
HISTORY = REPO_ROOT / 'models' / 'history_v5_full.csv'

if __name__ == '__main__':
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    print(f'Training on {len(full_train_loader.dataset)} images for a fixed {EPOCHS} epochs')

    model = TrafficSignCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    history = []

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(full_train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}'):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(full_train_loader.dataset)
        history.append({'epoch': epoch + 1, 'train_loss': train_loss})
        print(f'Epoch {epoch+1}: train loss={train_loss:.4f}')

    # No early stopping: the final model after the fixed number of epochs is the one we keep
    torch.save(model.state_dict(), CHECKPOINT)

    with open(HISTORY, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    print(f'Training complete. Model saved to {CHECKPOINT.name}, history to {HISTORY.name}')
