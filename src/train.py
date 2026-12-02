import csv
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset import train_loader, val_loader   # the test set is deliberately NOT imported here
from model import TrafficSignCNN

SEED = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = REPO_ROOT / 'models' / 'best_model_v5_val.pth'
HISTORY = REPO_ROOT / 'models' / 'history_v5_val.csv'


def evaluate(model, loader, criterion, device):
    """Average loss and accuracy (%) of the model on one loader."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, 100 * correct / total


if __name__ == '__main__':
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = TrafficSignCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 80
    patience = 5
    best_val_loss = float('inf')
    patience_counter = 0
    history = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}'):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history.append({'epoch': epoch + 1, 'train_loss': train_loss, 'val_loss': val_loss, 'val_acc': val_acc})
        print(f'Epoch {epoch+1}: train loss={train_loss:.4f}, val loss={val_loss:.4f}, val acc={val_acc:.2f}%')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), CHECKPOINT)
            print(f'  New best val loss: {val_loss:.4f} -- checkpoint saved to {CHECKPOINT.name}')
        else:
            patience_counter += 1
            print(f'  No improvement. Patience: {patience_counter}/{patience}')
            if patience_counter >= patience:
                print(f'Early stopping triggered after epoch {epoch+1}.')
                break

    with open(HISTORY, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    best = min(history, key=lambda h: h['val_loss'])
    print(f"Training complete. Best epoch: {best['epoch']} "
          f"(val loss={best['val_loss']:.4f}, val acc={best['val_acc']:.2f}%)")
    print(f'History saved to {HISTORY.name}')
