import argparse

import torch
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

from dataset import test_loader, train_eval_loader, full_train_eval_loader
from model import TrafficSignCNN

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='models/best_model_v5_val.pth')
    parser.add_argument('--name', default='v5', help='used in the plot title and file name')
    parser.add_argument('--full', action='store_true',
                        help='model was trained on train+val: measure train accuracy on all training images')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = TrafficSignCNN().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(12, 10))
    plt.imshow(cm, cmap='Blues')
    plt.colorbar()
    plt.title(f'Confusion Matrix - Traffic Sign Classifier ({args.name})')
    plt.xlabel('Predicted class')
    plt.ylabel('True class')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{args.name}.png', dpi=150)
    print(f'Saved confusion_matrix_{args.name}.png')

    report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)

    class_metrics = []
    for cls in range(43):
        cls_str = str(cls)
        if cls_str in report:
            class_metrics.append({
                'class': cls,
                'precision': report[cls_str]['precision'],
                'recall': report[cls_str]['recall'],
                'f1': report[cls_str]['f1-score'],
                'support': report[cls_str]['support'],
            })

    class_metrics.sort(key=lambda m: m['recall'])

    print('\nWorst 10 classes by recall:')
    print(f"{'Class':>6} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>8}")
    for m in class_metrics[:10]:
        print(f"{m['class']:>6} {m['precision']:>10.3f} {m['recall']:>8.3f} {m['f1']:>8.3f} {m['support']:>8.0f}")

    print(f"\nOverall accuracy: {report['accuracy']:.4f}")
    print(f"Macro avg F1:     {report['macro avg']['f1-score']:.4f}")
    print(f"Weighted avg F1:  {report['weighted avg']['f1-score']:.4f}")

    print('\nTop confusions for the 5 weakest classes:')
    worst_classes = [m['class'] for m in class_metrics[:5]]
    for cls in worst_classes:
        row = cm[cls].copy()
        true_positives = row[cls]
        row[cls] = 0
        top_confusions = row.argsort()[::-1][:3]
        print(f'\nClass {cls} (correctly predicted {true_positives} times):')
        for conf_cls in top_confusions:
            if row[conf_cls] > 0:
                print(f'  -> predicted as class {conf_cls}: {row[conf_cls]} times')

    # --- Train/test gap: same model, evaluated on the clean (non-augmented) training split ---
    train_correct = 0
    train_total = 0
    with torch.no_grad():
        for images, labels in (full_train_eval_loader if args.full else train_eval_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)

    train_accuracy = 100 * train_correct / train_total
    test_accuracy = 100 * sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    print(f'\nTrain accuracy: {train_accuracy:.2f}%')
    print(f'Test accuracy:  {test_accuracy:.2f}%')
    print(f'Train/test gap: {train_accuracy - test_accuracy:.2f} points')
