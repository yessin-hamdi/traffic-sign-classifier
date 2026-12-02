from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Paths are built from this file's location, so scripts work from any folder
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = str(REPO_ROOT / 'data')
SPLIT_CSV = REPO_ROOT / 'splits' / 'train_val_split.csv'

train_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

# The GTSRB training folder is loaded twice: once augmented, once clean
train_full_aug = datasets.GTSRB(root=DATA_ROOT, split='train', download=True, transform=train_transform)
train_full_clean = datasets.GTSRB(root=DATA_ROOT, split='train', download=False, transform=test_transform)
test_data = datasets.GTSRB(root=DATA_ROOT, split='test', download=True, transform=test_transform)


def to_relpath(path):
    """'.../Training/00000/00000_00015.ppm' -> '00000/00000_00015.ppm' (same key as the CSV)."""
    p = Path(path)
    return f'{p.parent.name}/{p.name}'


# Look up every training image in the split file -> 'train' or 'val'
split_of = pd.read_csv(SPLIT_CSV).set_index('relpath')['split']
assignments = [split_of[to_relpath(path)] for path, _ in train_full_aug._samples]

train_idx = [i for i, s in enumerate(assignments) if s == 'train']
val_idx = [i for i, s in enumerate(assignments) if s == 'val']

train_data = Subset(train_full_aug, train_idx)          # 712 tracks, augmented -> for learning
val_data = Subset(train_full_clean, val_idx)            # 176 tracks, clean -> for early stopping
train_eval_data = Subset(train_full_clean, train_idx)   # same 712 tracks, clean -> for measuring train accuracy

train_loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False, num_workers=4)
train_eval_loader = DataLoader(train_eval_data, batch_size=32, shuffle=False, num_workers=4)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False, num_workers=4)

# Full training folder (train + val, all 888 tracks) -- for the final retrain once the epoch count is fixed
full_train_loader = DataLoader(train_full_aug, batch_size=32, shuffle=True, num_workers=4)
full_train_eval_loader = DataLoader(train_full_clean, batch_size=32, shuffle=False, num_workers=4)

if __name__ == '__main__':
    # Both copies must list the images in the same order, or the indices would point to different images
    assert train_full_aug._samples == train_full_clean._samples
    assert len(train_idx) + len(val_idx) == len(train_full_aug)

    print(f'Train samples:      {len(train_data)}')
    print(f'Validation samples: {len(val_data)}')
    print(f'Test samples:       {len(test_data)}')

    image, label = val_data[0]
    print(f'Image shape: {image.shape}, Label: {label}')
