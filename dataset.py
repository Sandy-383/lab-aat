"""
PlantVillage dataset loader with augmentation pipeline.
Expects data structured as: data/PlantVillage/<ClassName>/<image>.jpg
Download from: https://www.kaggle.com/datasets/emmarex/plantdisease
"""

import os
from pathlib import Path
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


IMAGE_SIZE = 128

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),                         # → [0, 1]
])

EVAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


def get_dataloaders(data_dir: str, batch_size: int = 64,
                    val_split: float = 0.15, num_workers: int = 2):
    """
    Returns (train_loader, val_loader, class_names).
    data_dir should contain one sub-folder per disease class.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_dir}'.\n"
            "Download PlantVillage from Kaggle and place it under data/PlantVillage/"
        )

    full_dataset = datasets.ImageFolder(root=str(data_dir),
                                        transform=TRAIN_TRANSFORMS)
    class_names = full_dataset.classes

    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    # Val split uses eval (no augmentation) transforms
    val_ds.dataset = datasets.ImageFolder(root=str(data_dir),
                                          transform=EVAL_TRANSFORMS)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)

    print(f"Classes  : {len(class_names)}")
    print(f"Train    : {train_size} images")
    print(f"Val      : {val_size} images")
    return train_loader, val_loader, class_names


def get_class_names(data_dir: str):
    return datasets.ImageFolder(root=data_dir).classes
