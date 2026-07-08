"""Carotid ultrasound image dataset (Experiment E2/E3/E4/E5).

File discovery and transforms are real/working. Supports training
augmentation (random flip, rotation, color jitter) and separate
val/test transforms (no augmentation).
"""

from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

DEFAULT_IMAGES_DIR = (
    "/home/jupyter-truongnn/MS-2025/FinalProjectIT2039/"
    "clinical_carotid_dataset_v3/CAROTID_IMAGES"
)

IMAGENET_STATS = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(**IMAGENET_STATS),
    transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
])

VAL_TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(**IMAGENET_STATS),
])


def discover_patient_images(patient_id: str, images_dir: str = DEFAULT_IMAGES_DIR):
    """Glob all PNG files belonging to a patient."""
    return sorted(Path(images_dir).glob(f"{patient_id}_*.png"))


class CarotidImageDataset(Dataset):
    """Multi-image-per-patient dataset with mean pooling."""

    def __init__(self, patient_ids, labels, images_dir: str = DEFAULT_IMAGES_DIR,
                 transform=VAL_TEST_TRANSFORM):
        self.patient_ids = list(patient_ids)
        self.labels = list(labels)
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        label = self.labels[idx]
        image_paths = discover_patient_images(patient_id, self.images_dir)
        images = [self.transform(Image.open(p).convert("RGB")) for p in image_paths]

        if not images:
            raise ValueError(f"No images found for patient {patient_id}")

        pooled = torch.stack(images).mean(dim=0)
        return pooled, torch.tensor(label, dtype=torch.long)
