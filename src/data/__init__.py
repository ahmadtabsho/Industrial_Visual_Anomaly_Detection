from .mvtec import MVTecDataset, MVTEC_CATEGORIES
from .mvtec_ad2 import MVTecAD2Dataset, MVTEC_AD2_CATEGORIES
from .visa import VisADataset, VISA_CATEGORIES
from .btad import BTADDataset, BTAD_CATEGORIES
from .augmentation import DTDAugmentor, generate_pseudo_anomaly
from torch.utils.data import DataLoader
import torch


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    masks  = torch.stack([b[2] for b in batch])
    meta   = [b[3] for b in batch]
    return images, labels, masks, meta


def get_dataloader(dataset, batch_size=32, shuffle=False, num_workers=4):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
