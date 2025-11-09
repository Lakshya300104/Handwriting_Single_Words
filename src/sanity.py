# src/sanity.py

from src.dataset_loader import get_dataloader
from src.config import TRAIN_CSV, TRAIN_IMG_DIR

if __name__ == "__main__":
    loader = get_dataloader(TRAIN_CSV, TRAIN_IMG_DIR, batch_size=2, augment=True)
    batch = next(iter(loader))
    print(batch[0].shape)   # images tensor
    print(batch[1].shape)   # concatenated labels
