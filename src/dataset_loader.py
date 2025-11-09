
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
from src.transforms import ResizeNormalize, train_augmentations
from src.config import CHARSET

# Create mappings between characters and integer indices
char_to_idx = {char: idx + 1 for idx, char in enumerate(CHARSET)}  # 0 reserved for blank
idx_to_char = {v: k for k, v in char_to_idx.items()}

class WordDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None, augment=False):
        self.data = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform or ResizeNormalize()
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def encode_label(self, text):
        return [char_to_idx[c] for c in text if c in char_to_idx]

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, row["FILENAME"])
        label_text = str(row["IDENTITY"])

        # Load image (grayscale handled in transform)
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        if self.augment:
            img = train_augmentations(torch.from_numpy(img.transpose(2, 0, 1)).float()/255.).permute(1, 2, 0).numpy()

        img_tensor = self.transform(img)

        label_encoded = self.encode_label(label_text)
        label_len = len(label_encoded)

        return {
            "image": img_tensor,
            "label": torch.IntTensor(label_encoded),
            "label_text": label_text,
            "label_len": label_len,
        }


def collate_fn(batch):
    # sort by width for CTC efficiency
    batch = sorted(batch, key=lambda x: x["image"].shape[-1], reverse=True)
    images = [item["image"] for item in batch]
    labels = [item["label"] for item in batch]
    label_lens = [item["label_len"] for item in batch]

    # pad images to max width in batch
    max_w = max([img.shape[-1] for img in images])
    imgs_padded = torch.zeros(len(images), 1, 32, max_w)
    for i, img in enumerate(images):
        imgs_padded[i, :, :, :img.shape[-1]] = img

    labels_concat = torch.cat(labels)
    label_lens = torch.IntTensor(label_lens)

    return imgs_padded, labels_concat, label_lens


def get_dataloader(csv_path, img_dir, batch_size=8, augment=False, num_workers=4):
    dataset = WordDataset(csv_path, img_dir, augment=augment)
    return DataLoader(dataset,
                      batch_size=batch_size,
                      shuffle=augment,
                      num_workers=num_workers,
                      collate_fn=collate_fn)
