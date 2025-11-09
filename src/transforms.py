
import cv2
import numpy as np
import torch
from torchvision import transforms

class ResizeNormalize:
    """
    Converts image to grayscale, resizes to fixed height while keeping aspect ratio,
    pads width to nearest multiple of 4 (for CNN downsampling), and normalizes to [0,1].
    """

    def __init__(self, img_height=32, min_width=32):
        self.img_height = img_height
        self.min_width = min_width

    def __call__(self, img):
        # Convert to grayscale if needed
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        h, w = img.shape

        # keep aspect ratio, target height = self.img_height
        new_w = int(w * (self.img_height / h))
        img = cv2.resize(img, (new_w, self.img_height), interpolation=cv2.INTER_CUBIC)

        # normalize to [0,1]
        img = img.astype(np.float32) / 255.0

        # pad width to be at least min_width and multiple of 4
        new_w = max(self.min_width, new_w)
        pad_w = (4 - new_w % 4) % 4
        img = cv2.copyMakeBorder(img, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=1.0)

        # add channel dimension (1, H, W)
        img = torch.from_numpy(img).unsqueeze(0)
        return img


# Optional augmentation transforms for training
train_augmentations = transforms.Compose([
    transforms.RandomApply([
        transforms.RandomRotation(degrees=3),
    ], p=0.5),
])
