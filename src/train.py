# src/train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

from src.model_crnn import CRNN
from src.dataset_loader import get_dataloader
from src.config import (
    TRAIN_CSV, VAL_CSV,
    TRAIN_IMG_DIR, VAL_IMG_DIR,
    NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    BATCH_SIZE, NUM_WORKERS, CHECKPOINT_DIR, CHARSET
)
from src.utils import ctc_decode_greedy, calculate_accuracy

import pandas as pd
from tqdm import tqdm


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    epoch_loss = 0
    for batch in tqdm(loader, desc="Training", leave=False):
        images, labels, label_lens = batch
        images = images.to(device)
        labels = labels.to(device)

        preds = model(images)  # (T, B, num_classes)
        preds_log_softmax = preds.log_softmax(2)
        input_lengths = torch.IntTensor([preds.size(0)] * preds.size(1))  # time steps for each sequence

        loss = criterion(preds_log_softmax, labels, input_lengths, label_lens)
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        epoch_loss += loss.item()

    return epoch_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    val_loss = 0
    all_gt, all_pred = [], []
    for batch in tqdm(loader, desc="Validating", leave=False):
        images, labels, label_lens = batch
        images = images.to(device)
        labels = labels.to(device)

        preds = model(images)
        preds_log_softmax = preds.log_softmax(2)
        input_lengths = torch.IntTensor([preds.size(0)] * preds.size(1))
        loss = criterion(preds_log_softmax, labels, input_lengths, label_lens)
        val_loss += loss.item()

        # Decode top predictions for accuracy estimation
        decoded = ctc_decode_greedy(preds_log_softmax.cpu(), CHARSET)
        all_pred.extend(decoded)
        all_gt.extend(loader.dataset.data["IDENTITY"].iloc[:len(decoded)].tolist())

    acc_word, acc_char = calculate_accuracy(all_pred, all_gt)
    return val_loss / len(loader), acc_word, acc_char, all_gt, all_pred


def save_checkpoint(model, optimizer, epoch, best_val_loss, filename):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    path = os.path.join(CHECKPOINT_DIR, filename)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_val_loss": best_val_loss
    }, path)
    print(f"✅ Saved checkpoint: {path}")


if __name__ == "__main__":
    # ========= ENV SETUP =========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    # ========= DATALOADERS =========
    train_loader = get_dataloader(TRAIN_CSV, TRAIN_IMG_DIR,
                                  batch_size=BATCH_SIZE, augment=True, num_workers=NUM_WORKERS)
    val_loader = get_dataloader(VAL_CSV, VAL_IMG_DIR,
                                batch_size=BATCH_SIZE, augment=False, num_workers=NUM_WORKERS)

    # ========= MODEL / LOSS / OPT =========
    model = CRNN(pretrained=True).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")

    # ========= TRAIN LOOP =========
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n🚀 Epoch {epoch}/{NUM_EPOCHS}")
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, acc_word, acc_char, all_gt, all_pred = validate(model, val_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Word Acc: {acc_word:.2f}% | Char Acc: {acc_char:.2f}%")

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, best_val_loss, "best_model.pth")

            # Save CSV snapshot of predictions
            df_out = pd.DataFrame({"GroundTruth": all_gt, "Prediction": all_pred})
            os.makedirs("outputs/results", exist_ok=True)
            df_out.to_csv(f"outputs/results/val_epoch_{epoch}.csv", index=False)
            print(f"📄 Validation predictions saved: outputs/results/val_epoch_{epoch}.csv")
