# src/utils.py
import torch
from src.config import CHARSET

# Mapping for index ↔ character
idx_to_char = {i + 1: c for i, c in enumerate(CHARSET)}
idx_to_char[0] = ""  # CTC blank

def ctc_decode_greedy(logits, charset=CHARSET):
    """
    Decodes CTC logits using greedy decoding.
    Input shape: (T, B, num_classes)
    Returns: list of predicted strings
    """
    _, preds = torch.max(logits, 2)  # (T, B)
    preds = preds.transpose(1, 0).detach().cpu().numpy()

    texts = []
    for seq in preds:
        string = ""
        prev_char = ""
        for idx in seq:
            char = idx_to_char.get(idx, "")
            if char != prev_char:  # collapse repeats
                string += char
            prev_char = char
        texts.append(string.strip())
    return texts


def calculate_accuracy(preds, gts):
    """
    Computes word-level and character-level accuracy.
    """
    total_chars, correct_chars = 0, 0
    correct_words = 0

    for p, g in zip(preds, gts):
        total_chars += len(g)
        correct_chars += sum(pc == gc for pc, gc in zip(p, g))
        if p == g:
            correct_words += 1

    acc_word = (correct_words / len(gts)) * 100 if gts else 0
    acc_char = (correct_chars / total_chars) * 100 if total_chars else 0
    return acc_word, acc_char
