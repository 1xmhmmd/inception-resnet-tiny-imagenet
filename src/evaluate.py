"""Evaluate a saved model checkpoint on Tiny ImageNet validation data."""

from __future__ import annotations

import argparse

import torch
from torch import nn

from src.data import build_dataloaders
from src.metrics import macro_f1, top_k_accuracy
from src.models import build_default_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, _, val_loader = build_dataloaders(args.data_dir)
    model = build_default_model().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    logits_all, targets_all = [], []
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            total_loss += criterion(logits, targets).item() * targets.size(0)
            total += targets.size(0)
            logits_all.append(logits.cpu())
            targets_all.append(targets.cpu())

    logits = torch.cat(logits_all)
    targets = torch.cat(targets_all)
    print(f"Val Loss: {total_loss / total:.4f}")
    print(f"Top-1 Accuracy: {(logits.argmax(1) == targets).float().mean().item():.4f}")
    print(f"Macro F1: {macro_f1(logits, targets):.4f}")
    print(f"Top-5 Accuracy: {top_k_accuracy(logits, targets, 5):.4f}")


if __name__ == "__main__":
    main()
