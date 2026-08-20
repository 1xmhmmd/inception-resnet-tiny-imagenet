"""Reproducible training entry point for the custom Tiny ImageNet model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn, optim

from src.data import build_dataloaders
from src.metrics import macro_f1, top_k_accuracy
from src.models import build_default_model


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    correct = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if training:
                loss.backward()
                optimizer.step()

            batch = targets.size(0)
            total_loss += loss.item() * batch
            total += batch
            correct += outputs.argmax(1).eq(targets).sum().item()

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="Path to tiny-imagenet-200")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--output-dir", default="results/run")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, train_loader, val_loader = build_dataloaders(
        args.data_dir, args.batch_size, args.val_batch_size, args.workers
    )
    model = build_default_model(dropout_rate=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    patience = 5
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device
        )

        model.eval()
        val_loss = 0.0
        val_total = 0
        val_correct = 0
        all_logits = []
        all_targets = []
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs)
                loss = criterion(logits, targets)
                batch = targets.size(0)
                val_loss += loss.item() * batch
                val_total += batch
                val_correct += logits.argmax(1).eq(targets).sum().item()
                all_logits.append(logits.cpu())
                all_targets.append(targets.cpu())

        val_loss /= val_total
        val_acc = val_correct / val_total
        logits = torch.cat(all_logits)
        targets = torch.cat(all_targets)
        f1 = macro_f1(logits, targets)
        top5 = top_k_accuracy(logits, targets, 5)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "macro_f1": f1,
            "top5_accuracy": top5,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(row)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), output_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping after epoch {epoch}.")
                break

    with (output_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
