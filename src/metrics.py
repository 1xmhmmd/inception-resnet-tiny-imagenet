"""Classification metrics used by the project."""

from __future__ import annotations

import torch
from sklearn.metrics import f1_score


def top_k_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 5) -> float:
    k = min(k, logits.shape[1])
    topk = logits.topk(k, dim=1).indices
    return topk.eq(targets.view(-1, 1)).any(dim=1).float().mean().item()


def macro_f1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1).detach().cpu().numpy()
    labels = targets.detach().cpu().numpy()
    return float(f1_score(labels, predictions, average="macro"))
