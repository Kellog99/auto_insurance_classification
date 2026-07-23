import copy
from typing import Tuple

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.tabular_net import TabularNet


def compute_classification_metrics(
        logits: torch.Tensor,
        targets: torch.Tensor,
        threshold: float = 0.5
):
    """
    Computes Precision, Recall, and F1-score for binary classification.

    Args:
        logits (torch.Tensor): Raw, unactivated model outputs (before sigmoid).
        targets (torch.Tensor): True labels (0 or 1).
        threshold (float): Threshold to binarize predictions. Default is 0.5.

    Returns:
        dict: A dictionary containing precision, recall, and f1 score.
    """
    # 1. Convert raw logits to binary predictions (0 or 1)
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    targets = targets.float()

    # 2. Calculate True Positives, False Positives, and False Negatives
    tp = torch.sum(torch.logical_and((preds == 1), (targets == 1))).item()
    fp = torch.sum(torch.logical_and((preds == 1), (targets == 0))).item()
    fn = torch.sum(torch.logical_and((preds == 0), (targets == 1))).item()

    # 3. Compute metrics with epsilon to prevent division by zero
    eps = 1e-7
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1_score = 2 * (precision * recall) / (precision + recall + eps)
    accuracy = (preds == targets).float().mean()
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score
    }


def evaluate(
        model: nn.Module,
        loader: DataLoader,
        criterion: nn.Module,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x_cat, x_num, y in loader:
            x_cat, x_num, y = x_cat.to(device), x_num.to(device), y.to(device)
            logits = model(x_cat, x_num)
            loss = criterion(logits, y.squeeze())
            total_loss += loss.item() * y.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == y.squeeze()).sum().item()
            n += x_cat.shape[0]
    return total_loss / n, correct / n


def train(
        model: TabularNet,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        epochs: int = 20,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
) -> Tuple[nn.Module, list[float], list[float]]:
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.5], device=device), reduction="mean")
    scheduler = ExponentialLR(optimizer, gamma=0.9)
    model.to(device)

    # 1. Wrap the range in tqdm and assign it to a variable
    pbar = tqdm(range(1, epochs + 1), desc="Training Progress")
    train_len: int = len(train_loader.dataset)
    bl: float = float("inf")
    bm = model.state_dict()

    losses = {
        "train": [],
        "val": []
    }
    for e in pbar:
        model.train()
        running_loss = 0.0
        acc_train = 0.0
        for x_cat, x_num, y in train_loader:
            x_cat, x_num, y = x_cat.to(device), x_num.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x_cat=x_cat, x_num=x_num)
            loss = criterion(logits, y.squeeze())
            loss.backward()
            optimizer.step()

            acc_train += ((logits.sigmoid() > 0.5).float() == y.squeeze()).float().sum().item()
            running_loss += loss.item() * y.size(0)

        acc_train /= train_len
        running_loss = running_loss / train_len
        val_loss, val_acc = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
        )
        if e > int(epochs * 0.3):
            if bl > val_loss:
                bl = val_loss
                bm = copy.deepcopy(model.state_dict())
            if e % 3 == 0:
                scheduler.step()

        losses["train"].append(running_loss)
        losses["val"].append(val_loss)

        # 2. Update the progress bar with the metrics
        pbar.set_postfix({
            "train_loss": f"{running_loss:.4f}",
            "train_acc": f"{acc_train:.4f}",
            "val_loss": f"{val_loss:.4f}",
            "val_acc": f"{val_acc:.4f}"
        })
    model.load_state_dict(bm)

    return model, losses["train"], losses["val"]
