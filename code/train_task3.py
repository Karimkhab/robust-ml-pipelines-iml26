import copy
import random
import sys
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from submission_helper import save_task3_model


torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


# FC NN for task
class MechanicsBudgetNN(nn.Module):
    def __init__(self):
        super().__init__()
        # architecture of NN
        self.net = nn.Sequential(
            nn.Linear(20, 19),
            nn.ReLU(),
            nn.Linear(19, 1)
        )

    def forward(self, x):
        return self.net(x)


def build_loaders():
    # load .csv files
    df = pd.read_csv("datasets/task3_train.csv")

    # divide into features and targets
    X = df.drop(columns=["anomaly"]).values.astype(np.float32)
    y = df["anomaly"].values.astype(np.float32)

    # split train data into train and val stratify by y
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2, random_state=42, stratify=y
    )

    # datasets
    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train).unsqueeze(1)
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val).unsqueeze(1)
    )
    full_dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y).unsqueeze(1)
    )

    # loaders
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    full_loader = DataLoader(full_dataset, batch_size=128, shuffle=True)

    # for BCEWithLogitsLoss disbalance
    train_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()
    full_pos_weight = (len(y) - y.sum()) / y.sum()

    return train_loader, val_loader, full_loader, train_pos_weight, full_pos_weight


def run_epoch(model, loader, criterion, device, optimizer=None):
    # set the model on eval or train
    if optimizer is None:
        model.eval()
    else:
        model.train()

    running_loss = 0.0
    all_logits = []
    all_targets = []

    with torch.set_grad_enabled(optimizer is not None):
        for inputs, targets in loader:
            # current batch of inputs and labels
            inputs = inputs.to(device)
            targets = targets.to(device)

            # compute loss from output and true value
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # for train only
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            all_logits.append(outputs.detach().cpu())
            all_targets.append(targets.detach().cpu())

    logits = torch.cat(all_logits).squeeze(1).numpy()
    targets = torch.cat(all_targets).squeeze(1).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))

    epoch_loss = running_loss / len(loader.dataset)
    pr_auc = average_precision_score(targets, probs)
    roc_auc = roc_auc_score(targets, probs)

    return epoch_loss, pr_auc, roc_auc


def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs):
    model.to(device)

    best_weights = copy.deepcopy(model.state_dict())
    best_val_pr_auc = -1.0
    best_epoch = 1
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        # train model
        train_loss, train_pr_auc, train_roc_auc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        # evaluate model on unseen data
        val_loss, val_pr_auc, val_roc_auc = run_epoch(
            model, val_loader, criterion, device
        )

        # track best parameters of model
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if epoch % 25 == 0:
            print(
                f"Epoch {epoch}/{epochs} | "
                f"train_loss: {train_loss:.4f} | "
                f"train_pr_auc: {train_pr_auc:.4f} | "
                f"train_roc_auc: {train_roc_auc:.4f} | "
                f"val_loss: {val_loss:.4f} | "
                f"val_pr_auc: {val_pr_auc:.4f} | "
                f"val_roc_auc: {val_roc_auc:.4f}"
            )

        # early stop if validation does not improve
        if stale_epochs >= 20:
            break

    model.load_state_dict(best_weights)
    return model, best_epoch


def train_full_model(model, full_loader, criterion, optimizer, device, epochs):
    model.to(device)

    for epoch in range(1, epochs + 1):
        # train model on all available data
        full_loss, full_pr_auc, full_roc_auc = run_epoch(
            model, full_loader, criterion, device, optimizer
        )

        if epoch % 50 == 0:
            print(
                f"Full epoch {epoch}/{epochs} | "
                f"loss: {full_loss:.4f} | "
                f"pr_auc: {full_pr_auc:.4f} | "
                f"roc_auc: {full_roc_auc:.4f}"
            )

    print(
        f"Full epoch {epoch}/{epochs} | "
        f"loss: {full_loss:.4f} | "
        f"pr_auc: {full_pr_auc:.4f} | "
        f"roc_auc: {full_roc_auc:.4f}"
    )

    return model


def pipeline():
    train_loader, val_loader, full_loader, train_pos_weight, full_pos_weight = build_loaders()

    # model, optimizer, criterion, device
    model = MechanicsBudgetNN()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([train_pos_weight], dtype=torch.float32, device=device)
    )


    # train model on train split and select best epoch on validation
    model, best_epoch = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        epochs=1000
    )

    # final evaluation on validation
    val_loss, val_pr_auc, val_roc_auc = run_epoch(model, val_loader, criterion, device)

    print()
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation PR-AUC: {val_pr_auc:.4f}")
    print(f"Validation ROC-AUC: {val_roc_auc:.4f}")
    print(f"Best epoch: {best_epoch}")

    # train final model on full data using selected number of epochs
    final_model = MechanicsBudgetNN()
    final_optimizer = torch.optim.AdamW(final_model.parameters(), lr=1e-3, weight_decay=1e-4)
    full_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([full_pos_weight], dtype=torch.float32, device=device)
    )

    final_model = train_full_model(
        final_model,
        full_loader,
        full_criterion,
        final_optimizer,
        device,
        epochs=best_epoch
    )

    final_model = final_model.to("cpu")
    save_task3_model(final_model, "task3_model.pkl")


if __name__ == "__main__":
    pipeline()