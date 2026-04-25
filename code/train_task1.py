import copy

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF


torch.manual_seed(42)
np.random.seed(42)

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from submission_helper import save_task1_model

# class to mask the yellow corner
class MaskAllCorners:
    def __init__(self, size=5):
        self.size = size

    def __call__(self, image):
        image = np.array(image).copy()
        s = self.size
        image[:s, :s, :] = 0
        image[:s, -s:, :] = 0
        image[-s:, :s, :] = 0
        image[-s:, -s:, :] = 0
        return TF.to_pil_image(image)

# custom Dataset
class DiffuseDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        image = self.transform(image)
        return image, label

# CNN for task
class DiffuseCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # architecture of CNN
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4096, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
    # forwarding
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.classifier(x)
        return x




def build_loaders():
    # load .npz files
    train_data,  test_data = np.load("datasets/train_data.npz"), np.load("datasets/test_data_public.npz")

    # divide into features and targets
    X, y = train_data["X"], train_data["y"]
    X_test, y_test = test_data["X"], test_data["y"]

    # split train data into train and val stratify by y
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size = 0.2, random_state = 42, stratify = y)

    # transforms that applied into train and evel+test data
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        MaskAllCorners(size=5),
        transforms.ToTensor()
    ])

    eval_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor()
    ])

    # datasets
    train_dataset = DiffuseDataset(X_train, y_train, train_transform)
    val_dataset = DiffuseDataset(X_val, y_val, eval_transform)
    public_test_dataset = DiffuseDataset(X_test, y_test, eval_transform)

    # loaders
    train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True)
    val_loader = DataLoader(val_dataset, batch_size = 32, shuffle = False)
    public_test_loader = DataLoader(public_test_dataset, batch_size = 32, shuffle = False)

    return train_loader, val_loader, public_test_loader


def run_epoch(model, loader, criterion, device, optimizer=None):
    # set the model on eval or train
    if optimizer is None:
        model.eval()
    else:
        model.train()

    running_loss = 0
    running_correct = 0
    total = 0

    with torch.set_grad_enabled(optimizer is not None):
        for inputs, targets in loader:
            # current batch of images and labels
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

            preds = outputs.argmax(dim=1)

            running_loss += loss.item() * inputs.size(0)
            running_correct += (preds == targets).sum().item()
            total += targets.size(0)

    # loss and accuracy for epoch
    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    return epoch_loss, epoch_acc


def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs):
    model.to(device)

    best_weights = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # train model
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        # evaluate model on unseen data
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        # track best parameters of model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
            f"val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f}"
        )

    model.load_state_dict(best_weights)
    return model


def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

    return correct / total


def pipeline():
    # define loaders of data
    train_loader, val_loader, public_test_loader = build_loaders()

    # model, optimizer, criterion, device
    model = DiffuseCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # train model
    model = train_model(
        model,
        train_loader,val_loader,
        criterion,optimizer,device,
        20
    )

    # final evaluation
    val_acc = evaluate_accuracy(model, val_loader, device)
    public_test_acc = evaluate_accuracy(model, public_test_loader, device)

    print()
    print(f"Validation accuracy: {val_acc:.4f}")
    print(f"Test accuracy: {public_test_acc:.4f}")

    model = model.to("cpu")

    save_task1_model(model, 'task1_model.pkl')

if __name__ == "__main__":
    pipeline()
