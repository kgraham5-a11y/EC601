import argparse
import csv
import os
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms


class RetinalDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["path"]) as im:
            image = im.convert("RGB")
        return self.transform(image), int(row["label"])


def select_rows(rows, limit_per_class, seed):
    """Optionally sample the same maximum number from each grade."""
    if limit_per_class is None:
        return rows

    rng = random.Random(seed)
    by_label = {label: [] for label in range(5)}
    for row in rows:
        by_label[int(row["label"])].append(row)

    selected = []
    for label in range(5):
        group = by_label[label]
        rng.shuffle(group)
        selected.extend(group[:limit_per_class])
    return selected


def report_metrics(true_labels, predicted_labels):
    # Rows are actual grades; columns are predicted grades.
    matrix = [[0] * 5 for _ in range(5)]
    for actual, predicted in zip(true_labels, predicted_labels):
        matrix[actual][predicted] += 1

    recalls = []
    f1_scores = []

    print("Per-grade metrics (grade: precision, recall, F1):", flush=True)
    for grade in range(5):
        tp = matrix[grade][grade]
        actual_count = sum(matrix[grade])
        predicted_count = sum(matrix[row][grade] for row in range(5))

        recall = tp / actual_count if actual_count else 0.0
        precision = tp / predicted_count if predicted_count else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        recalls.append(recall)
        f1_scores.append(f1)
        print(
            f"  {grade}: precision={precision:.3f}, "
            f"recall={recall:.3f}, F1={f1:.3f} (n={actual_count})",
            flush=True,
        )

    total = len(true_labels)
    accuracy = (
        sum(matrix[grade][grade] for grade in range(5)) / total
        if total else 0.0
    )
    balanced_accuracy = sum(recalls) / 5
    macro_f1 = sum(f1_scores) / 5
    mae = (
        sum(abs(a - p) for a, p in zip(true_labels, predicted_labels)) / total
        if total else 0.0
    )

    print(f"Accuracy:          {accuracy:.3f}", flush=True)
    print(f"Balanced accuracy: {balanced_accuracy:.3f}", flush=True)
    print(f"Macro-F1:          {macro_f1:.3f}", flush=True)
    print(f"Grade MAE:         {mae:.3f}", flush=True)
    print("Confusion matrix (actual rows, predicted columns):", flush=True)
    print("       predicted 0  1  2  3  4", flush=True)
    for grade, row in enumerate(matrix):
        print(f"actual {grade}:      " + "  ".join(str(x) for x in row), flush=True)

    return macro_f1


parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=1)
parser.add_argument(
    "--limit-per-class", type=int, default=20,
    help="Smoke-test cap per grade; use 0 for all images."
)
args = parser.parse_args()

random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)

# Use a GPU if the batch job has one; otherwise this pilot runs on CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}", flush=True)

with open("data/splits.csv", newline="") as f:
    all_rows = list(csv.DictReader(f))

train_rows = [r for r in all_rows if r["split"] == "train"]
val_rows = [r for r in all_rows if r["split"] == "val"]

limit = args.limit_per_class or None
train_rows = select_rows(train_rows, limit, seed=42)
val_rows = select_rows(val_rows, limit, seed=43)

print("Train images by grade:", dict(sorted(Counter(int(r["label"]) for r in train_rows).items())), flush=True)
print("Validation images by grade:", dict(sorted(Counter(int(r["label"]) for r in val_rows).items())), flush=True)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

train_dataset = RetinalDataset(train_rows, transform)
train_labels = torch.tensor(
    [int(row["label"]) for row in train_rows], dtype=torch.long
)
class_counts = torch.bincount(train_labels, minlength=5).float()
sample_weights = 1.0 / torch.sqrt(class_counts[train_labels])
sample_class_mass = torch.bincount(
    train_labels, weights=sample_weights, minlength=5
)
sampling_probs = sample_class_mass / sample_class_mass.sum()
print(
    "Expected sampler proportions (%):",
    {i: round(100 * value, 1)
     for i, value in enumerate(sampling_probs.tolist())},
    flush=True,
)

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True,
)
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    sampler=sampler,
    num_workers=0,
)
val_loader = DataLoader(
    RetinalDataset(val_rows, transform),
    batch_size=8,
    shuffle=False,
    num_workers=0,
)

weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
model = models.efficientnet_b0(weights=weights)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

os.makedirs("models", exist_ok=True)
best_macro_f1 = -1.0

for epoch in range(1, args.epochs + 1):
    model.train()
    total_loss = 0.0
    seen = 0
    train_correct = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        train_correct += (logits.argmax(dim=1) == labels).sum().item()
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        seen += labels.size(0)

    print(
        f"\\nEpoch {epoch}/{args.epochs}: "
        f"training loss={total_loss / seen:.4f}",
        flush=True,
    )
    print(
        f"Training accuracy on sampled batches: {train_correct / seen:.3f}",
        flush=True,
    )

    # Evaluate on the same held-out patients after every epoch.
    model.eval()
    true_labels = []
    predicted_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu().tolist()
            true_labels.extend(labels.tolist())
            predicted_labels.extend(predictions)

    print(
        "Validation prediction counts:",
        dict(sorted(Counter(predicted_labels).items())),
        flush=True,
    )
    macro_f1 = report_metrics(true_labels, predicted_labels)

    # Keep the model from the epoch with the best validation macro-F1.
    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        torch.save(model.state_dict(), "models/best_macro_f1_efficientnet_b0.pth")
        print(
            f"Saved new best checkpoint: macro-F1={best_macro_f1:.3f}",
            flush=True,
        )

print(
    f"Training complete. Best validation macro-F1: {best_macro_f1:.3f}",
    flush=True,
)
