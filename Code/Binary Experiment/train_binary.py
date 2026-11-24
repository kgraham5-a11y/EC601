import csv
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms


ROOT = Path("/projectnb/ece601/kgraham5/diabetic-retinopathy")
MANIFEST = ROOT / "data/splits.csv"
CHECKPOINT = ROOT / "models/best_binary_efficientnet_b0.pth"
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, flush=True)


class BinaryRetinalDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = ROOT / row["path"]

        with Image.open(path) as im:
            image = im.convert("RGB")

        # Original grade 0 -> No DR (0)
        # Original grades 1-4 -> DR present (1)
        binary_label = 0 if int(row["label"]) == 0 else 1
        return self.transform(image), binary_label


def evaluate(model, loader):
    model.eval()
    true_labels = []
    predicted_labels = []
    dr_scores = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1)
            scores = probabilities[:, 1].cpu().tolist()
            predictions = (probabilities[:, 1] >= 0.5).long().cpu().tolist()

            true_labels.extend(labels.tolist())
            predicted_labels.extend(predictions)
            dr_scores.extend(scores)

    # Confusion matrix: rows = actual; columns = predicted
    tn = sum(t == 0 and p == 0 for t, p in zip(true_labels, predicted_labels))
    fp = sum(t == 0 and p == 1 for t, p in zip(true_labels, predicted_labels))
    fn = sum(t == 1 and p == 0 for t, p in zip(true_labels, predicted_labels))
    tp = sum(t == 1 and p == 1 for t, p in zip(true_labels, predicted_labels))

    accuracy = (tn + tp) / len(true_labels)
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    balanced_accuracy = (sensitivity + specificity) / 2

    precision = tp / (tp + fp) if tp + fp else 0.0
    dr_f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision + sensitivity else 0.0
    )
    no_dr_f1 = (
        2 * specificity * (tn / (tn + fn))
        / (specificity + (tn / (tn + fn)))
        if specificity + (tn / (tn + fn)) else 0.0
    )
    macro_f1 = (dr_f1 + no_dr_f1) / 2

    print("Validation confusion matrix (actual rows, predicted columns):", flush=True)
    print(f"                 Pred No DR   Pred DR", flush=True)
    print(f"Actual No DR       {tn:6d}     {fp:6d}", flush=True)
    print(f"Actual DR          {fn:6d}     {tp:6d}", flush=True)
    print(f"Accuracy:          {accuracy:.3f}", flush=True)
    print(f"DR sensitivity:    {sensitivity:.3f}", flush=True)
    print(f"No-DR specificity: {specificity:.3f}", flush=True)
    print(f"Balanced accuracy: {balanced_accuracy:.3f}", flush=True)
    print(f"Macro-F1:          {macro_f1:.3f}", flush=True)
    print(f"DR precision:      {precision:.3f}", flush=True)

    return macro_f1


with MANIFEST.open(newline="") as f:
    rows = list(csv.DictReader(f))

train_rows = [r for r in rows if r["split"] == "train"]
val_rows = [r for r in rows if r["split"] == "val"]

train_labels = torch.tensor(
    [0 if int(r["label"]) == 0 else 1 for r in train_rows],
    dtype=torch.long,
)
val_labels = [0 if int(r["label"]) == 0 else 1 for r in val_rows]

train_counts = torch.bincount(train_labels, minlength=2)
print(
    f"Training counts: No DR={train_counts[0].item()}, "
    f"DR present={train_counts[1].item()}",
    flush=True,
)
print(
    f"Validation counts: No DR={val_labels.count(0)}, "
    f"DR present={val_labels.count(1)}",
    flush=True,
)

# Moderate binary sampling: per-image weight is inverse square root
# of its binary class count. Validation remains unsampled.
sample_weights = 1.0 / torch.sqrt(train_counts[train_labels].float())
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True,
)
class_mass = torch.bincount(
    train_labels, weights=sample_weights, minlength=2
)
class_proportions = class_mass / class_mass.sum()
print(
    "Expected training draw proportions:",
    {
        "No DR": round(100 * class_proportions[0].item(), 1),
        "DR present": round(100 * class_proportions[1].item(), 1),
    },
    flush=True,
)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

train_loader = DataLoader(
    BinaryRetinalDataset(train_rows, transform),
    batch_size=8,
    sampler=sampler,
    num_workers=0,
)
val_loader = DataLoader(
    BinaryRetinalDataset(val_rows, transform),
    batch_size=32,
    shuffle=False,
    num_workers=0,
)

weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
model = models.efficientnet_b0(weights=weights)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

os.makedirs(CHECKPOINT.parent, exist_ok=True)
best_macro_f1 = -1.0

for epoch in range(1, 11):
    model.train()
    total_loss = 0.0
    seen = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        seen += labels.size(0)

    print(
        f"\nEpoch {epoch}/10: training loss={total_loss / seen:.4f}",
        flush=True,
    )

    macro_f1 = evaluate(model, val_loader)
    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        torch.save(model.state_dict(), CHECKPOINT)
        print(
            f"Saved best checkpoint: macro-F1={best_macro_f1:.3f}",
            flush=True,
        )

print(f"Best validation macro-F1: {best_macro_f1:.3f}", flush=True)
print(f"Checkpoint: {CHECKPOINT}", flush=True)
