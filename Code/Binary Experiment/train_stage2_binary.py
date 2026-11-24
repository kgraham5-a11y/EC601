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


ROOT = Path("/projectnb/ece601/kgraham5/diabetic-retinopathy")
MANIFEST = ROOT / "data/splits.csv"
BINARY_CHECKPOINT = ROOT / "models/best_binary_efficientnet_b0.pth"
OUT_CONDITIONAL = ROOT / "models/best_stage2_conditional_macro_f1.pth"
OUT_CASCADE = ROOT / "models/best_cascade_macro_f1.pth"

SEED = 42
EPOCHS = 10

random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, flush=True)


class RetinalDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / row["path"]) as im:
            image = im.convert("RGB")
        # Return original grade, 0–4.
        return self.transform(image), int(row["label"])


def make_effnet(num_classes):
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def report_metrics(true_labels, predictions, class_ids, title):
    matrix = [[0 for _ in class_ids] for _ in class_ids]
    index = {grade: i for i, grade in enumerate(class_ids)}

    for actual, predicted in zip(true_labels, predictions):
        matrix[index[actual]][index[predicted]] += 1

    recalls = []
    f1s = []
    print(f"\n{title}", flush=True)
    print("Per-grade precision, recall, F1:", flush=True)

    for grade in class_ids:
        i = index[grade]
        tp = matrix[i][i]
        actual_count = sum(matrix[i])
        predicted_count = sum(matrix[r][i] for r in range(len(class_ids)))

        recall = tp / actual_count if actual_count else 0.0
        precision = tp / predicted_count if predicted_count else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        recalls.append(recall)
        f1s.append(f1)
        print(
            f"  Grade {grade}: precision={precision:.3f}, "
            f"recall={recall:.3f}, F1={f1:.3f}, n={actual_count}",
            flush=True,
        )

    total = len(true_labels)
    accuracy = (
        sum(matrix[i][i] for i in range(len(class_ids))) / total
        if total else 0.0
    )
    balanced_accuracy = sum(recalls) / len(class_ids)
    macro_f1 = sum(f1s) / len(class_ids)

    print(f"Accuracy:          {accuracy:.3f}", flush=True)
    print(f"Balanced accuracy: {balanced_accuracy:.3f}", flush=True)
    print(f"Macro-F1:          {macro_f1:.3f}", flush=True)
    print("Confusion matrix (actual rows, predicted columns):", flush=True)
    print("          " + "  ".join(f"pred {g}" for g in class_ids), flush=True)
    for grade, row in zip(class_ids, matrix):
        print(f"actual {grade}:  " + "  ".join(str(x) for x in row), flush=True)

    return macro_f1


with MANIFEST.open(newline="") as f:
    rows = list(csv.DictReader(f))

train_rows = [r for r in rows if r["split"] == "train"]
val_rows = [r for r in rows if r["split"] == "val"]

# Stage 2 trains only on DR-positive training images.
stage2_train_rows = [r for r in train_rows if int(r["label"]) > 0]
train_counts = Counter(int(r["label"]) for r in stage2_train_rows)

print("Stage-2 training counts:", dict(sorted(train_counts.items())), flush=True)
print(
    "Validation counts:",
    dict(sorted(Counter(int(r["label"]) for r in val_rows).items())),
    flush=True,
)

# Moderate sampling among grades 1–4:
# each image weight is proportional to 1/sqrt(class count).
stage2_labels = torch.tensor(
    [int(r["label"]) - 1 for r in stage2_train_rows],
    dtype=torch.long,
)
counts = torch.bincount(stage2_labels, minlength=4).float()
sample_weights = 1.0 / torch.sqrt(counts[stage2_labels])

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True,
)

class_mass = torch.bincount(
    stage2_labels, weights=sample_weights, minlength=4
)
proportions = class_mass / class_mass.sum()
print(
    "Expected stage-2 sampling proportions:",
    {grade: round(100 * proportions[grade - 1].item(), 1)
     for grade in range(1, 5)},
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
    RetinalDataset(stage2_train_rows, transform),
    batch_size=8,
    sampler=sampler,
    num_workers=0,
)

# Use the entire validation set so stage 1 can route every image.
val_loader = DataLoader(
    RetinalDataset(val_rows, transform),
    batch_size=32,
    shuffle=False,
    num_workers=0,
)

# Load the previously trained binary EfficientNet-B0.
binary_model = make_effnet(2)
binary_state = torch.load(
    BINARY_CHECKPOINT, map_location="cpu", weights_only=True
)
binary_model.load_state_dict(binary_state)
binary_model.to(device)
binary_model.eval()

# Stage 1 decisions on all validation images; threshold is 0.5.
binary_predictions = []
with torch.no_grad():
    for images, _ in val_loader:
        logits = binary_model(images.to(device))
        dr_probability = torch.softmax(logits, dim=1)[:, 1]
        binary_predictions.extend((dr_probability >= 0.5).long().cpu().tolist())

binary_truth = [0 if int(r["label"]) == 0 else 1 for r in val_rows]
tn = sum(t == 0 and p == 0 for t, p in zip(binary_truth, binary_predictions))
fp = sum(t == 0 and p == 1 for t, p in zip(binary_truth, binary_predictions))
fn = sum(t == 1 and p == 0 for t, p in zip(binary_truth, binary_predictions))
tp = sum(t == 1 and p == 1 for t, p in zip(binary_truth, binary_predictions))
print(
    f"Stage-1 binary routing at threshold 0.5: TN={tn}, FP={fp}, "
    f"FN={fn}, TP={tp}",
    flush=True,
)

# Stage 2 model: four output classes, mapped internally as:
# original grades 1,2,3,4 -> model classes 0,1,2,3.
stage2_model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
)
stage2_model.classifier[1] = nn.Linear(
    stage2_model.classifier[1].in_features, 4
)
stage2_model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(stage2_model.parameters(), lr=0.0001)

os.makedirs(ROOT / "models", exist_ok=True)
best_conditional_f1 = -1.0
best_cascade_f1 = -1.0

for epoch in range(1, EPOCHS + 1):
    stage2_model.train()
    total_loss = 0.0
    seen = 0
    train_correct = 0

    for images, original_labels in train_loader:
        images = images.to(device)
        labels = (original_labels - 1).to(device)

        optimizer.zero_grad()
        logits = stage2_model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        train_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_loss += loss.item() * labels.size(0)
        seen += labels.size(0)

    print(
        f"\nEpoch {epoch}/{EPOCHS}: "
        f"stage-2 training loss={total_loss / seen:.4f}, "
        f"sampled-batch accuracy={train_correct / seen:.3f}",
        flush=True,
    )

    # Predict a severity for every validation image. For the conditional
    # metric, retain only validation images whose true grade is 1–4.
    stage2_model.eval()
    stage2_predictions = []
    with torch.no_grad():
        for images, _ in val_loader:
            logits = stage2_model(images.to(device))
            stage2_predictions.extend(
                (logits.argmax(dim=1) + 1).cpu().tolist()
            )

    positive_indices = [
        i for i, r in enumerate(val_rows) if int(r["label"]) > 0
    ]
    conditional_truth = [
        int(val_rows[i]["label"]) for i in positive_indices
    ]
    conditional_predictions = [
        stage2_predictions[i] for i in positive_indices
    ]

    conditional_f1 = report_metrics(
        conditional_truth,
        conditional_predictions,
        [1, 2, 3, 4],
        "Stage 2 only: validation images with true DR (grades 1–4)",
    )

    # Full cascade: binary stage routes images.
    cascade_predictions = [
        0 if binary_predictions[i] == 0 else stage2_predictions[i]
        for i in range(len(val_rows))
    ]
    cascade_truth = [int(r["label"]) for r in val_rows]

    cascade_f1 = report_metrics(
        cascade_truth,
        cascade_predictions,
        [0, 1, 2, 3, 4],
        "Full cascade: all validation images",
    )

    if conditional_f1 > best_conditional_f1:
        best_conditional_f1 = conditional_f1
        torch.save(stage2_model.state_dict(), OUT_CONDITIONAL)
        print(
            f"Saved best conditional stage-2 checkpoint: "
            f"macro-F1={best_conditional_f1:.3f}",
            flush=True,
        )

    if cascade_f1 > best_cascade_f1:
        best_cascade_f1 = cascade_f1
        torch.save(stage2_model.state_dict(), OUT_CASCADE)
        print(
            f"Saved best cascade stage-2 checkpoint: "
            f"macro-F1={best_cascade_f1:.3f}",
            flush=True,
        )

print(f"\nBest conditional stage-2 macro-F1: {best_conditional_f1:.3f}", flush=True)
print(f"Best full-cascade macro-F1: {best_cascade_f1:.3f}", flush=True)
print("Binary checkpoint:", BINARY_CHECKPOINT, flush=True)
print("Conditional checkpoint:", OUT_CONDITIONAL, flush=True)
print("Cascade checkpoint:", OUT_CASCADE, flush=True)
