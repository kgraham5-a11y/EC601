import csv
import random
from collections import Counter
from pathlib import Path

source = Path("data/splits.csv")
destination = Path("data/splits_balanced550.csv")
rng = random.Random(42)

with source.open(newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

train_rows = [r for r in rows if r["split"] == "train"]
val_rows = [r for r in rows if r["split"] == "val"]

selected_train = []
for grade in map(str, range(5)):
    grade_rows = [r for r in train_rows if r["label"] == grade]
    if len(grade_rows) < 550:
        raise SystemExit(f"Grade {grade} has only {len(grade_rows)} training images.")
    selected_train.extend(rng.sample(grade_rows, 550))

# Keep every original validation row, unchanged.
new_rows = selected_train + val_rows

with destination.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(new_rows)

print("Created:", destination)
print("Training counts:", dict(sorted(Counter(r["label"] for r in selected_train).items())))
print("Validation counts:", dict(sorted(Counter(r["label"] for r in val_rows).items())))
print("Total rows:", len(new_rows))
