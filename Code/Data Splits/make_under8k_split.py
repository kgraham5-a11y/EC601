import csv
import random
from collections import Counter
from pathlib import Path

source = Path("data/splits.csv")
destination = Path("data/splits_under8k.csv")
rng = random.Random(42)

with source.open(newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

train_rows = [r for r in rows if r["split"] == "train"]
val_rows = [r for r in rows if r["split"] == "val"]
grade0 = [r for r in train_rows if r["label"] == "0"]
other_grades = [r for r in train_rows if r["label"] != "0"]

if len(grade0) < 8000:
    raise SystemExit(f"Only found {len(grade0)} grade-0 training images.")

rng.shuffle(grade0)
selected_train = other_grades + grade0[:8000]
new_rows = selected_train + val_rows

with destination.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(new_rows)

print("Wrote:", destination)
print("Training counts:", dict(sorted(Counter(r["label"] for r in selected_train).items())))
print("Validation counts:", dict(sorted(Counter(r["label"] for r in val_rows).items())))
print("Validation rows unchanged:", len(val_rows) == sum(r["split"] == "val" for r in new_rows))
