import csv
import random
from collections import Counter
from pathlib import Path

source = Path("data/splits.csv")

with source.open(newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

train_rows = [r for r in rows if r["split"] == "train"]
val_rows = [r for r in rows if r["split"] == "val"]

by_grade = {
    grade: [r for r in train_rows if int(r["label"]) == grade]
    for grade in range(5)
}

total_images = 2750
full_counts = [len(by_grade[g]) for g in range(5)]

def allocate(weights, total):
    """Largest-remainder allocation; counts sum exactly to total."""
    weight_sum = sum(weights)
    raw = [w / weight_sum * total for w in weights]
    counts = [int(x) for x in raw]
    remaining = total - sum(counts)
    order = sorted(
        range(len(raw)),
        key=lambda i: raw[i] - counts[i],
        reverse=True,
    )
    for i in order[:remaining]:
        counts[i] += 1
    return counts

allocations = {
    "balanced": [550] * 5,
    "natural": allocate(full_counts, total_images),
    "moderate": allocate([n ** 0.5 for n in full_counts], total_images),
}

# Make one reproducible shuffled list per grade. Each condition takes
# a prefix, so the smaller selections are nested within the larger ones.
shuffled_by_grade = {}
for grade in range(5):
    candidates = list(by_grade[grade])
    random.Random(42 + grade).shuffle(candidates)
    shuffled_by_grade[grade] = candidates

for condition, counts in allocations.items():
    selected_train = []
    for grade, count in enumerate(counts):
        if count > len(shuffled_by_grade[grade]):
            raise SystemExit(f"Not enough grade-{grade} images.")
        selected_train.extend(shuffled_by_grade[grade][:count])

    manifest_rows = selected_train + val_rows
    destination = Path(f"data/splits_control_{condition}.csv")

    with destination.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    observed = Counter(int(r["label"]) for r in selected_train)
    print(f"{condition}: training counts={dict(sorted(observed.items()))}")
    print(f"{condition}: training total={len(selected_train)}")
    print(f"{condition}: validation rows retained={len(val_rows)}")
    print(f"  wrote {destination}")

# Check all conditions retain exactly the same validation rows.
expected_val = sorted(
    (r["path"], r["label"], r["patient_id"])
    for r in val_rows
)
for condition in allocations:
    path = Path(f"data/splits_control_{condition}.csv")
    with path.open(newline="") as f:
        check_rows = list(csv.DictReader(f))
    actual_val = sorted(
        (r["path"], r["label"], r["patient_id"])
        for r in check_rows if r["split"] == "val"
    )
    assert actual_val == expected_val, f"Validation mismatch in {condition}"

print("Confirmed: the validation rows are identical in all three manifests.")
