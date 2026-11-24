import csv
import random
from collections import Counter
from pathlib import Path

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

full_rows = read_csv("data/splits.csv")
balanced_rows = read_csv("data/splits_balanced550.csv")

full_train = [r for r in full_rows if r["split"] == "train"]
validation = [r for r in full_rows if r["split"] == "val"]
reference_train = [r for r in balanced_rows if r["split"] == "train"]
fieldnames = list(full_rows[0].keys())

full_by_grade = {
    g: [r for r in full_train if int(r["label"]) == g]
    for g in range(5)
}
reference_by_grade = {
    g: [r for r in reference_train if int(r["label"]) == g]
    for g in range(5)
}

def allocate(weights, total):
    raw = [w / sum(weights) * total for w in weights]
    counts = [int(x) for x in raw]
    remainder = total - sum(counts)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in order[:remainder]:
        counts[i] += 1
    return counts

total = 2750
natural_counts = allocate([len(full_by_grade[g]) for g in range(5)], total)
moderate_counts = allocate(
    [len(full_by_grade[g]) ** 0.5 for g in range(5)], total
)

conditions = {
    "natural": natural_counts,
    "moderate": moderate_counts,
}

for condition, target_counts in conditions.items():
    rng = random.Random(2026)
    selected = []

    for grade, target in enumerate(target_counts):
        common = list(reference_by_grade[grade])
        rng.shuffle(common)

        # Reuse balanced-run images wherever possible.
        chosen = common[:min(target, len(common))]

        # If this condition needs more than 550 of a grade, add unused images.
        if len(chosen) < target:
            chosen_paths = {r["path"] for r in chosen}
            extras = [
                r for r in full_by_grade[grade]
                if r["path"] not in chosen_paths
            ]
            rng.shuffle(extras)
            chosen.extend(extras[:target - len(chosen)])

        if len(chosen) != target:
            raise RuntimeError(f"Could not select {target} images for grade {grade}.")
        selected.extend(chosen)

    output = Path(f"data/splits_control_{condition}.csv")
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected + validation)

    counts = Counter(int(r["label"]) for r in selected)
    print(f"{condition} training counts:", dict(sorted(counts.items())))
    print(f"{condition} total training images:", len(selected))
    print(f"Validation images retained:", len(validation))
    print("Wrote:", output)
