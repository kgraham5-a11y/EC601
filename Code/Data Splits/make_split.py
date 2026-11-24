from pathlib import Path
import csv
import random
from collections import defaultdict, Counter

root = Path("data/train")
output = Path("data/splits.csv")
rng = random.Random(42)  # makes the split reproducible

# Gather image paths and labels from the severity folders.
by_patient = defaultdict(list)

for label in range(5):
    class_dir = root / str(label)
    if not class_dir.is_dir():
        raise FileNotFoundError(f"Missing folder: {class_dir}")

    for path in class_dir.iterdir():
        if path.is_file() and path.suffix.lower() in {".jpeg", ".jpg", ".png"}:
            # For filenames like 10_left.jpeg and 10_right.jpeg,
            # both eyes have patient ID "10".
            patient_id = path.stem.rsplit("_", 1)[0]
            by_patient[patient_id].append((str(path), label))

patients = list(by_patient)
rng.shuffle(patients)

# Hold out about 20% of patients for validation.
n_val = max(1, round(0.20 * len(patients)))
val_patients = set(patients[:n_val])

with output.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["path", "label", "patient_id", "split"])

    for patient_id, images in by_patient.items():
        split = "val" if patient_id in val_patients else "train"
        for image_path, label in images:
            writer.writerow([image_path, label, patient_id, split])

# Report counts so we can check all grades appear in both splits.
counts = {"train": Counter(), "val": Counter()}
for patient_id, images in by_patient.items():
    split = "val" if patient_id in val_patients else "train"
    for _, label in images:
        counts[split][label] += 1

print(f"Patients total: {len(patients)}")
print(f"Validation patients: {len(val_patients)}")
print(f"Manifest written to: {output}")
for split in ("train", "val"):
    print(f"{split} images by grade: " +
          ", ".join(f"{grade}={counts[split][grade]}" for grade in range(5)))

# Verify that no patient occurs in both splits.
assert not (set(patients) - val_patients) & val_patients
