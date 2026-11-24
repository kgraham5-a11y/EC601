import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


ROOT = Path("/projectnb/ece601/kgraham5/diabetic-retinopathy")
CHECKPOINT = ROOT / "models/best_macro_f1_densenet121.pth"
MANIFEST = ROOT / "data/splits.csv"
OUTPUT_DIR = ROOT / "gradcam_results"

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
        return self.transform(image), int(row["label"]), row["path"]


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

with MANIFEST.open(newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["split"] == "val"]

dataset = RetinalDataset(rows, transform)
loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

model = models.densenet121(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, 5)
state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.to(device)
model.eval()

# First, get predictions on the validation set so we can choose
# examples that were both correctly and incorrectly classified.
candidates = {grade: {"correct": None, "wrong": None} for grade in range(5)}

with torch.no_grad():
    for images, labels, paths in loader:
        logits = model(images.to(device))
        probabilities = torch.softmax(logits, dim=1)
        confidences, predictions = probabilities.max(dim=1)

        for i, path in enumerate(paths):
            true_grade = int(labels[i])
            pred_grade = int(predictions[i])
            kind = "correct" if true_grade == pred_grade else "wrong"

            if candidates[true_grade][kind] is None:
                candidates[true_grade][kind] = (
                    path, true_grade, pred_grade, float(confidences[i])
                )

selected = []
for grade in range(5):
    for kind in ("correct", "wrong"):
        item = candidates[grade][kind]
        if item is not None:
            selected.append((kind, *item))

print(f"Selected {len(selected)} validation examples.", flush=True)

# Grad-CAM hooks on the last ResNet18 convolutional block.
activations = {}
gradients = {}

def save_activation(module, inputs, output):
    activations["value"] = output
    output.register_hook(lambda grad: gradients.__setitem__("value", grad))

hook = model.features.denseblock4.register_forward_hook(save_activation)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
summary_rows = []

for kind, relative_path, true_grade, predicted_grade, confidence in selected:
    image_path = ROOT / relative_path
    with Image.open(image_path) as im:
        original = im.convert("RGB").resize((224, 224))

    input_tensor = transform(original).unsqueeze(0).to(device)
    activations.clear()
    gradients.clear()
    model.zero_grad(set_to_none=True)

    logits = model(input_tensor)
    logits[0, predicted_grade].backward()

    activation = activations["value"]
    gradient = gradients["value"]

    channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((channel_weights * activation).sum(dim=1, keepdim=True))
    cam = F.interpolate(
        cam, size=(224, 224), mode="bilinear", align_corners=False
    )[0, 0]
    cam = cam.detach().cpu().numpy()

    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)

    # Red overlay: brighter regions indicate greater Grad-CAM response.
    base = np.asarray(original, dtype=np.float32)
    alpha = (0.55 * cam)[..., None]
    red = np.zeros_like(base)
    red[..., 0] = 255
    overlay = np.clip(base * (1 - alpha) + red * alpha, 0, 255).astype(np.uint8)

    filename = (
        f"{kind}_true{true_grade}_pred{predicted_grade}_"
        f"{Path(relative_path).stem}.png"
    )
    Image.fromarray(overlay).save(OUTPUT_DIR / filename)

    summary_rows.append({
        "image": relative_path,
        "case": kind,
        "true_grade": true_grade,
        "predicted_grade": predicted_grade,
        "prediction_confidence": f"{confidence:.4f}",
        "heatmap_file": filename,
    })
    print(
        f"{kind}: true={true_grade}, predicted={predicted_grade}, "
        f"confidence={confidence:.3f} -> {filename}",
        flush=True,
    )

hook.remove()

with (OUTPUT_DIR / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)

print("Grad-CAM overlays saved in:", OUTPUT_DIR, flush=True)
