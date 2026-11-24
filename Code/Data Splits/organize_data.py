import os
import shutil

# Read CSV manually
labels = {}
with open('data/trainLabels.csv', 'r') as f:
    next(f)  # Skip header
    for line in f:
        parts = line.strip().split(',')
        if len(parts) >= 2:
            image_name = parts[0]
            severity = int(parts[1])
            labels[image_name] = severity

# Create severity folders
for severity in range(5):
    os.makedirs(f'data/train/{severity}', exist_ok=True)

# Copy images to correct folders
count = 0
for image_name, severity in labels.items():
    src_path = f'data/train/{image_name}.jpeg'
    
    if os.path.exists(src_path):
        dst_path = f'data/train/{severity}/{image_name}.jpeg'
        shutil.copy(src_path, dst_path)
        count += 1
        if count % 5000 == 0:
            print(f"Organized {count} images...")

print(f"✓ Complete! Organized {count} images")
