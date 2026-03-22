"""Two-stage inference: detect products (class-agnostic) → classify each crop.

Stage 1: YOLO detector finds all product bounding boxes (nc=1)
Stage 2: timm classifier identifies the product category (nc=356)

Weight files expected in same directory:
  - detector.pt    — YOLO class-agnostic detector (nc=1)
  - classifier.pt  — timm classifier state_dict
"""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

# Fix PyTorch 2.6 / ultralytics 8.1.0 compatibility
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

from ultralytics import YOLO
import timm


def load_classifier(model_path, device):
    """Load the timm classifier from a state_dict checkpoint."""
    checkpoint = torch.load(str(model_path), map_location=device)
    model_name = checkpoint["model_name"]
    num_classes = checkpoint["num_classes"]

    model = timm.create_model(model_name, pretrained=False,
                              num_classes=num_classes)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()
    return model, num_classes


def classify_crops(classifier, crops, device):
    """Classify a batch of cropped product images."""
    if not crops:
        return []

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Process in batches
    batch_size = 32
    all_preds = []

    for i in range(0, len(crops), batch_size):
        batch_crops = crops[i:i+batch_size]
        batch_tensors = torch.stack([transform(c) for c in batch_crops])
        batch_tensors = batch_tensors.to(device)

        with torch.no_grad():
            outputs = classifier(batch_tensors)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().tolist())

    return all_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_dir = Path(__file__).parent

    # Load models
    detector = YOLO(str(base_dir / "detector.pt"))
    classifier, num_classes = load_classifier(
        base_dir / "classifier.pt", device)

    predictions = []
    input_dir = Path(args.input)

    for img_path in sorted(input_dir.iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue

        image_id = int(img_path.stem.split("_")[-1])

        # Stage 1: Detect all products (class-agnostic)
        results = detector(
            str(img_path),
            device=device,
            verbose=False,
            imgsz=1280,
            conf=0.01,
            iou=0.5,
            augment=True,
            max_det=500,
        )

        # Collect detected boxes
        boxes = []
        scores = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for i in range(len(r.boxes)):
                x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
                boxes.append([x1, y1, x2, y2])
                scores.append(float(r.boxes.conf[i].item()))

        if not boxes:
            continue

        # Stage 2: Crop and classify each detection
        img = Image.open(img_path).convert("RGB")
        crops = []
        for x1, y1, x2, y2 in boxes:
            # Crop with slight padding
            w, h = x2 - x1, y2 - y1
            pad_x = w * 0.05
            pad_y = h * 0.05
            cx1 = max(0, int(x1 - pad_x))
            cy1 = max(0, int(y1 - pad_y))
            cx2 = min(img.width, int(x2 + pad_x))
            cy2 = min(img.height, int(y2 + pad_y))
            crop = img.crop((cx1, cy1, cx2, cy2))
            crops.append(crop)

        # Classify all crops at once
        category_ids = classify_crops(classifier, crops, device)

        # Build predictions
        for (x1, y1, x2, y2), score, cat_id in zip(boxes, scores, category_ids):
            predictions.append({
                "image_id": image_id,
                "category_id": cat_id,
                "bbox": [
                    round(x1, 1),
                    round(y1, 1),
                    round(x2 - x1, 1),
                    round(y2 - y1, 1),
                ],
                "score": round(score, 3),
            })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(predictions, f)

    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
