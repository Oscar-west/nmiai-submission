# NM i AI: Grocery Object Detection

Detect and classify grocery products on store shelves. See @CONTEXT.md for full competition rules.
Deadline: **Sunday 2026-03-22 at 14:00**. Current best public score: **0.8825**.

## MCP

Always read competition docs via MCP first: `claude mcp add --transport http nmiai https://mcp-docs.ainm.no/mcp`

## Architecture

Two-stage pipeline (detector + classifier):
1. **Detector**: YOLOv8s trained at imgsz=1280 — finds all products (class-agnostic or 356-class)
2. **Classifier**: EfficientNet-B3 (timm) exported to ONNX — identifies product category (0-355)
3. **Inference**: submission/run.py detects → crops with 5% padding → classifies each crop

Score = 0.7 x detection_mAP@0.5 + 0.3 x classification_mAP@0.5

## Key Commands

```bash
conda activate nmiai

# Train detector
python scripts/train.py --model yolov8s.pt --imgsz 1280 --batch 1 --epochs 200 --name v6

# Train classifier
python scripts/train_classifier.py --model efficientnet_b3 --epochs 30 --batch 32

# Convert classifier to ONNX (avoids timm version mismatch in sandbox)
python scripts/convert_classifier_to_onnx.py --input best_classifier.pt --output submission/classifier.onnx

# Evaluate locally
python scripts/evaluate.py --annotations NM_NGD_coco_dataset/train/annotations.json --predictions predictions.json

# Build submission zip (validates run.py at root, weights < 420 MB, max 3 weight files)
python scripts/create_submission.py
```

## Project Layout

```
submission/              # Gets zipped and uploaded
  run.py                 # Two-stage inference entry point
  detector.pt            # YOLO weights (87 MB)
  classifier.onnx        # EfficientNet-B3 ONNX (43 MB)
scripts/                 # Local tooling (not submitted)
datasets/
  nmiai/                 # 356-class YOLO dataset (199 train / 49 val)
  nmiai_single_class/    # Single-class detector dataset (nc=1)
  nmiai_crops/           # Cropped products for classifier training
NM_NGD_coco_dataset/     # Raw COCO training data (248 images, 22,731 annotations)
NM_NGD_product_images/   # 327 products with multi-angle reference photos
EXPERIMENTS.md           # Full training history (v1-v5, lessons learned)
```

## Constraints & Gotchas

- **torch.load patch**: PyTorch 2.6 + ultralytics 8.1.0 requires `weights_only=False` monkey-patch (already in train.py and run.py)
- **AMP causes NaN**: Disable AMP when training with 356 classes. Single-class (nc=1) may be fine
- **timm version**: Sandbox has timm 0.9.12. If training with newer timm, export to ONNX
- **Security restrictions**: No `os`, `sys`, `subprocess`, `pickle`, `yaml` imports in run.py. Use `pathlib` and `json`
- **Sandbox limits**: L4 GPU, 8 GB RAM, 300s timeout, 420 MB zip, max 3 weight files, max 10 .py files
- **Local GPU**: GTX 1650 Ti (4 GB) — batch=1 at 1280px. Use Colab/Kaggle for larger models
- **Category IDs**: 0-355 in annotations.json (nc=356). CONTEXT.md mentions ID 356 but it's not in annotations
- **Submission zip**: Always verify run.py is at root, not nested in a subfolder

## Before You Act

- **Before training**: Confirm model size, dataset, and hyperparams with user (GPU time is limited)
- **Before submitting**: Confirm with user (3 submissions/day limit, deadline imminent)
- **Before changing run.py**: Check security restrictions list — test locally first
- **Before large refactors**: Ask user — competition ends soon, stability over perfection
