# Experiment Log

## 2026-03-19: Initial Setup

### Data Analysis
- 248 shelf images, 22,731 COCO annotations, 356 categories (IDs 0-355, nc=356)
- Note: CONTEXT.md shows category 356 but actual annotations.json only goes to 355
- Images vary widely in size (481x399 to 5712x4284)
- Average ~91 annotations per image

### Environment
- Created conda env `nmiai` with Python 3.11
- Installing: torch==2.6.0+cu124, torchvision==0.21.0+cu124, ultralytics==8.1.0
- Local GPU: GTX 1650 Ti (4 GB VRAM)

### Data Conversion
- Converted COCO to YOLO format: 199 train / 49 val images (80/20 split, seed=42)
- 18,420 train annotations, 4,311 val annotations
- Output: datasets/nmiai/ with data.yaml

### Scripts Created
- scripts/convert_coco_to_yolo.py - COCO to YOLO format
- scripts/train.py - Training launcher
- scripts/evaluate.py - Competition metric evaluation
- scripts/create_submission.py - Zip packager
- submission/run.py - Inference script (security-compliant)

### Training v1: YOLOv8n + AdamW (auto) — FAILED
- AdamW auto-selected lr=2.8e-05 — way too low
- AMP caused NaN losses with 356 classes — disabled AMP
- Result: mAP50 = 0.005 (essentially random)
- Fix: torch.load patch needed for PyTorch 2.6 + ultralytics 8.1.0 compatibility

### Training v2: YOLOv8n + SGD lr=0.01 — BASELINE
- SGD optimizer, lr=0.01, batch=4, imgsz=640, 150 epochs, patience=30
- AMP disabled (FP32 only)
- Best val mAP50 = 0.363, P=0.398, R=0.333
- Model: runs/detect/v2_yolov8n_sgd/weights/best.pt (27.8 MB)
- Submission: submission.zip (24.4 MB) — run.py + best.pt at root
- run.py uses conf=0.01 to maximize mAP precision-recall curve

### Training v3: YOLOv8s + SGD lr=0.01 — IMPROVED
- YOLOv8s (11M params vs nano's 3M), SGD, lr=0.01, batch=2, imgsz=640, 200 epochs
- Ran all 200 epochs (no early stop triggered)
- Best val mAP50 = 0.550, P=0.63, R=0.53
- Model: runs/detect/v3_yolov8s_sgd/weights/best.pt (22.8 MB)
- Submission: submission.zip (20.1 MB) with TTA enabled (augment=True)
- Estimated competition score: ~0.55-0.60

### Training v4: YOLOv8s + SGD lr=0.01 + 1280px — BEST SO FAR
- YOLOv8s, SGD, lr=0.01, batch=1, imgsz=1280, stopped at epoch 142/200
- Resolution jump 640→1280 gave massive improvement
- Best val mAP50 = 0.700, P=0.71, R=0.68
- Model: runs/detect/v4_yolov8s_1280/weights/best.pt (87 MB)
- **Competition public score: 0.8825**

## 2026-03-20: Phase 3 — Push Toward Perfect

### Plan
- Train YOLOv8m/l at 1280px on Google Colab (local GPU too small)
- Ensemble multiple models with WBF (Weighted Boxes Fusion)
- New hyperparams: cos_lr, mixup=0.15, copy_paste=0.15, label_smoothing=0.1, cls=1.0

### Infrastructure
- Created colab_train.ipynb — Colab notebook for YOLOv8m/l training
- Updated scripts/train.py — added cos_lr, mixup, copy_paste, label_smoothing, cls args
- Rewrote submission/run.py — multi-model ensemble with WBF (ensemble_boxes)
  - Auto-detects all best*.pt files in submission dir
  - Weighted Boxes Fusion for merging predictions
  - max_det=500 for dense shelves
- Updated scripts/create_submission.py — validates multi-model weight budget

### Training v5: YOLOv8m + improved hyperparams (Colab)
- YOLOv8m, SGD, lr=0.01, batch=2, imgsz=1280, cos_lr, mixup=0.15, copy_paste=0.15
- Trained 176 epochs on Colab T4 (GPU quota ran out)
- Model: Google Drive nmiai/runs/detect/v5_yolov8m_1280/weights/best.pt (200 MB)
- Submitted as ensemble with v4 (YOLOv8s) via WBF — awaiting score

### Kaggle attempt — FAILED
- P100 GPU incompatible with Kaggle's PyTorch (CUDA capability 6.0 < 7.0 minimum)
- T4 x2 also failed after pip install ultralytics replaced PyTorch
- Kaggle GPU quota exhausted

## 2026-03-21: Two-Stage Pipeline (Gemini-inspired)

### Key insight
- Single-stage YOLO with 356 classes on 248 images → avg 64 examples/class → poor classification
- Two-stage: class-agnostic detector (nc=1, 22,700 examples) + separate classifier (timm)
- Product reference images (327 products, ~1,600 photos) unused until now

### Scripts Created
- scripts/convert_to_single_class.py — merges 356 categories → 1 "product" class
- scripts/crop_training_boxes.py — crops ~22,700 boxes + adds reference images
- scripts/train_classifier.py — trains timm EfficientNet-B3 classifier
- submission/run_twostage.py — two-stage inference (detect → crop → classify)
- colab_train_twostage.ipynb — Colab notebook for both stages

### Data Prepared (locally, no GPU needed)
- datasets/nmiai_single_class/ — single-class YOLO dataset (199 train, 49 val)
- datasets/nmiai_crops/ — cropped products organized by category_id
