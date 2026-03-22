"""Train YOLOv8 on the NorgesGruppen dataset."""
import argparse
import torch

# Fix PyTorch 2.6 / ultralytics 8.1.0 compatibility
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n.pt", help="Model to start from (yolov8n.pt, yolov8s.pt, etc.)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--name", default="v1_yolov8n")
    parser.add_argument("--amp", action="store_true", help="Enable AMP (default: off to avoid NaN with 356 classes)")
    parser.add_argument("--optimizer", default="SGD", help="Optimizer (SGD, Adam, AdamW)")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--cos_lr", action="store_true", help="Cosine annealing LR (better than linear)")
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup augmentation (try 0.15)")
    parser.add_argument("--copy_paste", type=float, default=0.0, help="Copy-paste augmentation (try 0.15)")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing (try 0.1)")
    parser.add_argument("--cls", type=float, default=0.5, help="Classification loss weight (try 1.0)")
    parser.add_argument("--data", default="datasets/nmiai/data.yaml", help="Path to data.yaml")
    args = parser.parse_args()

    data_yaml = args.data
    model = YOLO(args.model)

    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=4,
        patience=args.patience,
        save=True,
        project="runs/detect",
        name=args.name,
        exist_ok=True,
        amp=args.amp,         # AMP off by default: FP16 causes NaN with 356 classes
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=0.01,             # final lr = lr0 * lrf
        warmup_epochs=3.0,
        cos_lr=args.cos_lr,
        # Augmentation tuned for shelf images
        mosaic=1.0,
        flipud=0.0,           # shelves are always upright
        fliplr=0.5,
        degrees=5.0,          # slight rotation
        translate=0.1,
        scale=0.5,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        # Classification
        label_smoothing=args.label_smoothing,
        cls=args.cls,
    )

    print(f"\nTraining complete. Best weights: runs/detect/{args.name}/weights/best.pt")
    print(f"Results: {results}")


if __name__ == "__main__":
    main()
