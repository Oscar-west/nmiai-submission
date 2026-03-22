"""Train a product classifier using timm (EfficientNet-B3).

Uses cropped shelf annotations + product reference images.
Output: a classifier that maps product crops → category_id (0-355).

Compatible with sandbox timm==0.9.12.
"""
import argparse
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from PIL import Image
import timm
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
CROPS_DIR = BASE_DIR / "datasets" / "nmiai_crops" / "train"


class ProductCropDataset(Dataset):
    """Dataset of cropped product images organized by category_id."""

    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform

        root = Path(root_dir)
        for cat_dir in sorted(root.iterdir()):
            if not cat_dir.is_dir():
                continue
            cat_id = int(cat_dir.name)
            for img_path in sorted(cat_dir.glob("*.jpg")):
                self.samples.append((str(img_path), cat_id))

        # Build class list
        self.classes = sorted(set(cat_id for _, cat_id in self.samples))
        self.num_classes = max(self.classes) + 1  # 0-355 = 356 classes
        print(f"Dataset: {len(self.samples)} images, "
              f"{len(self.classes)} classes (nc={self.num_classes})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, cat_id = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, cat_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="efficientnet_b3",
                        help="timm model name (must be in timm 0.9.12)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--name", default="classifier_v1")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Data transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(args.imgsz, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Load dataset
    dataset = ProductCropDataset(CROPS_DIR, transform=train_transform)

    # Split into train/val (90/10)
    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch,
                            shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Create model
    model = timm.create_model(args.model, pretrained=True,
                              num_classes=dataset.num_classes)
    model = model.to(device)
    print(f"Model: {args.model}, params: {sum(p.numel() for p in model.parameters()):,}")

    # Training setup
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Output directory
    save_dir = BASE_DIR / "runs" / "classify" / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        epoch_start = time.time()

        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [train]",
                    leave=False, dynamic_ncols=True)
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(labels).sum().item()
            train_total += images.size(0)

            pbar.set_postfix(loss=f"{train_loss/train_total:.4f}",
                             acc=f"{train_correct/train_total:.4f}")

        scheduler.step()

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [val]",
                                       leave=False, dynamic_ncols=True):
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total += images.size(0)

        elapsed = time.time() - epoch_start
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total if val_total > 0 else 0
        lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {train_loss/train_total:.4f} | "
              f"Train Acc: {train_acc:.4f} | "
              f"Val Acc: {val_acc:.4f} | "
              f"LR: {lr:.6f} | "
              f"Time: {elapsed:.1f}s")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = save_dir / "best_classifier.pt"
            torch.save({
                "model_name": args.model,
                "num_classes": dataset.num_classes,
                "state_dict": model.state_dict(),
                "val_acc": val_acc,
                "epoch": epoch + 1,
            }, save_path)
            print(f"  Saved best model (val_acc={val_acc:.4f})")

    # Save final model info
    info = {
        "model_name": args.model,
        "num_classes": dataset.num_classes,
        "best_val_acc": best_val_acc,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
    }
    with open(save_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    size_mb = (save_dir / "best_classifier.pt").stat().st_size / 1024 / 1024
    print(f"\nTraining complete!")
    print(f"Best val accuracy: {best_val_acc:.4f}")
    print(f"Model saved: {save_dir / 'best_classifier.pt'} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
