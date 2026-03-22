"""Convert COCO annotations to single-class (class-agnostic detection).

Merges all 356 product categories into a single 'product' class (ID 0).
This gives the detector 22,700+ examples of ONE class, making it
extremely accurate at localization.
"""
import json
import random
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
COCO_DIR = BASE_DIR / "NM_NGD_coco_dataset" / "train"
ANNOTATIONS_FILE = COCO_DIR / "annotations.json"
IMAGES_DIR = COCO_DIR / "images"
OUTPUT_DIR = BASE_DIR / "datasets" / "nmiai_single_class"

VAL_RATIO = 0.2
RANDOM_SEED = 42


def convert():
    print(f"Reading annotations from {ANNOTATIONS_FILE}")
    with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    print(f"Found {len(images)} images, {len(coco['annotations'])} annotations")

    # Group annotations by image_id
    ann_by_image = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        ann_by_image.setdefault(img_id, []).append(ann)

    # Train/val split (same seed as multi-class for consistency)
    image_ids = sorted(images.keys())
    random.seed(RANDOM_SEED)
    random.shuffle(image_ids)
    val_count = max(1, int(len(image_ids) * VAL_RATIO))
    val_ids = set(image_ids[:val_count])
    train_ids = set(image_ids[val_count:])
    print(f"Split: {len(train_ids)} train, {len(val_ids)} val")

    # Create output directories
    for split in ["train", "val"]:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Convert — all categories become class 0
    stats = {"train": 0, "val": 0, "train_anns": 0, "val_anns": 0}
    for img_id in sorted(images.keys()):
        img_info = images[img_id]
        img_w = img_info["width"]
        img_h = img_info["height"]
        file_name = img_info["file_name"]

        split = "val" if img_id in val_ids else "train"

        src_img = IMAGES_DIR / file_name
        if not src_img.exists():
            for ext in [".jpg", ".jpeg", ".png"]:
                alt = IMAGES_DIR / (Path(file_name).stem + ext)
                if alt.exists():
                    src_img = alt
                    break
            if not src_img.exists():
                continue

        # Copy image
        dst_img = OUTPUT_DIR / "images" / split / src_img.name
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        # Create YOLO label file — ALL annotations get class 0
        label_name = Path(src_img.name).stem + ".txt"
        dst_label = OUTPUT_DIR / "labels" / split / label_name

        annotations = ann_by_image.get(img_id, [])
        lines = []
        for ann in annotations:
            x, y, w, h = ann["bbox"]
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            w_norm = w / img_w
            h_norm = h / img_h

            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            w_norm = max(0, min(1, w_norm))
            h_norm = max(0, min(1, h_norm))

            # Class 0 for ALL products (single-class detection)
            lines.append(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

        with open(dst_label, "w") as f:
            f.write("\n".join(lines))

        stats[split] += 1
        stats[f"{split}_anns"] += len(lines)

    print(f"Converted: {stats['train']} train ({stats['train_anns']} anns), "
          f"{stats['val']} val ({stats['val_anns']} anns)")

    # Generate data.yaml
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {OUTPUT_DIR.as_posix()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("nc: 1\n")
        f.write("names:\n")
        f.write("  0: 'product'\n")

    print(f"Wrote data.yaml to {yaml_path}")
    print("Done! Use this dataset to train a class-agnostic detector.")


if __name__ == "__main__":
    convert()
