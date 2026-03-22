"""Convert COCO-format annotations to YOLO format for ultralytics training."""
import json
import random
import shutil
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
COCO_DIR = BASE_DIR / "NM_NGD_coco_dataset" / "train"
ANNOTATIONS_FILE = COCO_DIR / "annotations.json"
IMAGES_DIR = COCO_DIR / "images"
OUTPUT_DIR = BASE_DIR / "datasets" / "nmiai"

VAL_RATIO = 0.2
RANDOM_SEED = 42


def convert():
    print(f"Reading annotations from {ANNOTATIONS_FILE}")
    with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Build image info lookup
    images = {img["id"]: img for img in coco["images"]}
    categories = coco["categories"]
    num_classes = len(categories)
    print(f"Found {len(images)} images, {len(coco['annotations'])} annotations, {num_classes} categories")

    # Verify category IDs are contiguous 0..N-1
    cat_ids = sorted(c["id"] for c in categories)
    assert cat_ids == list(range(num_classes)), f"Category IDs are not contiguous 0..{num_classes-1}"

    # Group annotations by image_id
    ann_by_image = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        ann_by_image.setdefault(img_id, []).append(ann)

    # Train/val split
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

    # Convert and copy
    stats = {"train": 0, "val": 0, "skipped": 0}
    for img_id in sorted(images.keys()):
        img_info = images[img_id]
        img_w = img_info["width"]
        img_h = img_info["height"]
        file_name = img_info["file_name"]

        split = "val" if img_id in val_ids else "train"

        # Find the image file (could be .jpg or .jpeg)
        src_img = IMAGES_DIR / file_name
        if not src_img.exists():
            # Try alternate extensions
            for ext in [".jpg", ".jpeg", ".png"]:
                alt = IMAGES_DIR / (Path(file_name).stem + ext)
                if alt.exists():
                    src_img = alt
                    break
            if not src_img.exists():
                print(f"  WARNING: Image not found: {file_name}")
                stats["skipped"] += 1
                continue

        # Copy image
        dst_img = OUTPUT_DIR / "images" / split / src_img.name
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        # Create YOLO label file
        label_name = Path(src_img.name).stem + ".txt"
        dst_label = OUTPUT_DIR / "labels" / split / label_name

        annotations = ann_by_image.get(img_id, [])
        lines = []
        for ann in annotations:
            cat_id = ann["category_id"]
            x, y, w, h = ann["bbox"]  # COCO: [x, y, width, height] in pixels

            # Convert to YOLO: [x_center, y_center, width, height] normalized
            x_center = (x + w / 2) / img_w
            y_center = (y + h / 2) / img_h
            w_norm = w / img_w
            h_norm = h / img_h

            # Clamp to [0, 1]
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            w_norm = max(0, min(1, w_norm))
            h_norm = max(0, min(1, h_norm))

            lines.append(f"{cat_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

        with open(dst_label, "w") as f:
            f.write("\n".join(lines))

        stats[split] += 1

    print(f"Converted: {stats['train']} train, {stats['val']} val, {stats['skipped']} skipped")

    # Generate data.yaml
    cat_names = {c["id"]: c["name"] for c in categories}
    names_dict = {i: cat_names[i] for i in range(num_classes)}

    # Write as valid YAML manually (no yaml module needed)
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {OUTPUT_DIR.as_posix()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {num_classes}\n")
        f.write("names:\n")
        for i in range(num_classes):
            # Escape single quotes in names
            name = names_dict[i].replace("'", "''")
            f.write(f"  {i}: '{name}'\n")

    print(f"Wrote data.yaml to {yaml_path}")
    print("Done!")


def validate():
    """Validate the converted dataset."""
    print("\n--- Validation ---")
    for split in ["train", "val"]:
        img_dir = OUTPUT_DIR / "images" / split
        lbl_dir = OUTPUT_DIR / "labels" / split

        images = sorted(img_dir.glob("*.*"))
        labels = sorted(lbl_dir.glob("*.txt"))
        print(f"{split}: {len(images)} images, {len(labels)} labels")

        # Check each label file
        total_anns = 0
        for lbl_file in labels:
            with open(lbl_file) as f:
                for line_num, line in enumerate(f, 1):
                    parts = line.strip().split()
                    if len(parts) != 5:
                        print(f"  ERROR: {lbl_file.name}:{line_num} has {len(parts)} fields (expected 5)")
                        continue
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                    if cls_id < 0 or cls_id > 355:
                        print(f"  ERROR: {lbl_file.name}:{line_num} class_id={cls_id} out of range")
                    for c in coords:
                        if c < 0 or c > 1:
                            print(f"  WARNING: {lbl_file.name}:{line_num} coord {c} out of [0,1]")
                    total_anns += 1
        print(f"  Total annotations: {total_anns}")

        # Check images have corresponding labels
        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels}
        missing_labels = img_stems - lbl_stems
        if missing_labels:
            print(f"  WARNING: {len(missing_labels)} images without labels")

    print("Validation complete.")


if __name__ == "__main__":
    convert()
    validate()
