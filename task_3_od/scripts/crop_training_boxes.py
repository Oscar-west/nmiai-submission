"""Crop annotated bounding boxes from training images for classifier training.

Creates a classification dataset from:
1. Cropped shelf annotations (~22,700 crops with category labels)
2. Product reference images (~1,600 images with barcode→category mapping)

Output: datasets/nmiai_crops/{category_id}/{crop_NNN.jpg}
"""
import json
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
COCO_DIR = BASE_DIR / "NM_NGD_coco_dataset" / "train"
ANNOTATIONS_FILE = COCO_DIR / "annotations.json"
IMAGES_DIR = COCO_DIR / "images"
PRODUCT_IMAGES_DIR = BASE_DIR / "NM_NGD_product_images"
OUTPUT_DIR = BASE_DIR / "datasets" / "nmiai_crops"

# Minimum crop size in pixels (skip tiny annotations)
MIN_CROP_SIZE = 10
# Resize all crops to this size for classifier
CROP_SIZE = 224


def crop_shelf_annotations():
    """Extract crops from shelf images using COCO annotations."""
    print("=== Cropping shelf annotations ===")
    with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    categories = {c["id"]: c for c in coco["categories"]}

    # Build product_code → category_id mapping
    code_to_cat = {}
    for ann in coco["annotations"]:
        if "product_code" in ann:
            code_to_cat[ann["product_code"]] = ann["category_id"]

    # Save mapping for later use
    mapping_file = OUTPUT_DIR / "product_code_to_category.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(mapping_file, "w") as f:
        json.dump(code_to_cat, f, indent=2)
    print(f"Saved {len(code_to_cat)} product_code to category mappings")

    stats = {"total": 0, "skipped_small": 0, "skipped_missing": 0}
    crops_per_class = {}

    for ann in coco["annotations"]:
        img_info = images.get(ann["image_id"])
        if img_info is None:
            continue

        cat_id = ann["category_id"]
        x, y, w, h = ann["bbox"]

        # Skip tiny crops
        if w < MIN_CROP_SIZE or h < MIN_CROP_SIZE:
            stats["skipped_small"] += 1
            continue

        # Load image
        img_path = IMAGES_DIR / img_info["file_name"]
        if not img_path.exists():
            stats["skipped_missing"] += 1
            continue

        # Create output dir for this category
        cat_dir = OUTPUT_DIR / "train" / str(cat_id)
        cat_dir.mkdir(parents=True, exist_ok=True)

        # Crop with slight padding (5% on each side)
        img = Image.open(img_path)
        img_w, img_h = img.size
        pad_x = w * 0.05
        pad_y = h * 0.05
        x1 = max(0, int(x - pad_x))
        y1 = max(0, int(y - pad_y))
        x2 = min(img_w, int(x + w + pad_x))
        y2 = min(img_h, int(y + h + pad_y))

        crop = img.crop((x1, y1, x2, y2))
        crop = crop.resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)

        # Save crop
        crop_idx = crops_per_class.get(cat_id, 0)
        crop_path = cat_dir / f"shelf_{crop_idx:05d}.jpg"
        crop.save(crop_path, quality=90)
        crops_per_class[cat_id] = crop_idx + 1
        stats["total"] += 1

        if stats["total"] % 5000 == 0:
            print(f"  Cropped {stats['total']} boxes...")

    print(f"Shelf crops: {stats['total']} total, "
          f"{stats['skipped_small']} skipped (too small), "
          f"{stats['skipped_missing']} skipped (missing image)")
    print(f"Categories with crops: {len(crops_per_class)}")
    return code_to_cat


def add_reference_images(code_to_cat):
    """Add product reference images to the classification dataset.

    Matches products to categories by name (from metadata + annotations).
    """
    print("\n=== Adding product reference images ===")

    if not PRODUCT_IMAGES_DIR.exists():
        print("WARNING: Product images directory not found, skipping")
        return

    # Load annotations to build name->category_id mapping
    with open(ANNOTATIONS_FILE, "r", encoding="utf-8") as f:
        coco = json.load(f)
    cat_name_to_id = {}
    for c in coco["categories"]:
        cat_name_to_id[c["name"].strip().upper()] = c["id"]

    # Load product metadata
    metadata_file = PRODUCT_IMAGES_DIR / "metadata.json"
    if not metadata_file.exists():
        print("WARNING: metadata.json not found, skipping")
        return

    with open(metadata_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Build product_code -> category_id mapping via name matching
    code_to_cat_by_name = {}
    for p in metadata.get("products", []):
        name = p["product_name"].strip().upper()
        code = p["product_code"]
        if name in cat_name_to_id:
            code_to_cat_by_name[code] = cat_name_to_id[name]

    print(f"Metadata: {len(metadata.get('products', []))} products, "
          f"{len(code_to_cat_by_name)} matched by name")

    added = 0
    skipped_no_mapping = 0

    for product_dir in sorted(PRODUCT_IMAGES_DIR.iterdir()):
        if not product_dir.is_dir():
            continue

        product_code = product_dir.name
        cat_id = code_to_cat_by_name.get(product_code)

        if cat_id is None:
            skipped_no_mapping += 1
            continue

        cat_dir = OUTPUT_DIR / "train" / str(cat_id)
        cat_dir.mkdir(parents=True, exist_ok=True)

        existing = len(list(cat_dir.glob("ref_*.jpg")))

        for img_file in sorted(product_dir.glob("*.jpg")):
            img = Image.open(img_file).convert("RGB")
            img = img.resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)

            ref_path = cat_dir / f"ref_{existing:03d}.jpg"
            img.save(ref_path, quality=90)
            existing += 1
            added += 1

    print(f"Reference images added: {added}")
    print(f"Skipped (no category mapping): {skipped_no_mapping} product codes")


def print_stats():
    """Print dataset statistics."""
    print("\n=== Dataset Statistics ===")
    train_dir = OUTPUT_DIR / "train"
    if not train_dir.exists():
        return

    total_images = 0
    class_counts = []
    for cat_dir in sorted(train_dir.iterdir(), key=lambda p: int(p.name)):
        if cat_dir.is_dir():
            count = len(list(cat_dir.glob("*.jpg")))
            class_counts.append((int(cat_dir.name), count))
            total_images += count

    print(f"Total images: {total_images}")
    print(f"Total classes: {len(class_counts)}")
    if class_counts:
        counts = [c for _, c in class_counts]
        print(f"Images per class: min={min(counts)}, max={max(counts)}, "
              f"avg={sum(counts)/len(counts):.1f}")
        # Show classes with fewest examples
        sorted_counts = sorted(class_counts, key=lambda x: x[1])
        print(f"Smallest classes: {sorted_counts[:5]}")
        print(f"Largest classes: {sorted_counts[-5:]}")


if __name__ == "__main__":
    code_to_cat = crop_shelf_annotations()
    add_reference_images(code_to_cat)
    print_stats()
