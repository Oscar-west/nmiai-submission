"""Evaluate predictions using the competition metric.

Score = 0.7 * detection_mAP@0.5 + 0.3 * classification_mAP@0.5

detection_mAP: All predictions treated as single class (IoU >= 0.5)
classification_mAP: IoU >= 0.5 AND correct category_id
"""
import argparse
import json
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import copy


def evaluate(annotations_file: str, predictions_file: str, val_image_ids: list = None):
    """Compute competition score from predictions.

    Args:
        annotations_file: Path to COCO annotations.json
        predictions_file: Path to predictions.json (competition format)
        val_image_ids: Optional list of image IDs to evaluate on (None = all)
    """
    # Load ground truth
    coco_gt = COCO(annotations_file)

    # Load predictions
    with open(predictions_file) as f:
        predictions = json.load(f)

    if not predictions:
        print("No predictions found!")
        return 0.0

    # Filter to val images if specified
    if val_image_ids:
        val_set = set(val_image_ids)
        predictions = [p for p in predictions if p["image_id"] in val_set]
        print(f"Filtered to {len(predictions)} predictions on {len(val_set)} val images")

    # --- Classification mAP (category must match) ---
    print("\n=== Classification mAP@0.5 ===")
    coco_dt_cls = coco_gt.loadRes(predictions)
    eval_cls = COCOeval(coco_gt, coco_dt_cls, "bbox")
    eval_cls.params.iouThrs = [0.5]
    if val_image_ids:
        eval_cls.params.imgIds = val_image_ids
    eval_cls.evaluate()
    eval_cls.accumulate()
    eval_cls.summarize()
    classification_map = eval_cls.stats[0]  # mAP@0.5

    # --- Detection mAP (category-agnostic) ---
    print("\n=== Detection mAP@0.5 (category-agnostic) ===")
    # Create category-agnostic versions: set all category_ids to 0
    gt_agnostic = copy.deepcopy(coco_gt.dataset)
    # Set all GT annotations to category 0
    for ann in gt_agnostic["annotations"]:
        ann["category_id"] = 0
    # Set categories to just one
    gt_agnostic["categories"] = [{"id": 0, "name": "product", "supercategory": "product"}]

    # Write temp GT and reload
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(gt_agnostic, f)
        temp_gt_path = f.name

    coco_gt_det = COCO(temp_gt_path)

    # Agnostic predictions
    preds_agnostic = []
    for p in predictions:
        p_copy = dict(p)
        p_copy["category_id"] = 0
        preds_agnostic.append(p_copy)

    coco_dt_det = coco_gt_det.loadRes(preds_agnostic)
    eval_det = COCOeval(coco_gt_det, coco_dt_det, "bbox")
    eval_det.params.iouThrs = [0.5]
    if val_image_ids:
        eval_det.params.imgIds = val_image_ids
    eval_det.evaluate()
    eval_det.accumulate()
    eval_det.summarize()
    detection_map = eval_det.stats[0]  # mAP@0.5

    # Clean up temp file
    Path(temp_gt_path).unlink(missing_ok=True)

    # Combined score
    score = 0.7 * detection_map + 0.3 * classification_map
    print(f"\n{'='*50}")
    print(f"Detection mAP@0.5:       {detection_map:.4f} (weight: 0.7)")
    print(f"Classification mAP@0.5:  {classification_map:.4f} (weight: 0.3)")
    print(f"Combined Score:          {score:.4f}")
    print(f"{'='*50}")

    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True, help="Path to COCO annotations.json")
    parser.add_argument("--predictions", required=True, help="Path to predictions.json")
    parser.add_argument("--val-images", default=None, help="Path to file listing val image IDs (one per line)")
    args = parser.parse_args()

    val_ids = None
    if args.val_images:
        with open(args.val_images) as f:
            val_ids = [int(line.strip()) for line in f if line.strip()]

    evaluate(args.annotations, args.predictions, val_ids)


if __name__ == "__main__":
    main()
