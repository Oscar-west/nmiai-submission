"""Test different conf/iou thresholds and evaluate locally."""
import argparse
import json
import copy
import tempfile
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

from ultralytics import YOLO


def run_inference(detector, classifier_session, input_name, input_dir, conf, iou, augment):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    predictions = []

    for img_path in sorted(Path(input_dir).iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        image_id = int(img_path.stem.split("_")[-1])

        results = detector(
            str(img_path), device=device, verbose=False,
            imgsz=1280, conf=conf, iou=iou, augment=augment, max_det=500,
        )

        boxes, det_scores = [], []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for i in range(len(r.boxes)):
                x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
                boxes.append([x1, y1, x2, y2])
                det_scores.append(float(r.boxes.conf[i].item()))

        if not boxes:
            continue

        # Classify
        img = Image.open(img_path).convert("RGB")
        crops = []
        for x1, y1, x2, y2 in boxes:
            w, h = x2 - x1, y2 - y1
            pad_x, pad_y = w * 0.05, h * 0.05
            cx1 = max(0, int(x1 - pad_x))
            cy1 = max(0, int(y1 - pad_y))
            cx2 = min(img.width, int(x2 + pad_x))
            cy2 = min(img.height, int(y2 + pad_y))
            crops.append(img.crop((cx1, cy1, cx2, cy2)))

        all_preds = []
        for ci in range(0, len(crops), 32):
            batch_crops = crops[ci:ci+32]
            batch_arrays = []
            for crop in batch_crops:
                c = crop.resize((224, 224), Image.BILINEAR)
                arr = np.array(c, dtype=np.float32) / 255.0
                arr = (arr - mean) / std
                arr = np.transpose(arr, (2, 0, 1))
                batch_arrays.append(arr)
            batch = np.stack(batch_arrays).astype(np.float32)
            outputs = classifier_session.run(None, {input_name: batch})
            all_preds.extend(np.argmax(outputs[0], axis=1).tolist())

        for (x1, y1, x2, y2), score, cat_id in zip(boxes, det_scores, all_preds):
            predictions.append({
                "image_id": image_id,
                "category_id": cat_id,
                "bbox": [round(x1, 1), round(y1, 1), round(x2-x1, 1), round(y2-y1, 1)],
                "score": round(score, 3),
            })

    return predictions


def evaluate_preds(annotations_file, predictions, val_image_ids):
    coco_gt = COCO(annotations_file)

    if not predictions:
        return 0.0, 0.0, 0.0

    preds_filtered = [p for p in predictions if p["image_id"] in set(val_image_ids)]

    # Classification mAP
    coco_dt_cls = coco_gt.loadRes(preds_filtered)
    eval_cls = COCOeval(coco_gt, coco_dt_cls, "bbox")
    eval_cls.params.iouThrs = np.array([0.5])
    eval_cls.params.imgIds = val_image_ids
    eval_cls.evaluate()
    eval_cls.accumulate()
    eval_cls.summarize()
    cls_map = eval_cls.stats[0]

    # Detection mAP (agnostic)
    gt_agnostic = copy.deepcopy(coco_gt.dataset)
    for ann in gt_agnostic["annotations"]:
        ann["category_id"] = 0
    gt_agnostic["categories"] = [{"id": 0, "name": "product", "supercategory": "product"}]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(gt_agnostic, f)
        temp_path = f.name
    coco_gt_det = COCO(temp_path)
    preds_agnostic = [dict(p, category_id=0) for p in preds_filtered]
    coco_dt_det = coco_gt_det.loadRes(preds_agnostic)
    eval_det = COCOeval(coco_gt_det, coco_dt_det, "bbox")
    eval_det.params.iouThrs = np.array([0.5])
    eval_det.params.imgIds = val_image_ids
    eval_det.evaluate()
    eval_det.accumulate()
    eval_det.summarize()
    det_map = eval_det.stats[0]
    Path(temp_path).unlink(missing_ok=True)

    score = 0.7 * det_map + 0.3 * cls_map
    return det_map, cls_map, score


def main():
    base_dir = Path(__file__).parent.parent
    ann_file = str(base_dir / "NM_NGD_coco_dataset" / "train" / "annotations.json")
    input_dir = str(base_dir / "test_val_subset")
    det_path = str(base_dir / "submission" / "detector.onnx")
    clf_path = str(base_dir / "submission" / "classifier.onnx")

    # Get val image IDs from input dir
    val_ids = []
    for p in sorted(Path(input_dir).iterdir()):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            val_ids.append(int(p.stem.split("_")[-1]))

    detector = YOLO(det_path)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(clf_path, providers=providers)
    input_name = session.get_inputs()[0].name

    # Test combinations
    configs = [
        {"conf": 0.01, "iou": 0.5, "augment": True},   # current
        {"conf": 0.01, "iou": 0.4, "augment": True},
        {"conf": 0.01, "iou": 0.3, "augment": True},
        {"conf": 0.005, "iou": 0.5, "augment": True},
        {"conf": 0.005, "iou": 0.4, "augment": True},
        {"conf": 0.02, "iou": 0.5, "augment": True},
        {"conf": 0.02, "iou": 0.4, "augment": True},
        {"conf": 0.01, "iou": 0.5, "augment": False},   # no TTA
    ]

    print(f"\nTesting {len(configs)} configurations on {len(val_ids)} images...\n")
    print(f"{'conf':>6} {'iou':>5} {'aug':>5} | {'det_mAP':>8} {'cls_mAP':>8} {'score':>8}")
    print("-" * 55)

    for cfg in configs:
        preds = run_inference(detector, session, input_name, input_dir,
                              cfg["conf"], cfg["iou"], cfg["augment"])
        det_map, cls_map, score = evaluate_preds(ann_file, preds, val_ids)
        aug_str = "Y" if cfg["augment"] else "N"
        print(f"{cfg['conf']:>6.3f} {cfg['iou']:>5.2f} {aug_str:>5} | {det_map:>8.4f} {cls_map:>8.4f} {score:>8.4f}")


if __name__ == "__main__":
    main()
