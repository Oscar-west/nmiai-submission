"""Convert timm classifier .pt to ONNX format for sandbox compatibility.

The sandbox has timm 0.9.12, but Kaggle trained with timm 1.0.25.
Layer names may differ. ONNX export avoids this problem entirely.

Usage: python scripts/convert_classifier_to_onnx.py --input best_classifier.pt --output classifier.onnx
"""
import argparse
import torch
import timm
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to best_classifier.pt")
    parser.add_argument("--output", default="classifier.onnx", help="Output ONNX path")
    parser.add_argument("--imgsz", type=int, default=224, help="Input image size")
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.input}")
    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)

    model_name = checkpoint["model_name"]
    num_classes = checkpoint["num_classes"]
    val_acc = checkpoint.get("val_acc", "unknown")
    print(f"Model: {model_name}, classes: {num_classes}, val_acc: {val_acc}")

    # Create model and load weights
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # Export to ONNX
    imgsz = args.imgsz
    print(f"Using input size: {imgsz}x{imgsz}")
    dummy_input = torch.randn(1, 3, imgsz, imgsz)
    torch.onnx.export(
        model,
        dummy_input,
        args.output,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )

    size_mb = Path(args.output).stat().st_size / 1024 / 1024
    print(f"Exported: {args.output} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
