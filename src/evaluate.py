"""Evaluate the selected M3 checkpoint on a local YOLO dataset."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--set", choices=("real", "challenge"), required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for path in (args.weights, args.data):
        if not path.is_file():
            parser.error(f"Required local file is missing: {path}")

    from ultralytics import YOLO

    challenge = args.set == "challenge"
    model = YOLO(str(args.weights.resolve()))
    if model.names.get(1) != "foreign_object":
        parser.error("Expected checkpoint class 1 to be foreign_object.")

    metrics = model.val(
        data=str(args.data.resolve()),
        split="test",
        imgsz=960,
        batch=1,
        classes=[1] if challenge else None,
        conf=0.001,
        iou=0.7,
        augment=False,
        device=args.device,
        workers=0,
        plots=True,
        project=str(Path("runs").resolve()),
        name=f"m3_960_{args.set}",
        exist_ok=False,
    )
    class_ids = list(metrics.box.ap_class_index)
    if 1 not in class_ids:
        parser.exit(1, "The evaluation did not return metrics for foreign_object.\n")

    precision, recall, ap50, ap5095 = metrics.box.class_result(class_ids.index(1))
    print(json.dumps({
        "evaluation_set": args.set,
        "overall_map50_pct": None if challenge else float(metrics.box.map50) * 100,
        "fo_ap50_pct": float(ap50) * 100,
        "fo_precision_pct": float(precision) * 100,
        "fo_recall_pct": float(recall) * 100,
        "fo_ap50_95_pct": float(ap5095) * 100,
    }, indent=2))


if __name__ == "__main__":
    main()
