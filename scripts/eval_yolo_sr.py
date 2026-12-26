import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Danh gia YOLO11s tren anh SR va xuat CSV/JSON"
    )
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument(
        "--out_dir", type=str, default=r"outputs\esrpcb\sft_canny_x4"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    results = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(out_dir.resolve()),
        name=f"yolo_{args.split}",
        exist_ok=True,
    )

    box = results.box
    summary = {
        "weights": args.weights,
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "precision": round(float(box.mp), 5),
        "recall": round(float(box.mr), 5),
        "mAP50": round(float(box.map50), 5),
        "mAP50_95": round(float(box.map), 5),
    }

    sum_json = out_dir / f"yolo_{args.split}_summary.json"
    sum_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    sum_csv = out_dir / f"yolo_{args.split}_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    names = getattr(results, "names", {})
    rows: List[Dict[str, object]] = []
    if hasattr(box, "ap_class_index") and hasattr(box, "ap50"):
        for idx, cls_id in enumerate(box.ap_class_index):
            cls_name = names.get(int(cls_id), str(int(cls_id)))
            rows.append(
                {
                    "class_id": int(cls_id),
                    "class_name": cls_name,
                    "precision": round(float(box.p[idx]), 5),
                    "recall": round(float(box.r[idx]), 5),
                    "mAP50": round(float(box.ap50[idx]), 5),
                    "mAP50_95": round(float(box.ap[idx]), 5),
                }
            )
    if rows:
        cls_csv = out_dir / f"yolo_{args.split}_per_class.csv"
        with cls_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"\n=== Ket qua YOLO ({args.split}) ===")
    print(f"Precision : {summary['precision']:.4f}")
    print(f"Recall    : {summary['recall']:.4f}")
    print(f"mAP@0.5   : {summary['mAP50']:.4f}")
    print(f"mAP@50-95 : {summary['mAP50_95']:.4f}")
    print(f"Da luu    : {sum_json}")


if __name__ == "__main__":
    main()