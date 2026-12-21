import argparse
from pathlib import Path
import pandas as pd
import torch
from ultralytics import YOLO

CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]


def resolve_best_weights(save_dir: Path) -> Path:
    """Lấy đường dẫn best.pt (dự phòng last.pt nếu chạy thử 1 epoch)."""
    best_pt = Path(save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        return best_pt
    last_pt = Path(save_dir) / "weights" / "last.pt"
    if last_pt.exists():
        return last_pt
    raise FileNotFoundError(f"Không tìm thấy tệp trọng số trong: {save_dir}")


def evaluate_scenario(
    model_path: Path,
    data_yaml: str,
    exp_name: str,
    eval_tag: str,
    project_dir: str,
    device: str,
):
    """Đánh giá mô hình trên tập test và trích xuất toàn bộ chỉ số."""
    model = YOLO(str(model_path))
    metrics = model.val(
        data=data_yaml,
        split="test",
        imgsz=608,
        device=device,
        project=project_dir,
        name=eval_tag,
        exist_ok=True,
        verbose=False,
    )

    row = {
        "Experiment": exp_name,
        "Precision": round(float(metrics.box.mp) * 100, 2),
        "Recall": round(float(metrics.box.mr) * 100, 2),
        "mAP@50": round(float(metrics.box.map50) * 100, 2),
        "mAP@50:95": round(float(metrics.box.map) * 100, 2),
    }

    # Lưu thêm AP@50 từng lớp lỗi để phân tích lỗi khó nhận diện
    ap50_per_class = getattr(metrics.box, "ap50", [])
    for idx, cls_name in enumerate(CLASSES):
        val = float(ap50_per_class[idx]) * 100 if idx < len(ap50_per_class) else 0.0
        row[f"AP50_{cls_name}"] = round(val, 2)

    return row


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá Baseline YOLO")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11s.pt",
        help="Trọng số khởi tạo (vd: yolo11s.pt, yolov8s.pt)",
    )
    parser.add_argument("--epochs", type=int, default=80, help="Số epoch huấn luyện")
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Kích thước batch (giảm xuống 8 nếu tràn VRAM)",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Chạy thử 1 epoch để kiểm tra luồng code",
    )
    args = parser.parse_args()

    device = "0" if torch.cuda.is_available() else "cpu"
    epochs = 1 if args.smoke_test else args.epochs
    project_dir = str(Path("runs/baseline").resolve())

    print(f"Thiết bị thực thi: {device.upper()} | Model: {args.model} | Epochs: {epochs}")
    print(f"Thư mục lưu kết quả: {project_dir}")

    # 1. Huấn luyện mô hình trên tập sạch HR (608x608)
    model_hr = YOLO(args.model)
    model_hr.train(
        data="configs/pcb_hr.yaml",
        epochs=epochs,
        imgsz=608,
        batch=args.batch,
        device=device,
        project=project_dir,
        name="train_hr",
        seed=42,
        exist_ok=True,
    )
    best_hr = resolve_best_weights(model_hr.trainer.save_dir)

    # 2. Huấn luyện mô hình trực tiếp trên tập suy giảm LRLQ (QF=40)
    model_lrlq = YOLO(args.model)
    model_lrlq.train(
        data="configs/pcb_lrlq.yaml",
        epochs=epochs,
        imgsz=608,
        batch=args.batch,
        device=device,
        project=project_dir,
        name="train_lrlq",
        seed=42,
        exist_ok=True,
    )
    best_lrlq = resolve_best_weights(model_lrlq.trainer.save_dir)

    # 3. Đánh giá 4 kịch bản đối chiếu trên tập Test (696 ảnh / 824 nhãn)
    scenarios = [
        (best_hr, "configs/pcb_hr.yaml", "1. HR -> HR (Cận trên)", "eval_hr_on_hr"),
        (best_hr, "configs/pcb_lr.yaml", "2. HR -> LR x4 (Bilinear)", "eval_hr_on_lr"),
        (best_hr, "configs/pcb_lrlq.yaml", "3. HR -> LRLQ QF40 (Bilinear)", "eval_hr_on_lrlq"),
        (best_lrlq, "configs/pcb_lrlq.yaml", "4. LRLQ -> LRLQ (Baseline 1-stage)", "eval_lrlq_on_lrlq"),
    ]

    results = []
    for weights, yaml_cfg, exp_name, tag in scenarios:
        print(f"\nĐang đánh giá: {exp_name} ...")
        results.append(
            evaluate_scenario(weights, yaml_cfg, exp_name, tag, project_dir, device)
        )

    df_res = pd.DataFrame(results)
    out_csv = Path("outputs/baseline_metrics.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_csv, index=False)

    print("\n=== BẢNG KẾT QUẢ BASELINE TRÊN TẬP TEST ===")
    print(
        df_res[["Experiment", "Precision", "Recall", "mAP@50", "mAP@50:95"]].to_string(
            index=False
        )
    )
    print(f"\nĐã lưu chi tiết (kèm AP từng lớp) tại: {out_csv}")


if __name__ == "__main__":
    main()