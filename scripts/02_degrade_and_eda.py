import random
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # Chạy nền không mở cửa sổ GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

# === CẤU HÌNH ===
HR_DIR = Path("data/processed/hr")
LR_DIR = Path("data/processed/lr_x4")
LRLQ_DIR = Path("data/processed/lrlq_qf40")
SANITY_DIR = Path("outputs/sanity_check")
EDA_DIR = Path("outputs/eda")

SCALE = 4
JPEG_QF = 40
BLUR_SIGMA = 1.0
IMG_SIZE = 608
SEED = 42

CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]
COLORS = [
    (0, 255, 0),      # missing_hole - Xanh lá
    (255, 165, 0),    # mouse_bite - Cam
    (0, 0, 255),      # open_circuit - Đỏ
    (255, 0, 255),    # short - Tím
    (0, 255, 255),    # spur - Vàng
    (255, 255, 0),    # spurious_copper - Xanh lơ
]


def generate_degraded_datasets():
    """Tạo tập LR (x4) và LRLQ (Blur + x4 + JPEG QF=40) ghép cặp với HR."""
    for split in ["train", "val", "test"]:
        hr_img_dir = HR_DIR / "images" / split
        hr_lbl_dir = HR_DIR / "labels" / split

        lr_img_dir = LR_DIR / "images" / split
        lr_lbl_dir = LR_DIR / "labels" / split
        lrlq_img_dir = LRLQ_DIR / "images" / split
        lrlq_lbl_dir = LRLQ_DIR / "labels" / split

        for d in [lr_img_dir, lr_lbl_dir, lrlq_img_dir, lrlq_lbl_dir]:
            d.mkdir(parents=True, exist_ok=True)

        img_paths = sorted(hr_img_dir.glob("*.png"))
        for img_path in tqdm(img_paths, desc=f"Degrading {split}"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            lr_w, lr_h = w // SCALE, h // SCALE

            # 1. Tạo ảnh LR x4 (Bicubic downsampling)
            lr_img = cv2.resize(img, (lr_w, lr_h), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(lr_img_dir / f"{img_path.stem}.png"), lr_img)

            # 2. Tạo ảnh LRLQ (Gaussian blur + Bicubic x4 + JPEG QF=40)
            blurred = cv2.GaussianBlur(img, (5, 5), BLUR_SIGMA)
            lrlq_pre = cv2.resize(blurred, (lr_w, lr_h), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(
                str(lrlq_img_dir / f"{img_path.stem}.jpg"),
                lrlq_pre,
                [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QF],
            )

            # 3. Sao chép nhãn YOLO (tọa độ chuẩn hóa [0,1] giữ nguyên theo tỷ lệ)
            lbl_src = hr_lbl_dir / f"{img_path.stem}.txt"
            if lbl_src.exists():
                shutil.copy2(lbl_src, lr_lbl_dir / f"{img_path.stem}.txt")
                shutil.copy2(lbl_src, lrlq_lbl_dir / f"{img_path.stem}.txt")


def draw_yolo_boxes(img: np.ndarray, lbl_path: Path) -> np.ndarray:
    """Vẽ bounding box YOLO lên ảnh để kiểm tra độ khớp nhãn."""
    vis = img.copy()
    h, w = vis.shape[:2]
    if not lbl_path.exists():
        return vis

    for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.split()
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])

        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)

        color = COLORS[cls_id % len(COLORS)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            CLASSES[cls_id],
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


def run_sanity_check(num_samples: int = 12):
    """Xuất ảnh so sánh trực quan HR (có nhãn) | LR x4 | LRLQ QF=40."""
    SANITY_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)

    val_imgs = sorted((HR_DIR / "images" / "val").glob("*.png"))
    samples = random.sample(val_imgs, min(num_samples, len(val_imgs)))

    for idx, hr_path in enumerate(samples, 1):
        stem = hr_path.stem
        hr_img = cv2.imread(str(hr_path))
        lr_img = cv2.imread(str(LR_DIR / "images" / "val" / f"{stem}.png"))
        lrlq_img = cv2.imread(str(LRLQ_DIR / "images" / "val" / f"{stem}.jpg"))
        lbl_path = HR_DIR / "labels" / "val" / f"{stem}.txt"

        h, w = hr_img.shape[:2]
        hr_vis = draw_yolo_boxes(hr_img, lbl_path)
        lr_up = cv2.resize(lr_img, (w, h), interpolation=cv2.INTER_CUBIC)
        lrlq_up = cv2.resize(lrlq_img, (w, h), interpolation=cv2.INTER_CUBIC)

        # Thêm tiêu đề góc trên mỗi khung ảnh
        cv2.putText(hr_vis, "HR (608x608) + GT", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(lr_up, "LR x4 (152->608)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(lrlq_up, f"LRLQ QF={JPEG_QF} (152->608)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        combined = np.hstack([hr_vis, lr_up, lrlq_up])
        cv2.imwrite(str(SANITY_DIR / f"check_{idx:02d}_{stem}.png"), combined)

    print(f"[SANITY CHECK] Đã lưu {len(samples)} ảnh đối chiếu tại: {SANITY_DIR}")


def run_eda():
    """Phân tích phân bố lớp lỗi và kích thước pixel của bounding box."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    for split in ["train", "val", "test"]:
        lbl_dir = HR_DIR / "labels" / split
        for lbl_path in sorted(lbl_dir.glob("*.txt")):
            for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
                parts = line.split()
                cls_id = int(parts[0])
                bw, bh = float(parts[3]), float(parts[4])

                hr_w_px = bw * IMG_SIZE
                hr_h_px = bh * IMG_SIZE
                hr_area = hr_w_px * hr_h_px

                lr_w_px = hr_w_px / SCALE
                lr_h_px = hr_h_px / SCALE
                lr_area = lr_w_px * lr_h_px

                records.append(
                    {
                        "split": split,
                        "class_id": cls_id,
                        "class_name": CLASSES[cls_id],
                        "hr_w": hr_w_px,
                        "hr_h": hr_h_px,
                        "hr_area": hr_area,
                        "lr_w": lr_w_px,
                        "lr_h": lr_h_px,
                        "lr_area": lr_area,
                        "is_coco_small_hr": hr_area < (32 * 32),
                        "is_ultra_tiny_lr": (lr_w_px < 8.0) or (lr_h_px < 8.0),
                    }
                )

    df = pd.DataFrame(records)
    df.to_csv(EDA_DIR / "defect_boxes_stats.csv", index=False)

    # 1. Biểu đồ phân bố số lượng lỗi theo lớp và tập dữ liệu
    plt.figure(figsize=(11, 5))
    order = CLASSES
    ax = sns.countplot(data=df, x="class_name", hue="split", order=order, palette="Set2")
    plt.title("Phân bố số lượng vết lỗi PCB theo lớp và tập dữ liệu (Train / Val / Test)")
    plt.xlabel("Loại lỗi (Defect Class)")
    plt.ylabel("Số lượng nhãn lỗi (Instances)")
    plt.xticks(rotation=15)
    for container in ax.containers:
        ax.bar_label(container, fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "class_distribution.png", dpi=200)
    plt.close()

    # 2. Biểu đồ phân bố kích thước vết lỗi trên HR (608x608) và LR (152x152)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(data=df, x="class_name", y="hr_w", order=order, ax=axes[0], palette="Blues")
    axes[0].axhline(32, color="red", linestyle="--", label="Ngưỡng COCO Small (32px)")
    axes[0].set_title("Chiều rộng vết lỗi trên HR (608x608 px)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Chiều rộng (pixels)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend()

    sns.boxplot(data=df, x="class_name", y="lr_w", order=order, ax=axes[1], palette="Oranges")
    axes[1].axhline(8, color="red", linestyle="--", label="Ngưỡng siêu nhỏ trên LR (8px)")
    axes[1].set_title("Chiều rộng vết lỗi trên LR x4 (152x152 px)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Chiều rộng (pixels)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(EDA_DIR / "bbox_size_analysis.png", dpi=200)
    plt.close()

    # 3. Xuất báo cáo thống kê tóm tắt
    summary_lines = [
        "=== BÁO CÁO PHÂN TÍCH DỮ LIỆU (EDA) - PKU-MARKET-PCB (CROPPED 608x608) ===",
        f"Tổng số nhãn lỗi phân tích: {len(df)}",
        f"Kích thước trung bình trên HR (608x608): {df['hr_w'].mean():.1f} x {df['hr_h'].mean():.1f} px",
        f"Kích thước trung bình trên LR (152x152): {df['lr_w'].mean():.1f} x {df['lr_h'].mean():.1f} px",
        f"Tỷ lệ lỗi thuộc nhóm COCO Small (< 32x32 px trên HR): {df['is_coco_small_hr'].mean() * 100:.2f}%",
        f"Tỷ lệ lỗi siêu nhỏ (< 8 px cạnh trên LR x4): {df['is_ultra_tiny_lr'].mean() * 100:.2f}%",
        "\n--- Bảng số lượng nhãn theo lớp & tập dữ liệu ---",
        pd.crosstab(df["class_name"], df["split"], margins=True).to_string(),
    ]
    report_text = "\n".join(summary_lines)
    (EDA_DIR / "eda_report.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)


def main():
    generate_degraded_datasets()
    run_sanity_check(num_samples=12)
    run_eda()


if __name__ == "__main__":
    main()