import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# === CẤU HÌNH ===
RAW_DIR = Path("data/raw")
OUT_HR_DIR = Path("data/processed/hr")
CROP_SIZE = 608          # Chia hết cho 4 (SR x4 -> 152x152) và 32 (YOLO)
STRIDE = 480             # Trượt có chồng lấn 128px để không cắt đôi vết lỗi
MIN_VISIBLE_RATIO = 0.6  # Chỉ giữ nhãn nếu >= 60% diện tích lỗi nằm trong mảnh cắt
SEED = 42

CLASSES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def parse_xml(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes = []
    for obj in root.findall("object"):
        cls_name = obj.find("name").text.strip().lower()
        if cls_name not in CLASS_TO_ID:
            continue
        bnd = obj.find("bndbox")
        x1 = float(bnd.find("xmin").text)
        y1 = float(bnd.find("ymin").text)
        x2 = float(bnd.find("xmax").text)
        y2 = float(bnd.find("ymax").text)
        boxes.append((CLASS_TO_ID[cls_name], x1, y1, x2, y2))
    return boxes


def get_grid_coords(length: int, crop_size: int, stride: int):
    if length <= crop_size:
        return [0]
    coords = list(range(0, length - crop_size + 1, stride))
    if coords[-1] != length - crop_size:
        coords.append(length - crop_size)
    return coords


def crop_and_save(pairs, split_name: str):
    img_out_dir = OUT_HR_DIR / "images" / split_name
    lbl_out_dir = OUT_HR_DIR / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    saved_crops = 0
    saved_boxes = 0

    for img_path, xml_path in tqdm(pairs, desc=f"Processing {split_name}"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = parse_xml(xml_path)

        xs = get_grid_coords(w, CROP_SIZE, STRIDE)
        ys = get_grid_coords(h, CROP_SIZE, STRIDE)

        crop_idx = 0
        for y0 in ys:
            for x0 in xs:
                x1_crop = min(x0 + CROP_SIZE, w)
                y1_crop = min(y0 + CROP_SIZE, h)
                crop_w = x1_crop - x0
                crop_h = y1_crop - y0

                yolo_lines = []
                for cls_id, bx1, by1, bx2, by2 in boxes:
                    orig_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                    if orig_area <= 0:
                        continue

                    # Tính phần giao giữa nhãn lỗi và khung cắt 608x608
                    ix1 = max(bx1, x0)
                    iy1 = max(by1, y0)
                    ix2 = min(bx2, x1_crop)
                    iy2 = min(by2, y1_crop)

                    inter_w = max(0.0, ix2 - ix1)
                    inter_h = max(0.0, iy2 - iy1)
                    inter_area = inter_w * inter_h

                    if (inter_area / orig_area) >= MIN_VISIBLE_RATIO:
                        # Đưa về tọa độ cục bộ trong mảnh cắt và chuẩn hóa YOLO [0, 1]
                        cx = ((ix1 + ix2) / 2.0 - x0) / crop_w
                        cy = ((iy1 + iy2) / 2.0 - y0) / crop_h
                        bw = inter_w / crop_w
                        bh = inter_h / crop_h
                        yolo_lines.append(
                            f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                        )

                # Chỉ lưu những mảnh cắt có chứa ít nhất 1 vết lỗi hợp lệ
                if not yolo_lines:
                    continue

                crop_img = img[y0:y1_crop, x0:x1_crop]
                out_stem = f"{img_path.stem}_c{crop_idx:02d}"
                cv2.imwrite(str(img_out_dir / f"{out_stem}.png"), crop_img)
                (lbl_out_dir / f"{out_stem}.txt").write_text(
                    "\n".join(yolo_lines) + "\n", encoding="utf-8"
                )

                crop_idx += 1
                saved_crops += 1
                saved_boxes += len(yolo_lines)

    print(f"[{split_name.upper()}] Đã lưu {saved_crops} mảnh cắt ({saved_boxes} nhãn lỗi).")


def main():
    # Quét toàn bộ file .xml và ảnh gốc (loại trừ thư mục rotation/PCB_USED nếu còn sót)
    excluded = {"rotation", "pcb_used"}
    xml_files = sorted(
        p for p in RAW_DIR.rglob("*.xml")
        if not any(part.lower() in excluded for part in p.parts)
    )
    img_map = {
        p.stem: p
        for p in RAW_DIR.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and not any(part.lower() in excluded for part in p.parts)
    }

    pairs = []
    primary_labels = []
    for xml_path in xml_files:
        img_path = img_map.get(xml_path.stem)
        boxes = parse_xml(xml_path)
        if img_path is not None and boxes:
            pairs.append((img_path, xml_path))
            primary_labels.append(boxes[0][0])

    print(f"Tìm thấy {len(pairs)} cặp ảnh-nhãn gốc hợp lệ.")
    assert len(pairs) > 0, "Không tìm thấy dữ liệu trong data/raw/. Hãy kiểm tra lại đường dẫn!"

    # Chia Train / Val / Test (70 / 15 / 15) trên ảnh bảng mạch gốc trước khi cắt
    train_pairs, temp_pairs, _, temp_labels = train_test_split(
        pairs, primary_labels, test_size=0.30, random_state=SEED, stratify=primary_labels
    )
    val_pairs, test_pairs = train_test_split(
        temp_pairs, test_size=0.50, random_state=SEED, stratify=temp_labels
    )

    # Kiểm tra chống rò rỉ dữ liệu tuyệt đối
    train_stems = {p[0].stem for p in train_pairs}
    val_stems = {p[0].stem for p in val_pairs}
    test_stems = {p[0].stem for p in test_pairs}
    assert len(train_stems & val_stems) == 0, "Phát hiện rò rỉ Train-Val!"
    assert len(train_stems & test_stems) == 0, "Phát hiện rò rỉ Train-Test!"
    assert len(val_stems & test_stems) == 0, "Phát hiện rò rỉ Val-Test!"

    print(
        f"Chia tập gốc (không rò rỉ): Train={len(train_pairs)}, "
        f"Val={len(val_pairs)}, Test={len(test_pairs)}"
    )

    crop_and_save(train_pairs, "train")
    crop_and_save(val_pairs, "val")
    crop_and_save(test_pairs, "test")


if __name__ == "__main__":
    main()