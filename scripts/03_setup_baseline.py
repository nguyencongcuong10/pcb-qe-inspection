from pathlib import Path

CONFIG_DIR = Path("configs")
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "pcb_hr.yaml": Path("data/processed/hr").resolve().as_posix(),
    "pcb_lr.yaml": Path("data/processed/lr_x4").resolve().as_posix(),
    "pcb_lrlq.yaml": Path("data/processed/lrlq_qf40").resolve().as_posix(),
}

YAML_TEMPLATE = """path: {root_path}
train: images/train
val: images/val
test: images/test

names:
  0: missing_hole
  1: mouse_bite
  2: open_circuit
  3: short
  4: spur
  5: spurious_copper
"""

for filename, abs_path in DATASETS.items():
    out_file = CONFIG_DIR / filename
    out_file.write_text(YAML_TEMPLATE.format(root_path=abs_path), encoding="utf-8")
    print(f"Đã tạo: {out_file} -> {abs_path}")