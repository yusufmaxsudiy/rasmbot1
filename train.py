"""YOLO11-seg ni passport ma'lumotlar sahifasi uchun o'qitish.

Colab'da:
    !pip install -q ultralytics
    !python train.py --data /content/passport_dataset

Lokal (GPU bo'lmasa sekin, --device cpu --epochs 60 --imgsz 512 bilan sinab ko'ring):
    python train.py --data ~/passport_dataset --device cpu

Natija: runs/segment/passport/weights/best.pt  (shu faylni botga bering)
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def fix_yaml(dataset_dir: Path) -> Path:
    """data.yaml ichidagi 'path' boshqa kompyuterdan qolgan bo'lishi mumkin.
    Shuning uchun shu papkaga moslab yangi yaml yozamiz."""
    out = dataset_dir / "data_local.yaml"
    out.write_text(
        f"path: {dataset_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: passport\n"
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="dataset papkasi (ichida images/, labels/)")
    ap.add_argument("--model", default="yolo11n-seg.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 (GPU), cpu; bo'sh qoldirsangiz avtomatik")
    args = ap.parse_args()

    data_yaml = fix_yaml(args.data.expanduser())
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=25,          # 25 epoch yaxshilanmasa to'xtaydi
        project="runs/segment",
        name="passport",
        exist_ok=True,
        # passport uchun mos augmentatsiya:
        fliplr=0.0,           # akslantirish yo'q (matn teskari bo'lib qoladi)
        flipud=0.0,
        degrees=25,           # har xil burilish
        perspective=0.0008,   # har xil rakurs
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    )
    print("\nTayyor. Model: runs/segment/passport/weights/best.pt")


if __name__ == "__main__":
    main()
