"""Labelme JSON -> YOLO segmentation dataset."""
import argparse
import json
import random
import shutil
from pathlib import Path

LABEL = "passport"


def convert_one(json_path: Path):
    """(rasm_yo'li, [yolo satrlari]) qaytaradi."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    w, h = data["imageWidth"], data["imageHeight"]
    img_path = json_path.parent / Path(data["imagePath"]).name
    lines = []
    for shp in data.get("shapes", []):
        if shp.get("label") != LABEL or shp.get("shape_type") != "polygon":
            continue
        pts = shp["points"]
        if len(pts) < 3:
            continue
        coords = []
        for x, y in pts:
            coords.append(min(max(x / w, 0.0), 1.0))
            coords.append(min(max(y / h, 0.0), 1.0))
        lines.append("0 " + " ".join(f"{c:.6f}" for c in coords))
    return img_path, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--val", type=float, default=0.2, help="validatsiya ulushi")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    items, skipped = [], []
    for jp in sorted(args.src.glob("*.json")):
        try:
            img, lines = convert_one(jp)
        except (KeyError, json.JSONDecodeError) as e:
            skipped.append(f"{jp.name}: JSON xato ({e})")
            continue
        if not img.exists():
            skipped.append(f"{jp.name}: rasm topilmadi ({img.name})")
            continue
        if not lines:
            skipped.append(f"{jp.name}: '{LABEL}' poligoni yo'q")
            continue
        items.append((img, lines))

    if not items:
        print("\n".join(skipped[:10]))
        raise SystemExit("Hech narsa topilmadi. --src to'g'rimi? Labelme .json fayllari bormi?")

    random.Random(args.seed).shuffle(items)
    n_val = max(1, round(len(items) * args.val))
    splits = {"val": items[:n_val], "train": items[n_val:]}

    if args.out.exists():
        shutil.rmtree(args.out)
    for split, rows in splits.items():
        (args.out / "images" / split).mkdir(parents=True)
        (args.out / "labels" / split).mkdir(parents=True)
        for img, lines in rows:
            shutil.copy2(img, args.out / "images" / split / img.name)
            (args.out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(lines) + "\n")

    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: {LABEL}\n"
    )

    print(f"Tayyor: train={len(splits['train'])}, val={len(splits['val'])}")
    if skipped:
        print(f"O'tkazib yuborilgan ({len(skipped)}):")
        for s in skipped:
            print("  -", s)


if __name__ == "__main__":
    main()
