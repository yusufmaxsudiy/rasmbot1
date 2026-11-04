"""O'z rasmlaringizda avtomatik burish sifatini ko'zda tekshirish.

Papkadagi rasmlarni to'liq pipeline'dan (topish -> tekislash -> burish) o'tkazib,
natijalarni bitta kontakt varaqqa (JPG) yig'adi. Har bir katak tagida qaror yoziladi.

Ishlatish:
    python check_orientation.py --src ~/passport_images --model ~/rasmbot/best.pt --out varaq.jpg
    python check_orientation.py --src ~/passport_images --model best.pt --rotate-test --limit 40

--rotate-test: har bir kirish rasmi tasodifiy 0/90/180/270° buriladi. Agar burish mantiqi yaxshi
               ishlasa, varaqdagi HAMMA sahifa baribir to'g'ri turgan bo'lishi kerak.
Kataklar tagidagi yozuv: qaror(ovozlar) va (--rotate-test bo'lsa) kirishga qo'llangan burilish.
Qizil yozuv: yo'nalish aniqlanmadi (sahifa o'zgartirilmagan).
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

import cropper
from orient import auto_orient

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ROT = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
CELL_W, CELL_H, LABEL_H, COLS = 360, 270, 34, 4


def make_cell(img, text, color):
    cell = np.full((CELL_H + LABEL_H, CELL_W, 3), 255, np.uint8)
    if img is not None:
        s = min(CELL_W / img.shape[1], CELL_H / img.shape[0])
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        y, x = (CELL_H - small.shape[0]) // 2, (CELL_W - small.shape[1]) // 2
        cell[y:y + small.shape[0], x:x + small.shape[1]] = small
    cv2.putText(cell, text, (6, CELL_H + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.rectangle(cell, (0, 0), (CELL_W - 1, CELL_H + LABEL_H - 1), (200, 200, 200), 1)
    return cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--model", help="best.pt (bo'lmasa klassik usul ishlatiladi)")
    ap.add_argument("--out", type=Path, default=Path("orientation_check.jpg"))
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--rotate-test", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.model:
        cropper.load_model(args.model)
    rng = random.Random(args.seed)
    files = sorted(p for p in args.src.expanduser().iterdir() if p.suffix.lower() in EXTS)
    rng.shuffle(files)
    files = files[: args.limit]
    if not files:
        raise SystemExit("Rasm topilmadi. --src to'g'rimi?")

    cells, stats = [], {"upright": 0, "flipped": 0, "unknown": 0, "not_found": 0}
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        rot = rng.choice(list(ROT)) if args.rotate_test else 0
        if ROT[rot] is not None:
            img = cv2.rotate(img, ROT[rot])
        result, _ = cropper.process(img, "warp")
        if result is None:
            stats["not_found"] += 1
            cells.append(make_cell(None, f"{p.name}: topilmadi", (0, 0, 200)))
            continue
        out, info = auto_orient(result)
        stats[info["decision"]] += 1
        text = f"{p.name[:14]} {info['decision']} v={info['votes']:+.1f}" + (f" kirish:{rot}" if args.rotate_test else "")
        cells.append(make_cell(out, text, (0, 0, 200) if info["decision"] == "unknown" else (40, 110, 40)))

    rows = [np.hstack(cells[i:i + COLS] + [make_cell(None, "", (0, 0, 0))] * (COLS - len(cells[i:i + COLS])))
            for i in range(0, len(cells), COLS)]
    cv2.imwrite(str(args.out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])

    total = sum(stats.values())
    print(f"Jami: {total}  |  to'g'ri deb topildi: {stats['upright']}  burildi (teskari edi): {stats['flipped']}"
          f"  aniqlanmadi: {stats['unknown']}  topilmadi: {stats['not_found']}")
    print(f"Varaq: {args.out.resolve()}")
    print("Endi varaqni oching va nechta sahifa HAQIQATDA teskari/yonma-yon qolganini sanang.")


if __name__ == "__main__":
    main()
