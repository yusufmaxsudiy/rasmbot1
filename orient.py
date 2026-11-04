"""Kesilgan passport sahifasining yo'nalishini avtomatik to'g'rilash.

Ikki bosqich:
  1) Sahifa gorizontal bo'lishi kerak (eni > bo'yi). Vertikal bo'lsa 90° buramiz.
  2) Endi faqat "to'g'ri" yoki "teskari (180°)" qoladi. Ikki dalilga qaraymiz:
       - YUZ: fotosurat sahifaning CHAP yarmida, tik turgan yuz bo'lib ko'rinishi kerak
         (OpenCV Haar kaskadi, qo'shimcha fayl yuklash shart emas);
       - MRZ: sahifa PASTIDA butun kenglik bo'ylab zich, bir tekis matn qatorlari bor.
     Dalillar ovoz sifatida qo'shiladi. Ovoz teng/yetarli bo'lmasa yo'nalish
     "aniqlanmadi" deb belgilanadi va sahifa o'zgartirilmaydi (xato burishdan ko'ra yaxshi).

Bu evristika: qatiy kafolat yo'q. Natijani check_orientation.py bilan o'z rasmlaringizda tekshiring.
"""
import logging
import threading
from pathlib import Path

import cv2
import numpy as np

WORK_W = 800               # tahlil shu kenglikda qilinadi
MRZ_THRESHOLD = 0.25       # MRZ farqi shundan kichik bo'lsa ovoz bermaydi
MRZ_STRONG = 0.70          # shundan katta bo'lsa MRZ yolg'iz o'zi qaror chiqara oladi (2 ovoz)
MIN_VOTES = 1.5              # harakat qilish uchun kamida shuncha ovoz kerak (1 qilsangiz jasurroq, xatoroq)

CASCADE_NAME = "haarcascade_frontalface_default.xml"
_cascade = None
_cascade_lock = threading.Lock()


def _get_cascade():
    """Kaskadni avval loyiha ichidagi models/ papkadan, keyin OpenCV'ning o'zidan qidiradi.

    OpenCV 5 wheel'larida kaskad fayllari yo'q, shuning uchun nusxasi models/ da turadi.
    Topilmasa False qaytaradi: u holda yo'nalish faqat MRZ bo'yicha aniqlanadi.
    """
    global _cascade
    if _cascade is None:
        _cascade = False
        candidates = [Path(__file__).parent / "models" / CASCADE_NAME]
        try:
            candidates.append(Path(cv2.data.haarcascades) / CASCADE_NAME)
        except AttributeError:
            pass
        for p in candidates:
            if p.is_file():
                c = cv2.CascadeClassifier(str(p))
                if not c.empty():
                    _cascade = c
                    break
        if not _cascade:
            logging.getLogger("passport_bot").warning(
                "Yuz kaskadi topilmadi (models/%s). Yo'nalish faqat MRZ bo'yicha aniqlanadi.", CASCADE_NAME
            )
    return _cascade


def _gray_small(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = WORK_W / g.shape[1]
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(g)


def _face_score(gray: np.ndarray) -> float:
    """Chap yarmida tik turgan yuz bo'lsa, uning ishonchlilik og'irligi; bo'lmasa 0."""
    c = _get_cascade()
    if not c:
        return 0.0
    h, w = gray.shape
    lo, hi = int(w * 0.08), int(w * 0.40)       # passportdagi yuz sahifa enining 8-40% i
    with _cascade_lock:                          # CascadeClassifier oqimlar uchun xavfsiz emas
        rects, _, weights = c.detectMultiScale3(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(lo, lo), maxSize=(hi, hi),
            outputRejectLevels=True,
        )
    best = 0.0
    for (x, y, fw, fh), wt in zip(rects, weights):
        if x + fw / 2 < 0.5 * w:                 # yuz markazi chap yarmida
            best = max(best, float(wt))
    return best


def _band_coverage(gx: np.ndarray, y0: float, y1: float, n: int = 20) -> float:
    """Polosaning CHETKI qismlarida (chap va o'ng 20%) matn borligi (0..1).

    MRZ qatorlari sahifa kengligining deyarli hammasini egallaydi, sarlavha esa markazda
    turadi. Shuning uchun chetlarda matn borligi MRZ'ning belgisi.
    """
    h, w = gx.shape
    band = gx[int(y0 * h):int(y1 * h), int(0.03 * w):int(0.97 * w)]
    e = np.array([c.mean() for c in np.array_split(band, n, axis=1)])
    thr = max(0.5 * float(e.max()), 8.0)
    outer = np.concatenate([e[:4], e[-4:]])
    return float((outer > thr).mean())


def _mrz_score(gray: np.ndarray) -> float:
    """>0: pastda MRZ ko'rinishidagi tekis zich matn bor (sahifa to'g'ri); <0: tepada (teskari)."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    return _band_coverage(gx, 0.83, 0.97) - _band_coverage(gx, 0.03, 0.14)


def decide(gray: np.ndarray):
    """(ovoz, yuz0, yuz180, mrz). Ovoz > 0: to'g'ri, < 0: teskari, 0: noaniq."""
    f0 = _face_score(gray)
    f1 = _face_score(cv2.rotate(gray, cv2.ROTATE_180))
    m = _mrz_score(gray)
    votes = 0.0
    if f0 > 0 and f1 == 0:
        votes += 2
    elif f1 > 0 and f0 == 0:
        votes -= 2
    elif f0 > 0 and f1 > 0:
        if f0 > 1.5 * f1:
            votes += 1.5
        elif f1 > 1.5 * f0:
            votes -= 1.5
    # MRZ: kuchsiz dalil (1 ovoz), juda aniq bo'lsa 2 ovoz (yuzsiz ham qaror chiqara oladi)
    if abs(m) >= MRZ_STRONG:
        votes += 2 if m > 0 else -2
    elif abs(m) >= MRZ_THRESHOLD:
        votes += 1 if m > 0 else -1
    return votes, f0, f1, m


def auto_orient(img: np.ndarray):
    """(to'g'rilangan rasm, info) qaytaradi.

    info: rot90 (90° burildimi), flip180 (180° burildimi),
          decision ('upright' | 'flipped' | 'unknown'), votes, face0, face180, mrz.
    """
    info = {"rot90": False, "flip180": False, "decision": "unknown"}
    out = img
    if out.shape[0] > out.shape[1]:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
        info["rot90"] = True

    votes, f0, f1, m = decide(_gray_small(out))
    info.update(votes=votes, face0=f0, face180=f1, mrz=m)
    if votes <= -MIN_VOTES:
        out = cv2.rotate(out, cv2.ROTATE_180)
        info.update(flip180=True, decision="flipped")
    elif votes >= MIN_VOTES:
        info["decision"] = "upright"
    return out, info
