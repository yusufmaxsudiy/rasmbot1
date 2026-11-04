"""Rasmdan hujjat (passport) ni topib qirqish moduli.

2-daraja: kontur orqali topib, to'rtburchak bo'yicha qirqish (mode="crop")
3-daraja: perspektivani tuzatib, tekis qilib olish (mode="warp")
"""
import threading

import cv2
import numpy as np

DETECT_SIZE = 800          # aniqlash uchun rasm shu o'lchamgacha kichraytiriladi
MIN_AREA_RATIO = 0.10      # hujjat rasmning kamida 10% ini egallashi kerak


def order_points(pts: np.ndarray) -> np.ndarray:
    """4 ta nuqtani tartiblaydi: chap-yuqori, o'ng-yuqori, o'ng-past, chap-past."""
    pts = pts.astype("float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype="float32",
    )


def find_document(img: np.ndarray):
    """Rasmdagi hujjatning 4 burchagini qaytaradi (asl rasm koordinatalarida).

    Topilmasa None qaytaradi.
    """
    h, w = img.shape[:2]
    scale = DETECT_SIZE / max(h, w) if max(h, w) > DETECT_SIZE else 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img.copy()

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    # chekkalardagi uzilishlarni yopamiz
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    min_area = MIN_AREA_RATIO * small.shape[0] * small.shape[1]

    best = None
    for c in contours:
        if cv2.contourArea(c) < min_area:
            break
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, 0.02 * peri, True)
        if len(approx) == 4:
            best = approx.reshape(4, 2)
            break
        if best is None:
            # zaxira: eng katta konturning eng kichik aylangan to'rtburchagi
            best = cv2.boxPoints(cv2.minAreaRect(hull))

    if best is None:
        return None
    return order_points(best / scale)


def crop_bbox(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """2-daraja: to'rtburchakni o'rab turgan oddiy (qiyshaymagan) kesim."""
    x, y, w, h = cv2.boundingRect(quad.astype("int32"))
    x, y = max(x, 0), max(y, 0)
    return img[y:y + h, x:x + w]


def warp(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """3-daraja: perspektivani to'g'rilab, tekis to'rtburchak qilib beradi."""
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype="float32",
    )
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, M, (width, height))


def draw_debug(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Topilgan konturni rasm ustiga chizadi (o'rganish/tuzatish uchun)."""
    out = img.copy()
    t = max(2, max(out.shape[:2]) // 300)
    cv2.polylines(out, [quad.astype("int32")], True, (0, 255, 0), t)
    for p in quad.astype("int32"):
        cv2.circle(out, tuple(int(v) for v in p), t * 3, (0, 0, 255), -1)
    return out


# ---------------------------------------------------------------- YOLO (o'qitilgan model)
_model = None
_lock = threading.Lock()
YOLO_MAX_SIDE = 1280   # model shu o'lchamgacha kichraytirilgan rasmda ishlaydi
YOLO_IMGSZ = 640       # modelning ichki kirish o'lchami (o'qitishdagi bilan bir xil)


def load_model(path: str):
    """O'qitilgan YOLO-seg modelini yuklaydi. Shundan keyin process() shuni ishlatadi."""
    global _model
    from ultralytics import YOLO  # kech import: model kerak bo'lmasa ultralytics shart emas
    _model = YOLO(path, task="segment")
    # Birinchi chaqiruv doim sekin (initsializatsiya). Uni foydalanuvchi emas, ishga tushishda bajaramiz.
    _model.predict(np.zeros((YOLO_IMGSZ, YOLO_IMGSZ, 3), np.uint8), imgsz=YOLO_IMGSZ, verbose=False)


def quad_from_polygon(poly: np.ndarray) -> np.ndarray:
    """Niqob konturidan 4 ta burchakni topadi (tartiblangan)."""
    hull = cv2.convexHull(poly.astype("float32"))
    peri = cv2.arcLength(hull, True)
    for eps in np.arange(0.01, 0.10, 0.005):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_points(approx.reshape(4, 2))
        if len(approx) < 4:
            break
    # zaxira: eng kichik aylangan to'rtburchak
    return order_points(cv2.boxPoints(cv2.minAreaRect(hull)))


def find_document_yolo(img: np.ndarray, conf: float = 0.25):
    """Model topgan eng ishonchli passport sahifasining 4 burchagi (asl rasm koordinatalarida).

    Tezlik uchun model katta suratning o'zida emas, YOLO_MAX_SIDE gacha kichraytirilgan
    nusxasida ishlaydi; topilgan burchaklar keyin asl o'lchamga qaytariladi. Passport
    sahifasi katta ob'ekt bo'lgani uchun aniqlik deyarli yo'qolmaydi.
    """
    h, w = img.shape[:2]
    s = YOLO_MAX_SIDE / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    if s >= 1:
        s = 1.0

    with _lock:  # bir vaqtda bitta model chaqiruvi (oqimlar xavfsizligi uchun)
        r = _model.predict(small, conf=conf, imgsz=YOLO_IMGSZ, retina_masks=True, verbose=False)[0]
    if r.masks is None or len(r.masks.xy) == 0:
        return None
    best = int(r.boxes.conf.argmax())
    poly = r.masks.xy[best]          # kichraytirilgan rasm piksellarida
    if len(poly) < 3:
        return None
    return quad_from_polygon(poly) / s


def process(img: np.ndarray, mode: str = "warp"):
    """(natija, quad) qaytaradi. Hujjat topilmasa (None, None).

    Model yuklangan bo'lsa faqat model ishlatiladi (klassik usul ishonchsiz edi).
    """
    quad = find_document_yolo(img) if _model is not None else find_document(img)
    if quad is None:
        return None, None
    result = warp(img, quad) if mode == "warp" else crop_bbox(img, quad)
    return result, quad
