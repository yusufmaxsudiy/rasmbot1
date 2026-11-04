"""Telegram bot: rasm yuborasiz -> hujjat qirqilib, fayl ko'rinishida qaytariladi.

Ishga tushirish:
    export BOT_TOKEN="123456:ABC..."     (Windows: set BOT_TOKEN=...)
    export MODEL_PATH=/yo'l/best.pt      (o'qitilgan YOLO modeli)
    python bot.py

Rejimlar (rasmga izoh/caption sifatida yozing, birgalikda ham bo'ladi, masalan "crop png"):
    (izohsiz)  -> warp: perspektiva to'g'rilangan, tekis hujjat
    crop       -> oddiy qirqish (qiyshaymagan to'rtburchak)
    png        -> natija PNG (sifat yo'qolmaydi, lekin sekinroq/katta). Izohsiz: JPEG
    debug      -> topilgan kontur chizilgan rasmni ham yuboradi
    norot      -> avtomatik burishni o'chiradi (faqat warp rejimida ishlaydi)
"""
import asyncio
import logging
import os
import time
from pathlib import Path

import cv2
import numpy as np
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from cropper import draw_debug, load_model, process
from orient import auto_orient

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("passport_bot")

JPEG_QUALITY = 95


def load_env(path=None) -> str | None:
    """`.env` faylidan KEY=VALUE satrlarini o'qib, os.environ ga qo'yadi.

    - Fayl bot.py yonidan olinadi (qayerdan ishga tushirganingiz muhim emas);
      boshqa joy uchun: ENV_FILE=/yo'l/.env
    - Allaqachon o'rnatilgan o'zgaruvchilar USTUN turadi (export bilan bergan qiymatingiz .env ni bosib o'tadi).
    - Qo'llab-quvvatlanadi: izohlar (#), bo'sh satrlar, `export KEY=...`, "qo'shtirnoq" va 'bittalik'.
    Fayl o'qilgan bo'lsa uning yo'lini qaytaradi, bo'lmasa None.
    """
    p = Path(path or os.environ.get("ENV_FILE") or Path(__file__).resolve().parent / ".env").expanduser()
    if not p.is_file():
        return None
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        elif " #" in val:                      # qator oxiridagi izoh
            val = val.split(" #", 1)[0].rstrip()
        if key:
            os.environ.setdefault(key, val)
    return str(p)

HELP = (
    "Salom! Hujjat (passport) rasmini yuboring, men uni qirqib fayl qilib qaytaraman.\n\n"
    "Izoh (caption) yozish mumkin:\n"
    "• izohsiz: perspektiva to'g'rilanadi (tekis hujjat), JPEG fayl\n"
    "• crop: oddiy qirqish\n"
    "• png: natijani PNG qilib yuboradi (lossless, sekinroq)\n"
    "• debug: topilgan konturni ham ko'rsatadi\n"
    "• norot: avtomatik burishni o'chiradi\n\n"
    "Yonma-yon yoki teskari turgan passport avtomatik to'g'rilanadi (izohsiz rejimda).\n\n"
    "Sifat yo'qolmasligi uchun rasmni \"Fayl\" (Send as File) sifatida yuborganingiz yaxshi."
)


def encode(img: np.ndarray, fmt: str) -> bytes:
    """fmt: 'jpg' (tez, kichik) yoki 'png' (lossless)."""
    if fmt == "png":
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    else:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("Rasmni kodlashda xatolik")
    return buf.tobytes()


def decode(data: bytearray):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def work(img: np.ndarray, mode: str, rotate: bool):
    """Topish + kesish (+ avtomatik burish). (natija, quad, orient_info) qaytaradi."""
    result, quad = process(img, mode)
    info = None
    if result is not None and rotate and mode == "warp":
        result, info = auto_orient(result)
    return result, quad, info


def orient_note(info) -> str:
    """Izoh uchun qisqa matn: nima qilindi."""
    if info is None:
        return ""
    if info["decision"] == "unknown":
        return " Yo'nalish aniqlanmadi, burilmadi" + (" (faqat gorizontal qilindi)." if info["rot90"] else ".")
    turned = 90 * info["rot90"] + 180 * info["flip180"]
    return f" Avtomatik burildi: {turned % 360}°." if turned % 360 else " Yo'nalish to'g'ri."


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP)


async def show_id(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(f"Sizning Telegram ID'ingiz: {update.effective_user.id}")


async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = update.message
    caption = (msg.caption or "").lower()
    mode = "crop" if "crop" in caption else "warp"
    fmt = "png" if "png" in caption else "jpg"
    debug = "debug" in caption
    rotate = "norot" not in caption

    t0 = time.perf_counter()
    if msg.photo:
        tg_file = await msg.photo[-1].get_file()   # eng katta o'lcham
        base = f"photo_{msg.message_id}"
    else:
        tg_file = await msg.document.get_file()
        base = os.path.splitext(msg.document.file_name or f"img_{msg.message_id}")[0]

    data = await tg_file.download_as_bytearray()
    t_dl = time.perf_counter()

    # Og'ir ishlar (dekodlash, model, kodlash) event loop'ni to'smasligi uchun alohida oqimda
    img = await asyncio.to_thread(decode, data)
    if img is None:
        await msg.reply_text("Rasmni o'qib bo'lmadi.")
        return
    t_dec = time.perf_counter()

    result, quad, info = await asyncio.to_thread(work, img, mode, rotate)
    t_proc = time.perf_counter()
    if result is None:
        await msg.reply_text(
            "Hujjatni topa olmadim. Passport sahifasi to'liq ko'rinib tursin, "
            "yaxshi yoritilgan bo'lsin va qayta yuboring."
        )
        log.info("topilmadi | yuklab=%.2f dekod=%.2f model=%.2f", t_dl - t0, t_dec - t_dl, t_proc - t_dec)
        return

    payload = await asyncio.to_thread(encode, result, fmt)
    t_enc = time.perf_counter()
    await msg.reply_document(
        document=payload,
        filename=f"{base}_{mode}.{fmt}",
        caption=f"Tayyor ({mode}). {result.shape[1]}x{result.shape[0]} px.{orient_note(info)}",
    )
    t_send = time.perf_counter()
    if debug:
        dbg = await asyncio.to_thread(lambda: encode(draw_debug(img, quad), "jpg"))
        await msg.reply_document(document=dbg, filename=f"{base}_debug.jpg", caption="Topilgan kontur")

    log.info(
        "tayyor %dx%d -> %dx%d %s %.0fKB | yuklab=%.2f dekod=%.2f model+kesish=%.2f kodlash=%.2f yuborish=%.2f jami=%.2f s",
        img.shape[1], img.shape[0], result.shape[1], result.shape[0], fmt, len(payload) / 1024,
        t_dl - t0, t_dec - t_dl, t_proc - t_dec, t_enc - t_proc, t_send - t_enc, t_send - t0,
    )


def main():
    env_file = load_env()
    if env_file:
        log.info(".env o'qildi: %s", env_file)
    token = os.environ.get("BOT_TOKEN")
    if not token:
        raise SystemExit("BOT_TOKEN o'zgaruvchisi o'rnatilmagan (@BotFather dan oling).")
    builder = (
        Application.builder()
        .token(token)
        .concurrent_updates(True)       # bir foydalanuvchi ishlovi boshqalarni kutdirmaydi
        .connect_timeout(30)
        .read_timeout(60)
        .write_timeout(120)             # katta fayl yuborish uchun
        .pool_timeout(30)
        .get_updates_connect_timeout(30)
        .get_updates_read_timeout(60)
    )
    # Telegram bloklangan/filtrlangan tarmoq uchun ixtiyoriy proxy:
    #   export PROXY_URL="socks5://127.0.0.1:1080"   yoki   "http://host:port"
    proxy = os.environ.get("PROXY_URL")
    if proxy:
        builder = builder.proxy(proxy).get_updates_proxy(proxy)
        log.info("Proxy ishlatilmoqda: %s", proxy)

    # O'qitilgan model: export MODEL_PATH=/yo'l/best.pt  (bo'lmasa klassik usul ishlaydi)
    model_path = os.environ.get("MODEL_PATH")
    if model_path:
        model_path = os.path.expanduser(os.path.expandvars(model_path))   # ~ va $HOME ishlaydi
        if not os.path.isfile(model_path):
            raise SystemExit(f"MODEL_PATH topilmadi: {model_path}")
        t = time.perf_counter()
        load_model(model_path)
        log.info("YOLO modeli yuklandi va qizdirildi: %s (%.1f s)", model_path, time.perf_counter() - t)

    # Ruxsat etilgan foydalanuvchilar: export ALLOWED_USERS="12345678,87654321"
    # Bo'sh bo'lsa bot HAMMA uchun ochiq (passport rasmlari uchun tavsiya qilinmaydi).
    # O'z ID'ngizni botga /id yozib bilib olasiz.
    allowed = {int(x) for x in os.environ.get("ALLOWED_USERS", "").replace(" ", "").split(",") if x}
    who = filters.User(user_id=allowed) if allowed else filters.ALL
    log.info("Ruxsat: %s", f"{len(allowed)} ta foydalanuvchi" if allowed else "HAMMA (ALLOWED_USERS o'rnatilmagan)")

    app = builder.build()
    app.add_handler(CommandHandler("id", show_id))                 # hamma uchun: ID'ni bilish
    app.add_handler(CommandHandler(["start", "help"], start, filters=who))
    app.add_handler(MessageHandler((filters.PHOTO | filters.Document.IMAGE) & who, handle_image))
    log.info("Bot ishga tushmoqda...")
    app.run_polling(bootstrap_retries=5)


if __name__ == "__main__":
    main()
