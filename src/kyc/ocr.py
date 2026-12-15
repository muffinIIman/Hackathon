"""Read a TD1 zone from a photo of the card back. The photo is not stored."""
from __future__ import annotations

from datetime import date

import numpy as np

from src.kyc.mrz import parse_td1, unreadable

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

_DIGIT_FIX = str.maketrans({"O": "0", "I": "1", "B": "8", "S": "5"})
_ALPHABET = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<")
_TESSERACT_CONFIG = "--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"


def correct_number_fields(lines: list[str]) -> list[str]:
    """Repair letter/digit mixups in the number positions only."""
    if len(lines) < 2:
        return list(lines)
    updated = [list(line) for line in lines]
    _fix(updated[0], 5, 15)
    _fix(updated[1], 0, 7)
    _fix(updated[1], 8, 15)
    _fix(updated[1], 29, 30)
    return ["".join(line) for line in updated]


def read_card(image: bytes, today: date | None = None) -> dict:
    """OCR the bottom band. A missing reader returns UNREADABLE and does not raise."""
    if not _tesseract_ready() or cv2 is None:
        return unreadable("tesseract_missing")
    try:
        band = _bottom_band(image)
        if band is None:
            return unreadable("image")
        text = pytesseract.image_to_string(band, config=_TESSERACT_CONFIG)
    except Exception as exc:
        if "Tesseract" in type(exc).__name__:
            return unreadable("tesseract_missing")
        return unreadable("image")
    lines = correct_number_fields(_zones(text))
    if len(lines) != 3:
        return unreadable("lines")
    return parse_td1(lines, today=today)


def _tesseract_ready() -> bool:
    if pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        return False
    return True


def _fix(chars: list[str], start: int, end: int) -> None:
    if len(chars) < end:
        return
    chars[start:end] = list("".join(chars[start:end]).translate(_DIGIT_FIX))


def _bottom_band(image: bytes):
    array = np.frombuffer(image, dtype=np.uint8)
    gray = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return None
    height = gray.shape[0]
    band = gray[int(height * 0.68) :, :]
    if band.size == 0:
        band = gray
    band = cv2.resize(band, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _level, binary = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _zones(text: str) -> list[str]:
    found: list[str] = []
    for raw in text.upper().splitlines():
        cleaned = "".join(char for char in raw if char in _ALPHABET)
        if len(cleaned) < 28:
            continue
        if len(cleaned) > 30:
            cleaned = cleaned[:30]
        found.append(cleaned.ljust(30, "<"))
        if len(found) == 3:
            break
    return found
