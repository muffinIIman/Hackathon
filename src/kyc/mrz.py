"""ICAO 9303 TD1 machine-readable zone: three lines of 30 characters."""
from __future__ import annotations

from datetime import date

_WEIGHTS = (7, 3, 1)
_ALPHABET = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<")
_CHECKS = ("document_number", "birth_date", "expiry_date", "composite")


def check_digit(field: str) -> str:
    """ICAO check digit. Weights repeat 7, 3, 1. '<' counts as zero."""
    total = 0
    for index, char in enumerate(field):
        total += _value(char) * _WEIGHTS[index % 3]
    return str(total % 10)


def mask_name(value: str) -> str:
    """Keep the first two letters. The rest of the name stays hidden."""
    kept = 0
    out: list[str] = []
    for char in value:
        if char == " ":
            out.append(" ")
            continue
        if kept < 2:
            out.append(char)
            kept += 1
        else:
            out.append("*")
    return "".join(out)


def parse_td1(lines: list[str], today: date | None = None) -> dict:
    """Read one TD1 zone. A failed check digit is INVALID, not a stored name."""
    clock = today or date.today()
    cleaned = [_normalize(line) for line in lines]
    if len(cleaned) != 3 or any(len(line) != 30 or any(char not in _ALPHABET for char in line) for line in cleaned):
        return unreadable("lines")
    line1, line2, line3 = cleaned
    checks = {
        "document_number": _matches(line1[5:14], line1[14]),
        "birth_date": _matches(line2[0:6], line2[6]),
        "expiry_date": _matches(line2[8:14], line2[14]),
        "composite": _matches(_composite(line1, line2), line2[29]),
    }
    surname, given = _names(line3)
    birth = _parse_date(line2[0:6], birth=True, today=clock)
    expiry = _parse_date(line2[8:14], birth=False, today=clock)
    result = {
        "verdict": "INVALID",
        "reason": "",
        "document_number": line1[5:14].rstrip("<"),
        "nationality": line2[15:18].replace("<", ""),
        "birth_date": "" if birth is None else birth.isoformat(),
        "sex": line2[7],
        "expiry_date": "" if expiry is None else expiry.isoformat(),
        "surname": surname,
        "given_names": given,
        "checks": checks,
    }
    if not all(checks[name] for name in _CHECKS):
        return result
    if birth is None or expiry is None:
        return unreadable("date")
    if expiry < clock:
        result["verdict"] = "EXPIRED"
        return result
    result["verdict"] = "VALID"
    return result


def unreadable(reason: str) -> dict:
    return {
        "verdict": "UNREADABLE",
        "reason": reason,
        "document_number": "",
        "nationality": "",
        "birth_date": "",
        "sex": "",
        "expiry_date": "",
        "surname": "",
        "given_names": "",
        "checks": {name: False for name in _CHECKS},
    }


def _normalize(line: str) -> str:
    return "".join(char for char in str(line).strip().upper() if char not in " \t")


def _value(char: str) -> int:
    if char == "<":
        return 0
    if char.isdigit():
        return int(char)
    if "A" <= char <= "Z":
        return ord(char) - ord("A") + 10
    return 0


def _matches(field: str, digit: str) -> bool:
    return len(digit) == 1 and digit.isdigit() and check_digit(field) == digit


def _composite(line1: str, line2: str) -> str:
    return line1[5:30] + line2[0:7] + line2[8:15] + line2[18:29]


def _names(line3: str) -> tuple[str, str]:
    primary, _, secondary = line3.partition("<<")
    surname = " ".join(primary.replace("<", " ").split())
    given = " ".join(secondary.replace("<", " ").split())
    return surname, given


def _parse_date(yymmdd: str, *, birth: bool, today: date) -> date | None:
    if len(yymmdd) != 6 or not yymmdd.isdigit():
        return None
    year = 2000 + int(yymmdd[0:2])
    month = int(yymmdd[2:4])
    day = int(yymmdd[4:6])
    parsed = _calendar(year, month, day)
    if parsed is None:
        return None
    if birth and parsed > today:
        parsed = _calendar(year - 100, month, day)
    return parsed


def _calendar(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None
