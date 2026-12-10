"""Read integer exposures from the FITS primary array and IMAGE extensions."""

import re
import struct
from dataclasses import dataclass
from fractions import Fraction

BLOCK = 2880
CARDS = BLOCK // 80
STRUCTURAL = {"SIMPLE", "XTENSION", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2",
              "PCOUNT", "GCOUNT", "GROUPS", "BSCALE", "BZERO", "BLANK", "EXTNAME"}


class FitsError(ValueError):
    pass


@dataclass(frozen=True)
class Exposure:
    name: str
    shape: tuple[int, int]
    pixels: tuple[Fraction | None, ...]


def exact(source, size):
    data = source.read(size)
    if len(data) != size:
        raise FitsError("truncated FITS block")
    return data


def header(source, block):
    fields = {}
    first = block[:8].decode("ascii").rstrip()
    for _ in range(16):
        for pos in range(CARDS):
            card = block[pos * 80:(pos + 1) * 80].decode("ascii")
            key = card[:8].rstrip()
            if key == "END":
                return first, fields
            if key in STRUCTURAL:
                if key in fields or card[8:10] != "= ":
                    raise FitsError(f"invalid or repeated {key} card")
                text = card[10:].strip()
                if text.startswith("'"):
                    match = re.fullmatch(r"'((?:[^']|'')*)'\s*(?:/.*)?", text)
                    if not match:
                        raise FitsError(f"invalid string in {key}")
                    fields[key] = "'" + match[1].replace("''", "'").rstrip()
                else:
                    fields[key] = text.split("/", 1)[0].strip()
        if _ < 15:
            block = exact(source, BLOCK)
    raise FitsError("header exceeds 16 FITS blocks")


def number(fields, key, default=None, *, integral=True):
    value = fields.get(key, default)
    pattern = r"[+-]?\d+" if integral else r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[ED][+-]?\d{1,2})?"
    if value is None or not re.fullmatch(pattern, value):
        raise FitsError(f"invalid or missing {key}")
    return int(value) if integral else Fraction(value.replace("D", "E"))


def exposures(source):
    """Yield fully read HDUs. A later malformed HDU cannot retract a prior exposure."""
    for index in range(257):
        block = source.read(BLOCK)
        if not block and index:
            return
        if len(block) != BLOCK or index == 256:
            raise FitsError("truncated header or HDU limit exceeded")
        try:
            first, fields = header(source, block)
        except UnicodeError as error:
            raise FitsError("non-ASCII FITS header") from error
        if index == 0:
            if first != "SIMPLE" or fields.get("SIMPLE") != "T" or fields.get("GROUPS", "F") != "F":
                raise FitsError("expected simple FITS primary HDU")
        elif first != "XTENSION" or fields.get("XTENSION") != "'IMAGE" or (
                number(fields, "PCOUNT"), number(fields, "GCOUNT")) != (0, 1):
            raise FitsError("expected IMAGE extension with no groups")
        depth = number(fields, "BITPIX")
        axes = number(fields, "NAXIS")
        if depth not in (16, 32) or axes not in (0, 2):
            raise FitsError("expected empty or two-dimensional signed integer image")
        if axes == 0:
            continue
        x, y = number(fields, "NAXIS1"), number(fields, "NAXIS2")
        if min(x, y) <= 0 or x * y > 131072:
            raise FitsError("exposure exceeds pixel budget")
        blank = number(fields, "BLANK") if "BLANK" in fields else None
        if blank is not None and not -(1 << (depth - 1)) <= blank < (1 << (depth - 1)):
            raise FitsError("BLANK outside integer representation")
        scale = number(fields, "BSCALE", "1", integral=False)
        zero = number(fields, "BZERO", "0", integral=False)
        name = fields.get("EXTNAME", f"'{index}") if index else "'PRIMARY"
        if not name.startswith("'") or len(name) == 1:
            raise FitsError("invalid EXTNAME")
        size = x * y * (depth // 8)
        raw = exact(source, size)
        if any(exact(source, -size % BLOCK)):
            raise FitsError("nonzero FITS image padding")
        samples = struct.iter_unpack(">h" if depth == 16 else ">i", raw)
        yield Exposure(name[1:], (x, y), tuple(None if n == blank else zero + n * scale for n, in samples))
