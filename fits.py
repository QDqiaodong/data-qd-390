"""Read integer exposures from the FITS primary array and IMAGE extensions."""

import re
import struct
from dataclasses import dataclass, field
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


# ---------------------------------------------------------------------------
# Batch, integrity-checked calibration cutouts
# ---------------------------------------------------------------------------

MISSING = "missing"
AMBIGUOUS = "ambiguous"
SHAPE = "shape"
WINDOW = "window"
INTEGRITY = "integrity"

MAX_REQUESTS = 64
MAX_WINDOW_PIXELS = 256
U32_MASK = 0xFFFFFFFF


class _TruncatedRegion(Exception):
    """Raised when a declared data/padding region ends before its full length."""


@dataclass(frozen=True)
class HduInfo:
    """Directory entry for one HDU that may be named by a request."""

    index: int
    name: str | None
    shape: tuple[int, int] | None
    depth: int | None
    blank: int | None
    scale: Fraction
    zero: Fraction
    datasum_tokens: tuple[str, ...]
    data_offset: int
    data_size: int
    padded_size: int


@dataclass
class HduRecord:
    """Result of the single read/verification pass over one referenced HDU."""

    status: str = INTEGRITY
    samples: dict[int, tuple[int, ...]] = field(default_factory=dict)


def _read_exact_block(source, size):
    """Read exactly ``size`` bytes, looping over short non-empty reads."""
    buf = bytearray()
    while len(buf) < size:
        chunk = source.read(size - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    if len(buf) != size:
        raise FitsError("truncated FITS block")
    return bytes(buf)


def _read_region(source, size):
    """Read a data region; a premature EOF is reported as ``_TruncatedRegion``."""
    buf = bytearray()
    while len(buf) < size:
        chunk = source.read(size - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    if len(buf) < size:
        raise _TruncatedRegion()
    return buf


def _read_header_fields(source, block):
    """Parse a header exactly like :func:`header`, also collecting DATASUM cards.

    Returns ``(first_keyword, fields, datasum_value_texts, data_offset)``.
    """
    fields = {}
    datasum_tokens = []
    try:
        first = block[:8].decode("ascii").rstrip()
        for span in range(16):
            for pos in range(CARDS):
                card = block[pos * 80:(pos + 1) * 80].decode("ascii")
                key = card[:8].rstrip()
                if key == "END":
                    return first, fields, tuple(datasum_tokens), source.tell()
                if key == "DATASUM":
                    datasum_tokens.append(card[10:].strip())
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
            if span < 15:
                block = _read_exact_block(source, BLOCK)
    except UnicodeError as error:
        raise FitsError("non-ASCII FITS header") from error
    raise FitsError("header exceeds 16 FITS blocks")


def _hdu_info(index, first, fields, datasum_tokens, data_offset):
    """Apply the same profile limits as :func:`exposures` to one parsed HDU."""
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
        return HduInfo(index, None, None, None, None,
                       Fraction(1), Fraction(0), datasum_tokens,
                       data_offset, 0, 0)
    width = number(fields, "NAXIS1")
    height = number(fields, "NAXIS2")
    if min(width, height) <= 0 or width * height > 131072:
        raise FitsError("exposure exceeds pixel budget")
    blank = number(fields, "BLANK") if "BLANK" in fields else None
    if blank is not None and not -(1 << (depth - 1)) <= blank < (1 << (depth - 1)):
        raise FitsError("BLANK outside integer representation")
    scale = number(fields, "BSCALE", "1", integral=False)
    zero = number(fields, "BZERO", "0", integral=False)
    name_token = fields.get("EXTNAME", f"'{index}") if index else "'PRIMARY"
    if not name_token.startswith("'") or len(name_token) == 1:
        raise FitsError("invalid EXTNAME")
    data_size = width * height * (depth // 8)
    padded_size = data_size + (-data_size % BLOCK)
    return HduInfo(index, name_token[1:], (width, height), depth, blank,
                   scale, zero, datasum_tokens, data_offset,
                   data_size, padded_size)


def _scan_archive(source):
    """Walk every HDU header and seek over its data without reading it."""
    entries = []
    for index in range(257):
        primed = source.read(BLOCK)
        if not primed:
            break
        if len(primed) == BLOCK:
            block = primed
        else:
            # A blocking stream may return short non-empty chunks before EOF.
            block = primed + _read_exact_block(source, BLOCK - len(primed))
        if index == 256:
            raise FitsError("truncated header or HDU limit exceeded")
        first, fields, datasum_tokens, data_offset = _read_header_fields(
            source, block)
        info = _hdu_info(index, first, fields, datasum_tokens, data_offset)
        entries.append(info)
        source.seek(info.data_offset + info.padded_size)
    return entries


def _parse_datasum_token(token):
    """Parse one DATASUM value field; return ``None`` when it is malformed."""
    text = token.strip()
    if text.startswith("'"):
        match = re.fullmatch(r"'((?:[^']|'')*)'\s*(?:/.*)?", text)
        if not match:
            return None
        inner = match[1].replace("''", "'").strip()
        if not re.fullmatch(r"\d+", inner):
            return None
        return int(inner)
    value = text.split("/", 1)[0].strip()
    if not re.fullmatch(r"[+-]?\d+", value):
        return None
    return int(value)


def _datasum_checksum(buf):
    """Standard FITS 32-bit one's-complement sum of big-endian 32-bit words."""
    total = 0
    for offset in range(0, len(buf), 4):
        total += struct.unpack_from(">I", buf, offset)[0]
    while total >> 32:
        total = (total & U32_MASK) + (total >> 32)
    return total & U32_MASK


def _valid_window(window, shape):
    try:
        x, y, width, height = window
    except (TypeError, ValueError):
        return False
    if not all(isinstance(value, int) for value in (x, y, width, height)):
        return False
    if width <= 0 or height <= 0 or width * height > MAX_WINDOW_PIXELS:
        return False
    image_width, image_height = shape
    return 0 <= x and 0 <= y and x + width <= image_width and y + height <= image_height


def _classify_request(request, catalog):
    science_name, flat_name, mask_name, window = request
    science = catalog.get(science_name, ())
    flat = catalog.get(flat_name, ())
    mask = catalog.get(mask_name, ())
    if not science or not flat or not mask:
        return MISSING, None
    if len(science) > 1 or len(flat) > 1 or len(mask) > 1:
        return AMBIGUOUS, None
    science_info, flat_info, mask_info = science[0], flat[0], mask[0]
    if science_info.shape != flat_info.shape or science_info.shape != mask_info.shape:
        return SHAPE, None
    if not _valid_window(window, science_info.shape):
        return WINDOW, None
    return "ok", (science_info, flat_info, mask_info, window)


def _extract_window(buf, info, window):
    x, y, width, height = window
    unit = info.depth // 8
    code = "h" if info.depth == 16 else "i"
    row_format = ">" + str(width) + code
    image_width = info.shape[0]
    samples = []
    for row in range(height):
        offset = ((y + row) * image_width + x) * unit
        samples.extend(struct.unpack_from(row_format, buf, offset))
    return tuple(samples)


def _verify_hdu(source, info, wanted_windows):
    """Read the referenced data region exactly once and verify its DATASUM."""
    record = HduRecord()
    tokens = info.datasum_tokens
    if len(tokens) == 0:
        return record  # DATASUM missing
    if len(tokens) > 1:
        return record  # DATASUM repeated
    expected = _parse_datasum_token(tokens[0])
    if expected is None:
        return record  # DATASUM malformed
    try:
        raw = _read_region(source, info.padded_size)
    except _TruncatedRegion:
        return record  # data region truncated
    if any(raw[info.data_size:]):
        return record  # nonzero zero padding
    if _datasum_checksum(raw) != expected:
        return record  # checksum mismatch
    record.status = "ok"
    for request_index, window in wanted_windows:
        record.samples[request_index] = _extract_window(raw, info, window)
    return record


def _physical_value(info, raw):
    if info.blank is not None and raw == info.blank:
        return None
    return info.zero + raw * info.scale


def _combine_cutout(hdus, records, request_index):
    science_info, flat_info, mask_info = hdus
    science_record, flat_record, mask_record = records
    science_raw = science_record.samples[request_index]
    flat_raw = flat_record.samples[request_index]
    mask_raw = mask_record.samples[request_index]
    pixels = []
    for science_sample, flat_sample, mask_sample in zip(
            science_raw, flat_raw, mask_raw):
        science_value = _physical_value(science_info, science_sample)
        flat_value = _physical_value(flat_info, flat_sample)
        mask_value = _physical_value(mask_info, mask_sample)
        if science_value is None or flat_value is None or mask_value is None:
            pixels.append(None)
        elif mask_value != 0 or flat_value == 0:
            pixels.append(None)
        else:
            pixels.append(science_value / flat_value)
    return tuple(pixels)


def calibrated_cutouts(source, requests):
    """Yield ``(pixels, None)`` or ``(None, reason)`` for each request in order.

    The archive header directory is scanned first (headers are read; data
    regions of unreferenced HDUs are skipped with ``seek``).  Every uniquely
    referenced, statically valid HDU is then read once as its requests are
    produced, so shared exposures and calibration windows share the single
    read and its DATASUM verification.
    """
    request_list = list(requests)
    if not 1 <= len(request_list) <= MAX_REQUESTS:
        raise ValueError("requests must contain between 1 and 64 items")

    entries = _scan_archive(source)
    catalog = {}
    for info in entries:
        if info.name is not None:
            catalog.setdefault(info.name, []).append(info)

    verdicts = [_classify_request(request, catalog) for request in request_list]

    windows_by_hdu = {}
    for request_index, verdict in enumerate(verdicts):
        if verdict[0] == "ok":
            science_info, flat_info, mask_info, window = verdict[1]
            for info in dict.fromkeys((science_info, flat_info, mask_info)):
                windows_by_hdu.setdefault(info.index, []).append(
                    (request_index, window))

    hdu_records = {}
    for request_index, request in enumerate(request_list):
        verdict, payload = verdicts[request_index]
        if verdict != "ok":
            yield None, verdict
            continue

        hdus = payload[:3]
        records = []
        for info in hdus:
            record = hdu_records.get(info.index)
            if record is None:
                source.seek(info.data_offset)
                record = _verify_hdu(
                    source, info, windows_by_hdu[info.index])
                hdu_records[info.index] = record
            records.append(record)

        if any(record.status != "ok" for record in records):
            yield None, INTEGRITY
            continue

        yield _combine_cutout(hdus, records, request_index), None
