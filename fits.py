"""Read integer exposures from the FITS primary array and IMAGE extensions."""

import hashlib
import io
import re
import struct
import threading
import weakref
import zlib
from dataclasses import dataclass, field, replace
from fractions import Fraction

BLOCK = 2880
HALF_BLOCK = BLOCK // 2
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
        hdu_start = source.tell()
        primed = source.read(BLOCK)
        if not primed:
            break
        if len(primed) == BLOCK:
            block = primed
        else:
            # A blocking stream may return short non-empty chunks before EOF.
            block = primed + _read_exact_block(source, BLOCK - len(primed))
        if not any(block):
            # All-zero padding ends the archive before the medium's spare area.
            break
        if index == 256:
            raise FitsError("truncated header or HDU limit exceeded")
        first, fields, datasum_tokens, data_offset = _read_header_fields(
            source, block)
        info = _hdu_info(index, first, fields, datasum_tokens, data_offset)
        entries.append(info)
        # HduInfo.data_offset is the absolute data position for later seeks;
        # relative to this HDU's start it is the header length, so adding the
        # padded data size gives the whole HDU span from its start.
        source.seek(hdu_start + info.data_offset - hdu_start
                    + info.padded_size)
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


# ---------------------------------------------------------------------------
# Crash-safe, versioned observation archive on a fixed-capacity block medium
# ---------------------------------------------------------------------------

SPARE_BLOCKS = 20
MAX_UPDATES = 4
MAX_BATCH_BLOCKS = 16
# The last spare block carries the journal header; the others hold shadow
# blocks for one in-flight or not-yet-reclaimed batch (<= 16 blocks).
JOURNAL_MAGIC = b"FITSARCH"
JOURNAL_PREPARED = 1
JOURNAL_COMMITTED = 2
JOURNAL_HEADER_SIZE = 64
JOURNAL_ENTRY_SIZE = 16
JOURNAL_MAX_ENTRIES = 16
# Fixed header layout: magic(8) state(H) count(H) seq(I) reserved(I) = 16 bytes;
# the CRC word lives at the end of the 1024-byte covered prefix.
JOURNAL_HEAD_FIELDS = struct.Struct(">8sHHII")
JOURNAL_CRC_OFFSET = 1020


class _Layout:
    """An immutable logical-block -> physical-block mapping for one version."""

    __slots__ = ("mapping", "__weakref__")

    def __init__(self, mapping):
        self.mapping = mapping


class _BlockView:
    """Blocking binary read/seek/tell view of one fixed archive version."""

    def __init__(self, archive, layout, tracked=True):
        self._archive = archive
        self._layout = layout
        self._length = archive.archive_blocks * BLOCK
        self._pos = 0
        self._closed = False
        if tracked:
            archive._live_layouts.add(layout)

    def _physical(self, logical):
        archive = self._archive
        with archive._state_lock:
            physical = self._layout.mapping[logical]
        return archive.medium.read_block(physical)

    def read(self, size=-1):
        if self._closed:
            raise ValueError("read from closed archive view")
        if size is None or size < 0:
            size = self._length - self._pos
        remaining = self._length - self._pos
        if size > remaining:
            size = remaining
        if size == 0:
            return b""
        start = self._pos
        end = start + size
        first_block = start // BLOCK
        last_block = (end - 1) // BLOCK
        pieces = []
        for logical in range(first_block, last_block + 1):
            block = self._physical(logical)
            block_start = logical * BLOCK
            lo = max(start, block_start) - block_start
            hi = min(end, block_start + BLOCK) - block_start
            pieces.append(block[lo:hi])
        self._pos = end
        return b"".join(pieces)

    def seek(self, offset, whence=0):
        if self._closed:
            raise ValueError("seek on closed archive view")
        if whence == 0:
            target = offset
        elif whence == 1:
            target = self._pos + offset
        elif whence == 2:
            target = self._length + offset
        else:
            raise ValueError("invalid whence")
        if not 0 <= target <= self._length:
            raise ValueError("seek position out of range")
        self._pos = target
        return target

    def tell(self):
        if self._closed:
            raise ValueError("tell on closed archive view")
        return self._pos

    def close(self):
        if not self._closed:
            self._closed = True
            self._archive._live_layouts.discard(self._layout)
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def writable(self):
        return False


class ObservationArchive:
    """Batch-correct FITS exposures on a fixed-capacity block medium.

    The medium exposes ``read_block(index)`` / ``write_block(index, data)``
    operating on whole 2880-byte blocks; a returned write is durable and a
    crash leaves each block either fully old or fully new.  The first
    ``archive_blocks`` blocks hold one complete FITS archive followed by
    exactly 20 zeroed spare blocks.
    """

    def __init__(self, medium, archive_blocks):
        if not isinstance(archive_blocks, int) or archive_blocks <= 0:
            raise FitsError("archive_blocks must be a positive integer")
        self.medium = medium
        self.archive_blocks = archive_blocks
        self.journal_index = archive_blocks + SPARE_BLOCKS - 1
        # One writer per process; readers never take this lock for I/O.
        self._write_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._sequence = 0
        self._journal = None
        self._live_layouts = weakref.WeakSet()
        self._identity = _Layout(tuple(range(archive_blocks)))
        self._recover()

    # -- journal -----------------------------------------------------------

    def _read_journal(self):
        block = self.medium.read_block(self.journal_index)
        if len(block) != BLOCK:
            raise FitsError("journal block has an unexpected size")
        if not any(block):
            return None
        try:
            magic, state, count, seq, reserved = \
                JOURNAL_HEAD_FIELDS.unpack_from(block, 0)
            crc = struct.unpack_from(">I", block, JOURNAL_CRC_OFFSET)[0]
        except struct.error as error:
            raise FitsError("malformed journal header") from error
        if (magic != JOURNAL_MAGIC or state not in (JOURNAL_PREPARED,
                JOURNAL_COMMITTED) or not 1 <= count <= JOURNAL_MAX_ENTRIES
                or reserved):
            raise FitsError("malformed journal header")
        check = zlib.crc32(bytes(block[:JOURNAL_CRC_OFFSET])) & U32_MASK
        if check != crc:
            raise FitsError("journal header checksum mismatch")
        entries = []
        for pos in range(JOURNAL_HEADER_SIZE,
                         JOURNAL_HEADER_SIZE + count * JOURNAL_ENTRY_SIZE,
                         JOURNAL_ENTRY_SIZE):
            target, spare = struct.unpack_from(">II", block, pos)
            if not (0 <= target < self.archive_blocks and
                    self.archive_blocks <= spare < self.journal_index
                    and spare != self.journal_index):
                raise FitsError("journal entry points outside the spare area")
            entries.append((target, spare))
        if len({target for target, _ in entries}) != count:
            raise FitsError("journal entries must be unique")
        return state, seq, tuple(entries)

    def _write_journal(self, state, entries, sequence):
        block = bytearray(BLOCK)
        header = JOURNAL_HEAD_FIELDS.pack(
            JOURNAL_MAGIC, state, len(entries), sequence, 0)
        block[:len(header)] = header
        pos = JOURNAL_HEADER_SIZE
        for target, spare in entries:
            struct.pack_into(">II", block, pos, target, spare)
            pos += JOURNAL_ENTRY_SIZE
        # The checksum covers the first 1020 bytes; the checksum word itself
        # sits just outside that region.
        checksum = zlib.crc32(bytes(block[:JOURNAL_CRC_OFFSET])) & U32_MASK
        struct.pack_into(">I", block, JOURNAL_CRC_OFFSET, checksum)
        self.medium.write_block(self.journal_index, bytes(block))

    def _clear_journal(self):
        self.medium.write_block(self.journal_index, bytes(BLOCK))

    def _recover(self):
        """Reopen path: make the primary area hold one complete version."""
        journal = self._read_journal()
        if journal is None:
            return
        state, sequence, entries = journal
        self._sequence = sequence
        if state == JOURNAL_COMMITTED:
            # Idempotent phase-two replay; safe even if a prior replay was cut
            # off halfway through: every target block is whole old or new.
            for target, spare in entries:
                self.medium.write_block(
                    target, self.medium.read_block(spare))
        # PREPARED means the commit flip never happened: the primary blocks
        # still hold the complete previous version, so the shadows are stale.
        # Zeroing the header first makes the cleanup itself crash-safe.
        self._clear_journal()
        for _, spare in entries:
            self.medium.write_block(spare, bytes(BLOCK))

    # -- versioned reads ---------------------------------------------------

    def snapshot(self):
        """Open an independent binary view fixed to one complete version."""
        with self._state_lock:
            layout = self._current_layout_locked()
        return _BlockView(self, layout)

    def _current_layout_locked(self):
        """Reconstruct the committed mapping; identity when no journal is live."""
        mapping = list(range(self.archive_blocks))
        journal = getattr(self, "_journal", None)
        if journal is not None:
            for target, spare in journal[2]:
                mapping[target] = spare
        return _Layout(tuple(mapping))

    # -- validation --------------------------------------------------------

    def _scan_catalog(self):
        # Internal validation view: it must never pin an archive version.
        view = _BlockView(self, self._identity, tracked=False)
        entries = _scan_archive(view)
        catalog = {}
        starts = {}
        offset = 0
        for info in entries:
            catalog.setdefault(info.name, []).append(info)
            starts[info.index] = offset
            # data_offset is an absolute stream position; relative to this
            # HDU's start it is the header length.  Add the padded data size
            # for the whole HDU span.
            offset += info.data_offset - offset + info.padded_size
        if offset > self.archive_blocks * BLOCK:
            raise FitsError("archive exceeds its declared block range")
        trailing = self.archive_blocks - offset // BLOCK
        if offset % BLOCK:
            raise FitsError("archive ends inside a block")
        if trailing and any(
                self.medium.read_block(offset // BLOCK + extra)
                for extra in range(trailing)):
            raise FitsError("non-zero blocks follow the final HDU")
        return catalog, starts

    def _validate_updates(self, updates):
        if not isinstance(updates, (list, tuple)):
            updates = list(updates)
        if not 1 <= len(updates) <= MAX_UPDATES:
            raise FitsError("replace expects between 1 and 4 updates")
        names = set()
        plan = []
        total_blocks = 0
        for item in updates:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise FitsError("each update must be a (name, hdu_bytes) pair")
            name, hdu_bytes = item
            if not isinstance(name, str) or not name:
                raise FitsError("exposure name must be a non-empty string")
            if name in names:
                raise FitsError("each exposure name may appear at most once")
            if not isinstance(hdu_bytes, (bytes, bytearray, memoryview)):
                raise FitsError("hdu_bytes must be bytes-like data")
            hdu_bytes = bytes(hdu_bytes)
            if not hdu_bytes or len(hdu_bytes) % BLOCK:
                raise FitsError("replacement must be whole FITS blocks")
            names.add(name)
            plan.append((name, hdu_bytes))
            total_blocks += len(hdu_bytes) // BLOCK
        if total_blocks > MAX_BATCH_BLOCKS:
            raise FitsError("batch exceeds the 16 block shadow capacity")

        catalog, starts = self._scan_catalog()
        resolved = []
        for name, hdu_bytes in plan:
            matches = catalog.get(name)
            if not matches:
                raise FitsError(f"no exposure named {name!r}")
            if len(matches) > 1:
                raise FitsError(f"exposure name {name!r} is not unique")
            target = matches[0]
            if target.shape is None:
                raise FitsError(f"{name!r} is not a non-empty IMAGE extension")
            self._check_replacement(name, hdu_bytes, target)
            target_start = starts[target.index]
            block_count = len(hdu_bytes) // BLOCK
            target_blocks = (
                target.data_offset - target_start
                + target.padded_size) // BLOCK
            if block_count != target_blocks:
                raise FitsError(
                    "replacement must keep the exposure's total block count")
            resolved.append((name, hdu_bytes, target, target_start,
                             block_count))
        target_indices = [item[2].index for item in resolved]
        if len(set(target_indices)) != len(target_indices):
            raise FitsError("updates resolve to overlapping HDUs")
        return resolved, total_blocks

    def _check_replacement(self, name, hdu_bytes, target):
        stream = io.BytesIO(hdu_bytes)
        first_block = _read_exact_block(stream, BLOCK)
        first, fields, datasum_tokens, data_offset = _read_header_fields(
            stream, first_block)
        if first != "XTENSION" or fields.get("XTENSION") != "'IMAGE" or (
                number(fields, "PCOUNT"), number(fields, "GCOUNT")) != (0, 1):
            raise FitsError(f"replacement for {name!r} must be an IMAGE extension")
        depth = number(fields, "BITPIX")
        axes = number(fields, "NAXIS")
        if depth not in (16, 32) or axes != 2:
            raise FitsError("replacement must be a two-dimensional integer image")
        width = number(fields, "NAXIS1")
        height = number(fields, "NAXIS2")
        if (width, height) != target.shape:
            raise FitsError("replacement must keep the exposure shape")
        extname = fields.get("EXTNAME")
        if extname is None or not extname.startswith("'") or \
                extname[1:] != name:
            raise FitsError("replacement EXTNAME must match the exposure name")
        data_size = width * height * (depth // 8)
        padded_size = data_size + (-data_size % BLOCK)
        if data_offset + padded_size != len(hdu_bytes):
            raise FitsError(
                "replacement must contain exactly one complete IMAGE HDU")
        if len(datasum_tokens) != 1:
            raise FitsError("replacement must contain exactly one DATASUM card")
        expected = _parse_datasum_token(datasum_tokens[0])
        if expected is None:
            raise FitsError("replacement DATASUM is malformed")
        region = hdu_bytes[data_offset:data_offset + padded_size]
        if any(region[data_size:]):
            raise FitsError("replacement image padding must be zero")
        if _datasum_checksum(region) != expected:
            raise FitsError("replacement DATASUM does not verify")

    # -- commit machinery --------------------------------------------------

    def _reclaim_published(self):
        """Move a committed shadow version back into the primary blocks.

        All medium I/O happens outside :attr:`_state_lock`; the lock only ever
        guards the in-memory mapping swap, so a blocked writer cannot stall a
        reader whose medium reads are ready.
        """
        journal = self._journal
        if journal is None:
            return
        _, _, entries = journal
        spare_set = {spare for _, spare in entries}
        # Callers must close views older than the current version before the
        # next replace().  An old-version layout resolves every journal target
        # directly to its primary block; such a view cannot survive the
        # copy-back.  The current version maps those blocks into the spares.
        with self._state_lock:
            stale = [layout for layout in self._live_layouts
                     if not any(physical in spare_set
                                for physical in layout.mapping)]
        if stale:
            raise FitsError(
                "close views opened before the current version first")
        # Lock-free read of every shadow block before anything is overwritten.
        shadow_cache = {spare: self.medium.read_block(spare)
                        for _, spare in entries}
        # 1) Copy every shadow block back to its primary target.  The journal
        #    stays live, so snapshots opened meanwhile resolve the shadow
        #    version (spares) and never observe a half-copied primary region.
        for target, spare in entries:
            self.medium.write_block(target, shadow_cache[spare])

        with self._state_lock:
            # 2) Atomic in-memory publish of the new identity layout.  Every
            #    already-open view is moved off the spares in the same critical
            #    section, so by the time we return no live view references a
            #    spare block.
            for layout in list(self._live_layouts):
                mapping = list(layout.mapping)
                for target, spare in entries:
                    for logical, physical in enumerate(mapping):
                        if physical == target:
                            mapping[logical] = spare
                        elif physical == spare:
                            mapping[logical] = target
                layout.mapping = tuple(mapping)
            identity = _Layout(tuple(range(self.archive_blocks)))
            self._journal = None
            self._identity = identity

        # 3) Only now, with every target holding the new bytes and no live view
        #    pointing into the spare area, is it safe to drop the journal and
        #    zero the shadow blocks.  A crash here just replays on reopen.
        self._clear_journal()
        for _, spare in entries:
            self.medium.write_block(spare, bytes(BLOCK))

    def replace(self, updates):
        """Atomically apply a validated batch of exposure replacements."""
        with self._write_lock:
            # Validate before any media write, so a rejected batch always
            # performs zero writes even when a previous journal is still live.
            # The catalog is read through the identity mapping; names, shapes
            # and block counts are replacement invariants, so validating
            # against the primary bytes while a shadow version is published is
            # equivalent to validating after reclaim.
            resolved, _ = self._validate_updates(updates)

            # Reclaim any previous batch first.  This performs medium I/O
            # without holding _state_lock; the write lock above is the sole
            # writer exclusion.
            self._reclaim_published()

            spare_first = self.archive_blocks
            plan = []
            cursor = spare_first
            for name, hdu_bytes, target, target_start, block_count in resolved:
                if cursor + block_count > self.journal_index:
                    raise FitsError(
                        "batch shadow blocks would overwrite the journal")
                spare_blocks = tuple(range(cursor, cursor + block_count))
                cursor += block_count
                plan.append((target, target_start, block_count,
                             hdu_bytes, spare_blocks))
            entries = tuple(
                (target_start // BLOCK + offset, spare_blocks[offset])
                for _, target_start, block_count, _, spare_blocks in plan
                for offset in range(block_count))
            with self._state_lock:
                sequence = self._sequence + 1

            # Phase 1: shadow blocks, then the PREPARED journal.  None of these
            # writes changes any primary block, so readers keep the old version.
            for _, _, _, hdu_bytes, spare_blocks in plan:
                for offset, spare in enumerate(spare_blocks):
                    self.medium.write_block(
                        spare, hdu_bytes[offset * BLOCK:(offset + 1) * BLOCK])
            self._write_journal(JOURNAL_PREPARED, entries, sequence)

            # Phase 2: a single journal flip publishes the whole batch.  New
            # snapshots resolve either the old or the complete new version.
            self._write_journal(JOURNAL_COMMITTED, entries, sequence)
            with self._state_lock:
                self._journal = (JOURNAL_COMMITTED, sequence, entries)
                self._sequence = sequence
        return None


# ---------------------------------------------------------------------------
# Priority downlink: XOR-coded packets over three lanes, per-HDU delivery
# ---------------------------------------------------------------------------

DOWNLINK_LANES = 3
MAX_DOWNLINK_BLOCKS = 32
PHASE_PRIORITY = 0
PHASE_REST = 1
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


def _read_full_archive(source):
    """Read and structurally validate one complete, in-range FITS archive."""
    for attribute in ("read", "seek", "tell"):
        if not callable(getattr(source, attribute, None)):
            raise FitsError("source must support read/seek/tell")
    if source.tell() != 0:
        raise FitsError("source must be positioned at the start of the archive")

    buf = bytearray()
    while len(buf) <= MAX_DOWNLINK_BLOCKS * BLOCK:
        chunk = source.read(MAX_DOWNLINK_BLOCKS * BLOCK + 1 - len(buf))
        if not chunk:
            break
        if not isinstance(chunk, (bytes, bytearray)):
            raise FitsError("source.read must return bytes")
        buf.extend(chunk)
        if len(buf) > MAX_DOWNLINK_BLOCKS * BLOCK:
            raise FitsError("archive exceeds 32 FITS blocks")
    if not buf:
        raise FitsError("empty FITS archive")
    if len(buf) % BLOCK:
        raise FitsError("archive length must be a whole number of FITS blocks")
    if not any(buf):
        raise FitsError("archive contains no non-zero block")

    # Reuse the profile parser: every HDU must be structurally valid and the
    # stream must end exactly at the last HDU boundary.
    view = io.BytesIO(bytes(buf))
    entries = _scan_archive(view)
    if not entries or view.tell() != len(buf):
        raise FitsError("malformed or trailing data after the final HDU")

    sizes = []
    offset = 0
    for info in entries:
        # data_offset is the HDU's absolute data position; its start is the
        # running offset, so header plus padded data gives the whole HDU span.
        hdu_size = info.data_offset + info.padded_size - offset
        sizes.append(hdu_size)
        offset += hdu_size
    if offset != len(buf):
        raise FitsError("HDU spans do not cover the whole archive")
    if any(hdu_size % BLOCK or hdu_size <= 0 for hdu_size in sizes):
        raise FitsError("every HDU must occupy whole FITS blocks")
    if (len(buf) // BLOCK) % 2:
        raise FitsError(
            "the archive must span an even number of FITS blocks so both "
            "phase groups can occupy even block counts")
    return bytes(buf), tuple(sizes)


def _group_plan(group_bytes, phase, unit_offsets):
    """Build one phase's three lanes with a [3,2] half-block XOR code.

    The group is a stream of 1440-byte half-block units.  Lane 0 carries the
    even units directly, lane 1 the odd units directly and lane 2 the XOR of
    each consecutive unit pair.  Every HDU spans whole FITS blocks, hence an
    even number of half-blocks, so each pair lies inside a single HDU and no
    fragment ever crosses an HDU boundary.  Any two lanes reconstruct every
    half-block, and each lane bills exactly half of the group's bytes.
    """
    unit_count = len(group_bytes) // HALF_BLOCK
    if unit_count % 2:
        raise FitsError("each phase must span an even number of FITS blocks")
    units = [group_bytes[i * HALF_BLOCK:(i + 1) * HALF_BLOCK]
             for i in range(unit_count)]

    direct_slots = [[], [], []]
    for pair in range(unit_count // 2):
        left = 2 * pair
        right = left + 1
        for lane, position in ((0, left), (1, right)):
            payload = units[position]
            direct_slots[lane].append((
                (phase, (unit_offsets[position],), HALF_BLOCK,
                 hashlib.sha256(payload).hexdigest()),
                payload))
        offsets = (unit_offsets[left], unit_offsets[right])
        payload = bytes(a ^ b for a, b in zip(units[left], units[right]))
        direct_slots[2].append((
            (phase, offsets, HALF_BLOCK,
             hashlib.sha256(payload).hexdigest()),
            payload))
    return direct_slots


def make_downlink(source, priority):
    """Pack a complete FITS archive into three XOR-coded downlink lanes.

    ``priority`` is the set of HDU indices sent in phase 0; every other HDU
    goes to phase 1.  Returns ``(manifest, packets)`` where ``manifest`` is
    ``(sizes, slots)`` and ``packets`` holds one ordered payload list per
    lane.  Each lane's phase 0 and phase 1 traffic stays within half of the
    corresponding group's original byte count, and any two complete lanes
    reconstruct the whole archive byte for byte.
    """
    archive, sizes = _read_full_archive(source)
    hdu_count = len(sizes)

    try:
        priority_indices = list(priority)
    except TypeError as error:
        raise FitsError("priority must be an iterable of HDU indices") from error
    if not priority_indices:
        raise FitsError("the priority group must be non-empty")
    if any(not isinstance(index, int) or isinstance(index, bool)
           for index in priority_indices):
        raise FitsError("priority indices must be integers")
    if len(set(priority_indices)) != len(priority_indices):
        raise FitsError("priority indices must be distinct")
    if any(not 0 <= index < hdu_count for index in priority_indices):
        raise FitsError("priority index outside the archive's HDU range")
    if len(priority_indices) == hdu_count:
        raise FitsError("the non-priority group must be non-empty")
    priority_set = set(priority_indices)

    starts = []
    cursor = 0
    for hdu_size in sizes:
        starts.append(cursor)
        cursor += hdu_size

    phase_bytes = [bytearray(), bytearray()]
    # Absolute archive offset of each 1440-byte unit, in per-phase order.
    phase_starts = [[], []]
    for index, hdu_size in enumerate(sizes):
        phase = PHASE_PRIORITY if index in priority_set else PHASE_REST
        start = starts[index]
        phase_bytes[phase].extend(archive[start:start + hdu_size])
        phase_starts[phase].extend(
            start + unit * HALF_BLOCK
            for unit in range(hdu_size // HALF_BLOCK))

    lane_slots = [[], [], []]
    lane_packets = [[], [], []]
    for phase in (PHASE_PRIORITY, PHASE_REST):
        group = bytes(phase_bytes[phase])
        if not group or len(group) % (2 * HALF_BLOCK):
            raise FitsError(
                "each phase group must span an even number of FITS blocks")
        planned = _group_plan(group, phase, phase_starts[phase])
        billed = [0, 0, 0]
        for lane in range(DOWNLINK_LANES):
            for slot, payload in planned[lane]:
                lane_slots[lane].append(slot)
                lane_packets[lane].append(payload)
                billed[lane] += len(payload)
        if any(bill > len(group) // 2 for bill in billed):
            raise FitsError("lane payload exceeds the half-group budget")

    manifest = (sizes, tuple(tuple(lane) for lane in lane_slots))
    return manifest, [tuple(lane) for lane in lane_packets]


class DownlinkReceiver:
    """Reconstruct HDUs as soon as valid packets uniquely determine them.

    Packets are XOR equations over the archive's 1440-byte half-blocks: each
    accepted slot contributes one bit-mask equation per half-block it spans.
    Independent equations are kept in echelon form over GF(2); an HDU is
    deliverable exactly when each of its half-blocks lies in the equation
    span.  Bad packets never enter the system and cannot retract a delivery.
    """

    def __init__(self, manifest):
        self._sizes, self._slots = self._validate_manifest(manifest)
        total_bytes = sum(self._sizes)
        self._unit_count = total_bytes // HALF_BLOCK
        self._hdu_units = []
        cursor = 0
        for hdu_size in self._sizes:
            count = hdu_size // HALF_BLOCK
            self._hdu_units.append((cursor, count))
            cursor += count
        # Keep the (size, digest) lookup per lane/slot; equations are derived
        # directly from the manifest offsets at offer() time.
        self._slot_terms = [
            [(size, digest) for _, _, size, digest in lane]
            for lane in self._slots
        ]
        # Echelon rows: mask bit j means the equation involves half-block j.
        self._rows = []
        self._seen = {}

    def _validate_manifest(self, manifest):
        if not isinstance(manifest, (tuple, list)) or len(manifest) != 2:
            raise FitsError("manifest must be (sizes, slots)")
        raw_sizes, raw_slots = manifest
        if not isinstance(raw_sizes, (tuple, list)) or not raw_sizes:
            raise FitsError("manifest sizes must be a non-empty sequence")
        sizes = tuple(raw_sizes)
        if any(not isinstance(size, int) or size <= 0 or size % BLOCK
               for size in sizes):
            raise FitsError("every HDU size must be a positive block multiple")
        total = sum(sizes)
        if total <= 0 or total > MAX_DOWNLINK_BLOCKS * BLOCK:
            raise FitsError("manifest archive must fit in 32 FITS blocks")
        if not isinstance(raw_slots, (tuple, list)) or len(raw_slots) != 3:
            raise FitsError("manifest must describe exactly three lanes")
        slots = []
        for lane in raw_slots:
            if not isinstance(lane, (tuple, list)):
                raise FitsError("each lane's slots must form a sequence")
            lane_slots = []
            for slot in lane:
                if not isinstance(slot, (tuple, list)) or len(slot) != 4:
                    raise FitsError("each slot must be (phase, offsets, size, digest)")
                phase, offsets, size, digest = slot
                if phase not in (PHASE_PRIORITY, PHASE_REST):
                    raise FitsError("slot phase must be 0 or 1")
                if size not in (HALF_BLOCK, BLOCK):
                    raise FitsError("slot payload size must be 1440 or 2880")
                if not isinstance(offsets, (tuple, list)) or not 1 <= len(offsets) <= 3:
                    raise FitsError("a slot must reference one to three offsets")
                if len(set(offsets)) != len(offsets):
                    raise FitsError("slot offsets must be distinct")
                for offset in offsets:
                    if not isinstance(offset, int) or offset % size:
                        raise FitsError("offsets must be size-aligned integers")
                    if not 0 <= offset <= total - size:
                        raise FitsError("slot fragment lies outside the archive")
                    start = 0
                    inside = False
                    for hdu_size in sizes:
                        if start <= offset and offset + size <= start + hdu_size:
                            inside = True
                            break
                        start += hdu_size
                    if not inside:
                        raise FitsError(
                            "every fragment must stay inside a single HDU")
                if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
                    raise FitsError("digest must be a lowercase SHA-256 hex string")
                lane_slots.append((phase, tuple(offsets), size, digest))
            slots.append(tuple(lane_slots))
        return sizes, tuple(slots)

    def offer(self, lane, slot, payload):
        """Submit one packet; return ``accepted``, ``duplicate`` or ``bad``."""
        if not isinstance(lane, int) or isinstance(lane, bool) \
                or not 0 <= lane < DOWNLINK_LANES:
            return "bad"
        if not isinstance(slot, int) or isinstance(slot, bool) \
                or not 0 <= slot < len(self._slot_terms[lane]):
            return "bad"
        size, digest = self._slot_terms[lane][slot]
        offsets = self._slots[lane][slot][1]
        if not isinstance(payload, (bytes, bytearray, memoryview)) \
                or len(payload) != size:
            return "bad"
        payload = bytes(payload)
        if hashlib.sha256(payload).hexdigest() != digest:
            return "bad"

        key = (lane, slot)
        previous = self._seen.get(key)
        if previous is not None:
            return "duplicate" if previous == payload else "bad"
        self._seen[key] = payload

        # The payload covers size/1440 half-block positions.  For each
        # position its value is the XOR of the aligned fragment taken at
        # every listed offset, so one offset set becomes one GF(2) equation
        # over the corresponding global half-block units.
        positions = size // HALF_BLOCK
        for position in range(positions):
            value = int.from_bytes(
                payload[position * HALF_BLOCK:(position + 1) * HALF_BLOCK],
                "big")
            mask = 0
            for offset in offsets:
                mask |= 1 << ((offset + position * HALF_BLOCK)
                              // HALF_BLOCK)
            self._integrate(mask, value)
        return "accepted"

    def _integrate(self, mask, value):
        """Gaussian-eliminate one GF(2) equation into the independent rows.

        A row ``(row_mask, row_value)`` states that the XOR of every unit in
        the mask equals ``row_value``.  Rows keep distinct pivot units (the
        highest set bit), so reduction of any unit mask is deterministic.
        """
        while mask:
            pivot = mask.bit_length() - 1
            for row_mask, row_value in self._rows:
                if row_mask.bit_length() - 1 == pivot:
                    mask ^= row_mask
                    value ^= row_value
                    break
            else:
                self._rows.append((mask, value))
                return

    def _unit_value(self, unit):
        """Return the half-block's bytes once it lies in the equation span."""
        mask = 1 << unit
        value = 0
        while mask:
            pivot = mask.bit_length() - 1
            for row_mask, row_value in self._rows:
                if row_mask.bit_length() - 1 == pivot:
                    mask ^= row_mask
                    value ^= row_value
                    break
            else:
                return None
        return value.to_bytes(HALF_BLOCK, "big")

    def hdu(self, index):
        """Return the HDU's exact original bytes as soon as they are certain."""
        if not isinstance(index, int) or isinstance(index, bool) \
                or not 0 <= index < len(self._sizes):
            return None
        first, count = self._hdu_units[index]
        pieces = []
        for unit in range(first, first + count):
            value = self._unit_value(unit)
            if value is None:
                return None
            pieces.append(value)
        return b"".join(pieces)


# ---------------------------------------------------------------------------
# Compact, fault-locatable 4096-byte-page exposure volumes
# ---------------------------------------------------------------------------

VOLUME_PAGE_SIZE = 4096
TILE_PIXEL_SIZE = 64
MAX_VOLUME_EXPOSURES = 8
MAX_VOLUME_TILES = 256
MAX_VOLUME_MISSING = 256
MAX_EXPORT_PIXELS = 4096

VOLUME_MAGIC = b"FITSVOL1"
VOLUME_VERSION = 1
DIR_PAGE_MAGIC = b"FVD1"
TILE_FRAME_MAGIC = b"FTL1"

# Directory page: 10-byte prefix, 4-byte CRC, then payload.
DIR_PAGE_PREFIX = struct.Struct(">4sHHH")
DIR_PAGE_HEADER_SIZE = DIR_PAGE_PREFIX.size + 4
DIR_PAGE_PAYLOAD_SIZE = VOLUME_PAGE_SIZE - DIR_PAGE_HEADER_SIZE

# Logical directory header: magic, version, page size, exposure count,
# total tile count, present tile count, tile-area pages, volume pages,
# and the complete logical directory length (including its CRC).
VOLUME_DIR_HEADER = struct.Struct(">8sBHBHHIII")
TILE_RECORD = struct.Struct(">BBBBIHI")
TILE_FRAME_HEADER = struct.Struct(">4sBBHHI")

CODEC_RAW = 0
CODEC_PRED_VARINT_ZLIB = 1

TILE_OK = "ok"
TILE_MISSING = "missing"
TILE_UNREADABLE = "unreadable"

QUALITY_VALID = 0
QUALITY_BLANK = 1
QUALITY_MISSING = 2
QUALITY_UNREADABLE = 3

_TILE_PRESENT = 0
_TILE_COLLECTION_MISSING = 1


class _VolumeFormatError(FitsError):
    """Internal malformed-volume condition; callers map media faults."""


@dataclass(frozen=True)
class _PackedExposure:
    name: str
    width: int
    height: int
    depth: int
    blank: int | None
    scale_text: str
    zero_text: str
    scale: Fraction
    zero: Fraction
    raw: tuple[int, ...]


@dataclass(frozen=True)
class _ExposureMeta:
    name: str
    width: int
    height: int
    depth: int
    blank: int | None
    scale_text: str
    zero_text: str
    scale: Fraction
    zero: Fraction


@dataclass(frozen=True)
class _TileEntry:
    exposure_index: int
    tx: int
    ty: int
    status: int
    page_start: int
    frame_length: int
    frame_crc: int


@dataclass(frozen=True)
class _VolumeDirectory:
    exposures: tuple[_ExposureMeta, ...]
    tiles: tuple[_TileEntry, ...]
    tile_map: dict[tuple[str, int, int], _TileEntry]
    directory_pages: int
    tile_area_pages: int
    total_pages: int


def _is_strict_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _tile_grid_size(exposure):
    columns = (exposure.width + TILE_PIXEL_SIZE - 1) // TILE_PIXEL_SIZE
    rows = (exposure.height + TILE_PIXEL_SIZE - 1) // TILE_PIXEL_SIZE
    return columns, rows


def _tile_actual_size(exposure, tx, ty):
    x0 = tx * TILE_PIXEL_SIZE
    y0 = ty * TILE_PIXEL_SIZE
    return (min(TILE_PIXEL_SIZE, exposure.width - x0),
            min(TILE_PIXEL_SIZE, exposure.height - y0))


def _normalize_missing(missing):
    try:
        items = list(missing)
    except TypeError as error:
        raise FitsError("missing must be an iterable of tile coordinates") from error
    if len(items) > MAX_VOLUME_MISSING:
        raise FitsError("at most 256 missing tiles may be listed")

    normalized = []
    seen = set()
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise FitsError("each missing entry must be (name, tile column, tile row)")
        name, tx, ty = item
        if not isinstance(name, str) or not name:
            raise FitsError("missing exposure name must be a non-empty string")
        if not _is_strict_int(tx) or not _is_strict_int(ty):
            raise FitsError("tile coordinates must be integers")
        key = (name, tx, ty)
        if key in seen:
            raise FitsError("missing tile coordinates must be unique")
        seen.add(key)
        normalized.append(key)
    return tuple(normalized)


def _read_pack_source(source):
    for attribute in ("read", "seek", "tell"):
        if not callable(getattr(source, attribute, None)):
            raise FitsError("pack source must support read/seek/tell")
    try:
        if source.tell() != 0:
            raise FitsError("pack source must be positioned at zero")
    except OSError as error:
        raise FitsError("cannot determine source position") from error

    exposures = []
    for index in range(257):
        primed = source.read(BLOCK)
        if not primed:
            if index == 0:
                raise FitsError("empty FITS source")
            break
        if not isinstance(primed, (bytes, bytearray, memoryview)):
            raise FitsError("source.read must return bytes")
        if len(primed) != BLOCK:
            block = bytes(primed) + _read_exact_block(
                source, BLOCK - len(primed))
        else:
            block = bytes(primed)

        # A zero block is the conventional end of an archive's padding.
        if not any(block):
            break
        if index == 256:
            raise FitsError("FITS archive exceeds 256 HDUs")

        first, fields, datasum_tokens, data_offset = _read_header_fields(
            source, block)
        info = _hdu_info(index, first, fields, datasum_tokens, data_offset)
        if info.shape is None:
            # Empty HDUs are supported by exposures() but are not volume tiles.
            continue

        try:
            region = _read_region(source, info.padded_size)
        except _TruncatedRegion as error:
            raise FitsError("truncated FITS image data") from error
        region = bytes(region)
        if any(region[info.data_size:]):
            raise FitsError("nonzero FITS image padding")

        code = ">h" if info.depth == 16 else ">i"
        raw = tuple(value for value, in struct.iter_unpack(
            code, region[:info.data_size]))
        scale_text = fields.get("BSCALE", "1")
        zero_text = fields.get("BZERO", "0")
        try:
            scale = Fraction(scale_text.replace("D", "E"))
            zero = Fraction(zero_text.replace("D", "E"))
        except (ValueError, ZeroDivisionError) as error:
            raise FitsError("invalid FITS scaling parameter") from error

        exposures.append(_PackedExposure(
            name=info.name,
            width=info.shape[0],
            height=info.shape[1],
            depth=info.depth,
            blank=info.blank,
            scale_text=scale_text,
            zero_text=zero_text,
            scale=scale,
            zero=zero,
            raw=raw,
        ))
    return tuple(exposures)


# ---------------------------------------------------------------------------
# Lossless tile codec: a two-dimensional predictor followed by zigzag
# LEB128 integers and zlib.  Random/incompressible tiles fall back to raw
# signed integer bytes.
# ---------------------------------------------------------------------------

def _zigzag_encode(value):
    return 2 * value if value >= 0 else -2 * value - 1


def _zigzag_decode(value):
    if value & 1:
        return -((value + 1) // 2)
    return value // 2


def _uleb128_encode(value):
    encoded = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            encoded.append(byte | 0x80)
        else:
            encoded.append(byte)
            return bytes(encoded)


def _uleb128_decode(data, position):
    result = 0
    shift = 0
    while True:
        if position >= len(data) or shift > 70:
            raise ValueError("truncated or invalid LEB128 integer")
        byte = data[position]
        position += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, position
        shift += 7


def _encode_predicted_payload(values, width, height):
    encoded = []
    for y in range(height):
        for x in range(width):
            index = y * width + x
            value = values[index]
            if y == 0 and x == 0:
                predictor = 0
            elif y == 0:
                predictor = values[index - 1]
            elif x == 0:
                predictor = values[index - width]
            else:
                predictor = (values[index - 1]
                             + values[index - width]
                             - values[index - width - 1])
            residual = value - predictor
            encoded.append(_uleb128_encode(_zigzag_encode(residual)))
    return zlib.compress(b"".join(encoded), 9)


def _decode_predicted_payload(payload, width, height, depth):
    data = zlib.decompress(payload)
    values = []
    position = 0
    minimum = -(1 << (depth - 1))
    maximum = (1 << (depth - 1)) - 1

    for y in range(height):
        for x in range(width):
            zigzag, position = _uleb128_decode(data, position)
            residual = _zigzag_decode(zigzag)
            index = len(values)
            if y == 0 and x == 0:
                predictor = 0
            elif y == 0:
                predictor = values[index - 1]
            elif x == 0:
                predictor = values[index - width]
            else:
                predictor = (values[index - 1]
                             + values[index - width]
                             - values[index - width - 1])
            value = predictor + residual
            if not minimum <= value <= maximum:
                raise ValueError("decoded pixel outside FITS integer range")
            values.append(value)
    if position != len(data):
        raise ValueError("trailing bytes in predicted tile payload")
    return tuple(values)


def _encode_tile_frame(depth, width, height, values):
    count = width * height
    code = "h" if depth == 16 else "i"
    raw_payload = struct.pack(">" + str(count) + code, *values)
    predicted_payload = _encode_predicted_payload(values, width, height)
    if len(predicted_payload) < len(raw_payload):
        codec = CODEC_PRED_VARINT_ZLIB
        payload = predicted_payload
    else:
        codec = CODEC_RAW
        payload = raw_payload

    prefix = TILE_FRAME_HEADER.pack(
        TILE_FRAME_MAGIC, codec, depth, width, height, len(payload))
    crc = zlib.crc32(prefix + payload) & U32_MASK
    frame = prefix + payload + struct.pack(">I", crc)
    return frame, crc


def _decode_tile_frame(frame, exposure, entry, width, height):
    minimum_length = TILE_FRAME_HEADER.size + 4
    if len(frame) < minimum_length:
        raise _VolumeFormatError("tile frame is too short")
    (magic, codec, depth, frame_width, frame_height,
     payload_length) = TILE_FRAME_HEADER.unpack_from(frame, 0)
    if magic != TILE_FRAME_MAGIC:
        raise _VolumeFormatError("bad tile frame magic")
    if depth != exposure.depth or frame_width != width or frame_height != height:
        raise _VolumeFormatError("tile frame dimensions do not match directory")
    expected_length = TILE_FRAME_HEADER.size + payload_length + 4
    if len(frame) != expected_length:
        raise _VolumeFormatError("tile frame length mismatch")

    stored_crc = struct.unpack_from(">I", frame, expected_length - 4)[0]
    if stored_crc != entry.frame_crc:
        raise _VolumeFormatError("tile directory CRC mismatch")
    if (zlib.crc32(frame[:-4]) & U32_MASK) != stored_crc:
        raise _VolumeFormatError("tile frame CRC mismatch")

    payload_start = TILE_FRAME_HEADER.size
    payload = frame[payload_start:payload_start + payload_length]
    count = width * height
    if codec == CODEC_RAW:
        code = "h" if depth == 16 else "i"
        values = struct.unpack(">" + str(count) + code, payload)
    elif codec == CODEC_PRED_VARINT_ZLIB:
        values = _decode_predicted_payload(payload, width, height, depth)
    else:
        raise _VolumeFormatError("unknown tile codec")
    if len(values) != count:
        raise _VolumeFormatError("tile pixel count mismatch")
    return values


def _encode_directory(exposures, entries, tile_area_pages, total_pages):
    body = bytearray(VOLUME_DIR_HEADER.size)

    for exposure in exposures:
        name_bytes = exposure.name.encode("ascii")
        if len(name_bytes) > 0xFFFF:
            raise FitsError("exposure name is too long")
        body += struct.pack(">H", len(name_bytes))
        body += name_bytes
        body += struct.pack(">HHB", exposure.width, exposure.height,
                            exposure.depth)
        if exposure.blank is None:
            body.append(0)
        else:
            body.append(1)
            body += struct.pack(">i", exposure.blank)
        for token in (exposure.scale_text, exposure.zero_text):
            token_bytes = token.encode("ascii")
            if len(token_bytes) > 0xFFFF:
                raise FitsError("FITS scaling token is too long")
            body += struct.pack(">H", len(token_bytes))
            body += token_bytes

    present_count = sum(entry.status == _TILE_PRESENT for entry in entries)
    for entry in entries:
        body += TILE_RECORD.pack(
            entry.exposure_index, entry.tx, entry.ty, entry.status,
            entry.page_start, entry.frame_length, entry.frame_crc)

    directory_length = len(body) + 4
    VOLUME_DIR_HEADER.pack_into(
        body, 0, VOLUME_MAGIC, VOLUME_VERSION, VOLUME_PAGE_SIZE,
        len(exposures), len(entries), present_count, tile_area_pages,
        total_pages, directory_length)
    crc = zlib.crc32(bytes(body)) & U32_MASK
    body += struct.pack(">I", crc)
    return bytes(body)


def _wrap_directory_pages(directory_bytes):
    chunks = [
        directory_bytes[start:start + DIR_PAGE_PAYLOAD_SIZE]
        for start in range(0, len(directory_bytes), DIR_PAGE_PAYLOAD_SIZE)
    ]
    pages = []
    for index, chunk in enumerate(chunks):
        prefix = DIR_PAGE_PREFIX.pack(
            DIR_PAGE_MAGIC, index, len(chunks), len(chunk))
        crc = zlib.crc32(prefix + chunk) & U32_MASK
        page = bytearray(VOLUME_PAGE_SIZE)
        page[0:len(prefix)] = prefix
        struct.pack_into(">I", page, DIR_PAGE_PREFIX.size, crc)
        page[DIR_PAGE_HEADER_SIZE:DIR_PAGE_HEADER_SIZE + len(chunk)] = chunk
        pages.append(bytes(page))
    return pages


def _decode_directory_page(page):
    if not isinstance(page, (bytes, bytearray, memoryview)):
        raise _VolumeFormatError("directory page must be bytes")
    page = bytes(page)
    if len(page) != VOLUME_PAGE_SIZE:
        raise _VolumeFormatError("directory page has an unexpected size")
    magic, index, page_count, payload_length = DIR_PAGE_PREFIX.unpack_from(page)
    if magic != DIR_PAGE_MAGIC:
        raise _VolumeFormatError("bad directory page magic")
    if not 1 <= page_count <= 256 or not 0 <= index < page_count:
        raise _VolumeFormatError("invalid directory page index")
    if payload_length > DIR_PAGE_PAYLOAD_SIZE:
        raise _VolumeFormatError("directory payload too large")
    crc = struct.unpack_from(">I", page, DIR_PAGE_PREFIX.size)[0]
    payload = page[DIR_PAGE_HEADER_SIZE:
                   DIR_PAGE_HEADER_SIZE + payload_length]
    if (zlib.crc32(page[:DIR_PAGE_PREFIX.size] + payload) & U32_MASK) != crc:
        raise _VolumeFormatError("directory page CRC mismatch")
    return index, page_count, payload


def _decode_directory_bytes(data, medium_page_count, directory_page_count):
    if len(data) < VOLUME_DIR_HEADER.size:
        raise _VolumeFormatError("directory is too short")
    (magic, version, page_size, exposure_count, tile_total, present_count,
     tile_area_pages, total_pages, directory_length) = (
        VOLUME_DIR_HEADER.unpack_from(data, 0))
    if magic != VOLUME_MAGIC or version != VOLUME_VERSION:
        raise _VolumeFormatError("bad volume directory magic/version")
    if page_size != VOLUME_PAGE_SIZE:
        raise _VolumeFormatError("unsupported volume page size")
    if directory_length != len(data):
        raise _VolumeFormatError("directory length mismatch")
    if (zlib.crc32(data[:-4]) & U32_MASK) != struct.unpack_from(">I", data,
                                                                len(data) - 4)[0]:
        raise _VolumeFormatError("directory CRC mismatch")
    if total_pages != medium_page_count:
        raise _VolumeFormatError("medium page count does not match directory")
    if not 1 <= exposure_count <= MAX_VOLUME_EXPOSURES:
        raise _VolumeFormatError("invalid exposure count")
    if not 1 <= tile_total <= MAX_VOLUME_TILES:
        raise _VolumeFormatError("invalid tile count")
    if total_pages != 2 * directory_page_count + tile_area_pages:
        raise _VolumeFormatError("directory layout is inconsistent")

    position = VOLUME_DIR_HEADER.size
    exposures = []
    for exposure_index in range(exposure_count):
        name_length = struct.unpack_from(">H", data, position)[0]
        position += 2
        name = data[position:position + name_length].decode("ascii")
        position += name_length
        width, height, depth = struct.unpack_from(">HHB", data, position)
        position += 5
        has_blank = data[position]
        position += 1
        blank = None
        if has_blank:
            blank = struct.unpack_from(">i", data, position)[0]
            position += 4
        scale_length = struct.unpack_from(">H", data, position)[0]
        position += 2
        scale_text = data[position:position + scale_length].decode("ascii")
        position += scale_length
        zero_length = struct.unpack_from(">H", data, position)[0]
        position += 2
        zero_text = data[position:position + zero_length].decode("ascii")
        position += zero_length
        if depth not in (16, 32) or width <= 0 or height <= 0:
            raise _VolumeFormatError("invalid exposure metadata")
        if blank is not None and not (
                -(1 << (depth - 1)) <= blank < (1 << (depth - 1))):
            raise _VolumeFormatError("invalid BLANK value")
        try:
            scale = Fraction(scale_text.replace("D", "E"))
            zero = Fraction(zero_text.replace("D", "E"))
        except (ValueError, ZeroDivisionError) as error:
            raise _VolumeFormatError("invalid scaling in directory") from error
        exposures.append(_ExposureMeta(
            name=name, width=width, height=height, depth=depth, blank=blank,
            scale_text=scale_text, zero_text=zero_text, scale=scale, zero=zero))

    if len({exposure.name for exposure in exposures}) != len(exposures):
        raise _VolumeFormatError("duplicate exposure names in directory")

    tiles = []
    tile_map = {}
    actual_present = 0
    tile_start = directory_page_count
    tile_end = directory_page_count + tile_area_pages
    for _ in range(tile_total):
        entry = _TileEntry(*TILE_RECORD.unpack_from(data, position))
        position += TILE_RECORD.size
        if not 0 <= entry.exposure_index < exposure_count:
            raise _VolumeFormatError("tile exposure index out of range")
        exposure = exposures[entry.exposure_index]
        columns, rows = _tile_grid_size(exposure)
        if not (0 <= entry.tx < columns and 0 <= entry.ty < rows):
            raise _VolumeFormatError("tile coordinate outside exposure")
        key = (exposure.name, entry.tx, entry.ty)
        if key in tile_map:
            raise _VolumeFormatError("duplicate tile in directory")
        if entry.status == _TILE_COLLECTION_MISSING:
            if (entry.page_start != 0 or entry.frame_length != 0
                    or entry.frame_crc != 0):
                raise _VolumeFormatError("missing tile has storage records")
        elif entry.status == _TILE_PRESENT:
            actual_present += 1
            if entry.frame_length < TILE_FRAME_HEADER.size + 4:
                raise _VolumeFormatError("present tile frame is empty")
            frame_pages = (entry.frame_length + VOLUME_PAGE_SIZE - 1
                           ) // VOLUME_PAGE_SIZE
            if (entry.page_start < tile_start
                    or entry.page_start + frame_pages > tile_end):
                raise _VolumeFormatError("tile page range outside tile area")
        else:
            raise _VolumeFormatError("unknown tile status")
        tiles.append(entry)
        tile_map[key] = entry

    if position != len(data) - 4 or actual_present != present_count:
        raise _VolumeFormatError("directory records are inconsistent")

    return _VolumeDirectory(
        exposures=tuple(exposures), tiles=tuple(tiles), tile_map=tile_map,
        directory_pages=directory_page_count,
        tile_area_pages=tile_area_pages, total_pages=total_pages)


def pack_volume(source, missing):
    """Pack complete integer FITS exposures into a self-describing page volume.

    The returned ``bytes`` is a sequence of contiguous 4096-byte medium pages.
    Each present tile owns a disjoint, page-aligned frame run; two CRC-protected
    directory copies bracket the tile area.  A single bad page therefore either
    loses one tile frame or is absorbed by the redundant directory copy.
    """
    missing_keys = _normalize_missing(missing)
    exposures = _read_pack_source(source)

    if not 1 <= len(exposures) <= MAX_VOLUME_EXPOSURES:
        raise FitsError("volume must contain between 1 and 8 exposures")
    names = [exposure.name for exposure in exposures]
    if len(set(names)) != len(names):
        raise FitsError("volume exposure names must be unique")
    exposure_by_name = {exposure.name: exposure for exposure in exposures}

    grid_sizes = {}
    total_tiles = 0
    for exposure in exposures:
        columns, rows = _tile_grid_size(exposure)
        grid_sizes[exposure.name] = (columns, rows)
        total_tiles += columns * rows
    if total_tiles > MAX_VOLUME_TILES:
        raise FitsError("volume may contain at most 256 tiles")

    missing_set = set(missing_keys)
    for name, tx, ty in missing_keys:
        exposure = exposure_by_name.get(name)
        if exposure is None:
            raise FitsError(f"missing entry names unknown exposure {name!r}")
        columns, rows = grid_sizes[name]
        if not (0 <= tx < columns and 0 <= ty < rows):
            raise FitsError(
                f"missing tile coordinate ({tx},{ty}) outside {name} grid")

    plans = []
    for exposure_index, exposure in enumerate(exposures):
        columns, rows = grid_sizes[exposure.name]
        for ty in range(rows):
            for tx in range(columns):
                if (exposure.name, tx, ty) in missing_set:
                    entry = _TileEntry(
                        exposure_index, tx, ty,
                        _TILE_COLLECTION_MISSING, 0, 0, 0)
                    plans.append((entry, b""))
                    continue

                width, height = _tile_actual_size(exposure, tx, ty)
                x0 = tx * TILE_PIXEL_SIZE
                y0 = ty * TILE_PIXEL_SIZE
                values = []
                for row in range(height):
                    y = y0 + row
                    start = y * exposure.width + x0
                    values.extend(exposure.raw[start:start + width])
                frame, frame_crc = _encode_tile_frame(
                    exposure.depth, width, height, values)
                entry = _TileEntry(
                    exposure_index, tx, ty, _TILE_PRESENT,
                    0, len(frame), frame_crc)
                plans.append((entry, frame))

    # The fixed-size tile records make the preliminary and final directory
    # exactly the same length, so the directory page count is stable.
    preliminary_directory = _encode_directory(exposures, [entry for entry, _ in plans],
                                              0, 0)
    directory_pages = (
        (len(preliminary_directory) + DIR_PAGE_PAYLOAD_SIZE - 1)
        // DIR_PAGE_PAYLOAD_SIZE)

    final_entries = []
    tile_blocks = []
    cursor = directory_pages
    tile_area_pages = 0
    for entry, frame in plans:
        if entry.status == _TILE_COLLECTION_MISSING:
            final_entries.append(entry)
            tile_blocks.append(b"")
            continue
        frame_pages = (len(frame) + VOLUME_PAGE_SIZE - 1) // VOLUME_PAGE_SIZE
        page_start = cursor
        final_entries.append(replace(entry, page_start=page_start))
        block = frame + b"\x00" * (frame_pages * VOLUME_PAGE_SIZE - len(frame))
        tile_blocks.append(block)
        cursor += frame_pages
        tile_area_pages += frame_pages

    total_pages = cursor + directory_pages
    directory_bytes = _encode_directory(
        exposures, final_entries, tile_area_pages, total_pages)
    actual_directory_pages = (
        (len(directory_bytes) + DIR_PAGE_PAYLOAD_SIZE - 1)
        // DIR_PAGE_PAYLOAD_SIZE)
    if actual_directory_pages != directory_pages:
        raise FitsError("internal directory page allocation error")
    directory_pages_bytes = _wrap_directory_pages(directory_bytes)
    if len(directory_pages_bytes) != directory_pages:
        raise FitsError("internal directory page wrapping error")

    volume = bytearray()
    for page in directory_pages_bytes:
        volume.extend(page)
    for block in tile_blocks:
        volume.extend(block)
    # Identical redundant directory copy at the end of the medium.
    for page in directory_pages_bytes:
        volume.extend(page)

    if len(volume) != total_pages * VOLUME_PAGE_SIZE:
        raise FitsError("internal volume length error")
    return bytes(volume)


class ExposureVolume:
    """Random access to a packed :func:`pack_volume` page medium.

    The medium only needs ``page_count`` and ``read_page(index)``.  A failing
    or corrupted page is isolated to its own tile frame or to one directory
    copy; at most one previously readable tile becomes unreadable per use.
    """

    def __init__(self, medium):
        self.medium = medium
        page_count = getattr(medium, "page_count", None)
        if callable(page_count):
            page_count = page_count()
        if not _is_strict_int(page_count) or page_count <= 0:
            raise FitsError("medium must provide a positive integer page_count")
        if not callable(getattr(medium, "read_page", None)):
            raise FitsError("medium must provide read_page(index)")
        self.page_count = page_count
        self._directory = self._open_directory()
        self._exposures = {
            exposure.name: exposure for exposure in self._directory.exposures}

    def _read_page(self, index):
        page = self.medium.read_page(index)
        if isinstance(page, (bytes, bytearray, memoryview)):
            page = bytes(page)
        else:
            raise OSError("read_page must return a page of bytes")
        if len(page) != VOLUME_PAGE_SIZE:
            raise OSError("read_page returned an unexpected page size")
        return page

    def _read_directory_copy(self, start, page_count, first_page=None,
                             first_relative_index=0):
        payloads = []
        for relative_index in range(page_count):
            if (first_page is not None
                    and relative_index == first_relative_index):
                page = first_page
            else:
                page = self._read_page(start + relative_index)
            index, count, payload = _decode_directory_page(page)
            if index != relative_index or count != page_count:
                raise _VolumeFormatError("directory page sequence mismatch")
            payloads.append(payload)
        return _decode_directory_bytes(
            b"".join(payloads), self.page_count, page_count)

    def _open_directory(self):
        # Preferred copy starts at page zero.  Reading only its first page is
        # enough to learn the number of directory pages in the common case.
        try:
            first_page = self._read_page(0)
            _, directory_page_count, _ = _decode_directory_page(first_page)
            return self._read_directory_copy(
                0, directory_page_count, first_page=first_page,
                first_relative_index=0)
        except Exception as primary_error:
            primary_failure = primary_error

        # The redundant copy ends at the final medium page.  Its last page
        # carries the same page count and can locate the whole copy.
        try:
            last_page = self._read_page(self.page_count - 1)
            last_index, directory_page_count, _ = _decode_directory_page(last_page)
            if last_index != directory_page_count - 1:
                raise _VolumeFormatError("backup directory last page index mismatch")
            backup_start = self.page_count - directory_page_count
            return self._read_directory_copy(
                backup_start, directory_page_count, first_page=last_page,
                first_relative_index=directory_page_count - 1)
        except Exception as backup_error:
            raise FitsError(
                "volume directory could not be read from either copy"
            ) from backup_error

    def _validate_tile_coordinates(self, exposure, tx, ty):
        if not _is_strict_int(tx) or not _is_strict_int(ty):
            raise FitsError("tile coordinates must be integers")
        columns, rows = _tile_grid_size(exposure)
        if not 0 <= tx < columns or not 0 <= ty < rows:
            raise FitsError("tile coordinates are outside the exposure")

    def _load_tile(self, entry, exposure):
        if entry.status == _TILE_COLLECTION_MISSING:
            return TILE_MISSING, None
        try:
            frame_data = bytearray()
            frame_pages = (entry.frame_length + VOLUME_PAGE_SIZE - 1
                          ) // VOLUME_PAGE_SIZE
            for offset in range(frame_pages):
                frame_data.extend(self._read_page(entry.page_start + offset))
            frame = bytes(frame_data[:entry.frame_length])
            width, height = _tile_actual_size(exposure, entry.tx, entry.ty)
            values = _decode_tile_frame(frame, exposure, entry, width, height)
            return TILE_OK, values
        except Exception:
            # OSError from a failed medium read, corrupted page contents,
            # checksum failure or codec failure all isolate this one tile.
            return TILE_UNREADABLE, None

    def tile(self, name, tx, ty):
        """Return ``(status, pixels)`` for one 64-by-64 tile.

        ``status`` is ``ok``, ``missing`` (known absent at collection time)
        or ``unreadable`` (a damaged medium page prevented recovery).  For
        ``ok`` tiles, ``pixels`` is a row-major tuple of exact physical
        ``Fraction`` values, with original ``BLANK`` samples as ``None``.
        """
        exposure = self._exposures.get(name)
        if exposure is None:
            raise FitsError(f"unknown exposure {name!r}")
        self._validate_tile_coordinates(exposure, tx, ty)
        entry = self._directory.tile_map[(name, tx, ty)]
        status, raw_values = self._load_tile(entry, exposure)

        if status == TILE_MISSING:
            return TILE_MISSING, None
        if status == TILE_UNREADABLE:
            return TILE_UNREADABLE, None

        pixels = tuple(
            None if exposure.blank is not None and raw == exposure.blank
            else exposure.zero + raw * exposure.scale
            for raw in raw_values)
        return TILE_OK, pixels

    def export(self, name, window, max_lost):
        """Export one rectangular selection as a two-HDU FITS byte string.

        The primary HDU keeps the source bit depth and scaling and contains
        original raw values; non-valid positions use the selected ``BLANK``.
        The ``QUALITY`` extension stores 0/1/2/3 per pixel.  Raises
        :class:`FitsError` for invalid parameters or when the number of
        pixels in collection-missing/unreadable tiles exceeds ``max_lost``.
        """
        exposure = self._exposures.get(name)
        if exposure is None:
            raise FitsError(f"unknown exposure {name!r}")

        try:
            x, y, width, height = window
        except (TypeError, ValueError) as error:
            raise FitsError("window must be (x, y, width, height)") from error
        if not all(_is_strict_int(value) for value in (x, y, width, height)):
            raise FitsError("window coordinates must be integers")
        if width <= 0 or height <= 0 or width * height > MAX_EXPORT_PIXELS:
            raise FitsError("window must be positive and contain at most 4096 pixels")
        if x < 0 or y < 0 or x + width > exposure.width or y + height > exposure.height:
            raise FitsError("window must be fully inside the exposure")
        if not _is_strict_int(max_lost) or not 0 <= max_lost <= width * height:
            raise FitsError("max_lost must be an integer from zero to the pixel count")

        quality = bytearray(width * height)
        main_raw = [0] * (width * height)
        valid_raw_values = set()
        tile_cache = {}
        lost_pixels = 0

        for row in range(height):
            absolute_y = y + row
            ty = absolute_y // TILE_PIXEL_SIZE
            local_y = absolute_y - ty * TILE_PIXEL_SIZE
            for column in range(width):
                absolute_x = x + column
                tx = absolute_x // TILE_PIXEL_SIZE
                local_x = absolute_x - tx * TILE_PIXEL_SIZE
                index = row * width + column
                tile_key = (tx, ty)
                if tile_key not in tile_cache:
                    entry = self._directory.tile_map[(name, tx, ty)]
                    tile_cache[tile_key] = self._load_tile(entry, exposure)
                status, raw_values = tile_cache[tile_key]

                if status == TILE_MISSING:
                    quality[index] = QUALITY_MISSING
                    lost_pixels += 1
                elif status == TILE_UNREADABLE:
                    quality[index] = QUALITY_UNREADABLE
                    lost_pixels += 1
                else:
                    tile_width, _ = _tile_actual_size(exposure, tx, ty)
                    local_index = local_y * tile_width + local_x
                    raw_value = raw_values[local_index]
                    if exposure.blank is not None and raw_value == exposure.blank:
                        quality[index] = QUALITY_BLANK
                        main_raw[index] = exposure.blank
                    else:
                        quality[index] = QUALITY_VALID
                        main_raw[index] = raw_value
                        valid_raw_values.add(raw_value)

        if lost_pixels > max_lost:
            raise FitsError(
                f"selection has {lost_pixels} unavailable tile pixels, "
                f"exceeding max_lost={max_lost}")

        if exposure.blank is not None:
            blank_value = exposure.blank
        else:
            blank_value = _choose_unused_blank(exposure.depth, valid_raw_values)

        for index, quality_value in enumerate(quality):
            if quality_value in (QUALITY_MISSING, QUALITY_UNREADABLE):
                main_raw[index] = blank_value
            elif quality_value == QUALITY_BLANK:
                # The source BLANK code is the volume's BLANK code.
                main_raw[index] = exposure.blank if exposure.blank is not None else blank_value

        main_payload = struct.pack(
            ">" + str(width * height) + ("h" if exposure.depth == 16 else "i"),
            *main_raw)
        quality_payload = struct.pack(
            ">" + str(width * height) + "h", *quality)

        primary_hdu = _build_volume_fits_hdu(
            first=True, name=None, width=width, height=height,
            depth=exposure.depth, payload=main_payload,
            extra_cards=(
                ("BSCALE", exposure.scale_text),
                ("BZERO", exposure.zero_text),
                ("BLANK", str(blank_value)),
            ))
        quality_hdu = _build_volume_fits_hdu(
            first=False, name="QUALITY", width=width, height=height,
            depth=16, payload=quality_payload, extra_cards=())
        return primary_hdu + quality_hdu


def _choose_unused_blank(depth, valid_values):
    low = -(1 << (depth - 1))
    high = (1 << (depth - 1)) - 1
    for candidate in (low, high):
        if candidate not in valid_values:
            return candidate
    for candidate in range(low, high + 1):
        if candidate not in valid_values:
            return candidate
    raise FitsError("cannot choose a non-conflicting BLANK value")


def _fits_card(key, value):
    card = f"{key:<8}= {value}".encode("ascii")
    if len(card) > BLOCK:
        raise FitsError("FITS card is too long")
    return card.ljust(80)


def _fits_string_card(key, value):
    escaped = value.replace("'", "''")
    return _fits_card(key, "'" + escaped + "'")


def _build_volume_fits_hdu(*, first, name, width, height, depth, payload,
                           extra_cards):
    data_size = width * height * (depth // 8)
    if len(payload) != data_size:
        raise FitsError("internal FITS payload size error")
    padding = b"\x00" * (-data_size % BLOCK)
    padded_data = payload + padding
    datasum = _datasum_checksum(padded_data)

    cards = []
    if first:
        cards.append(_fits_card("SIMPLE", "T"))
        cards.append(_fits_card("EXTEND", "T"))
    else:
        cards.append(_fits_card("XTENSION", "'IMAGE'"))
        cards.append(_fits_card("PCOUNT", 0))
        cards.append(_fits_card("GCOUNT", 1))
        if name is not None:
            cards.append(_fits_string_card("EXTNAME", name))

    cards.append(_fits_card("BITPIX", depth))
    cards.append(_fits_card("NAXIS", 2))
    cards.append(_fits_card("NAXIS1", width))
    cards.append(_fits_card("NAXIS2", height))
    for key, value in extra_cards:
        cards.append(_fits_card(key, value))
    cards.append(_fits_card("DATASUM", str(datasum)))
    cards.append(b"END".ljust(80))

    header = b"".join(cards)
    header = header.ljust(((len(header) + BLOCK - 1) // BLOCK) * BLOCK)
    return header + padded_data


# ---------------------------------------------------------------------------
# Fixed-capacity observation spool with two-party release receipts
# ---------------------------------------------------------------------------

SPOOL_CONTROL_BLOCKS = 4
SPOOL_MIN_DATA_BLOCKS = 12
SPOOL_MAX_DATA_BLOCKS = 64
SPOOL_MIN_HDU_BLOCKS = 2
SPOOL_MAX_HDU_BLOCKS = 6
SPOOL_META_MAGIC = b"FITSPOOL"
SPOOL_JOURNAL_MAGIC = b"FITSPJL1"
SPOOL_FORMAT = 1
SPOOL_CRC_OFFSET = BLOCK - 4
# Metadata header: magic(8) version(B) slot(B) entry_count(H) generation(I)
# high_sequence(Q) = 24 bytes.
SPOOL_META_HEAD = struct.Struct(">8sBBHIQ")
# One directory entry: sequence(Q) start(I) count(H) acks(B) reserved(B).
SPOOL_ENTRY = struct.Struct(">QIHBB")
SPOOL_META_CAP = (SPOOL_CRC_OFFSET - SPOOL_META_HEAD.size) // SPOOL_ENTRY.size
# Compaction journal header: magic(8) pair_count(H) entry_count(H)
# target_generation(I) reserved(I) = 20 bytes.  Replayable relocation pairs
# (src(I) dst(I) crc(I)) are followed by the intended final directory entries
# (same layout as SPOOL_ENTRY), so recovery never infers layout from moves.
SPOOL_JOURNAL_HEAD = struct.Struct(">8sHHII")
SPOOL_JOURNAL_PAIR = struct.Struct(">III")
SPOOL_JOURNAL_PAIR_CAP = 64
SPOOL_JOURNAL_ENTRY_CAP = (
    (SPOOL_CRC_OFFSET - SPOOL_JOURNAL_HEAD.size
     - SPOOL_JOURNAL_PAIR_CAP * SPOOL_JOURNAL_PAIR.size)
    // SPOOL_ENTRY.size)
SCIENCE = "science"
AUDIT = "audit"
_SPOOL_PARTIES = (SCIENCE, AUDIT)
_ACK_BITS = {SCIENCE: 1, AUDIT: 2}
_DIGEST_HEX_RE = re.compile(r"[0-9a-f]{64}")
_MAX_SEQ = (1 << 63) - 1


@dataclass
class _SpoolEntry:
    """In-memory directory record for one stored original."""

    seq: int
    start: int
    count: int
    acks: int = 0


class _SpoolPlanBlocked(Exception):
    """Pinned (currently being read) blocks leave no feasible pack layout."""


def _is_spool_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_spool_hdu(hdu):
    """Validate one complete, non-empty integer IMAGE extension for the spool.

    Returns the canonical ``bytes`` plus its block count.  Mirrors the FITS
    shape, bit-width, header, zero-padding and single valid DATASUM limits.
    """
    if not isinstance(hdu, (bytes, bytearray, memoryview)):
        raise FitsError("hdu must be bytes-like data")
    data = bytes(hdu)
    if not data or len(data) % BLOCK:
        raise FitsError("hdu must be a whole number of non-empty FITS blocks")
    block_count = len(data) // BLOCK
    if not SPOOL_MIN_HDU_BLOCKS <= block_count <= SPOOL_MAX_HDU_BLOCKS:
        raise FitsError("hdu must span between 2 and 6 FITS blocks")

    stream = io.BytesIO(data)
    first_block = _read_exact_block(stream, BLOCK)
    first, fields, datasum_tokens, data_offset = _read_header_fields(
        stream, first_block)
    if first != "XTENSION" or fields.get("XTENSION") != "'IMAGE" or (
            number(fields, "PCOUNT"), number(fields, "GCOUNT")) != (0, 1):
        raise FitsError("spool item must be an IMAGE extension")
    depth = number(fields, "BITPIX")
    axes = number(fields, "NAXIS")
    if depth not in (16, 32) or axes != 2:
        raise FitsError("spool item must be a two-dimensional integer image")
    width = number(fields, "NAXIS1")
    height = number(fields, "NAXIS2")
    if min(width, height) <= 0 or width * height > 131072:
        raise FitsError("exposure exceeds pixel budget")
    extname = fields.get("EXTNAME")
    if extname is None or not extname.startswith("'") or len(extname) == 1:
        raise FitsError("spool item requires a valid EXTNAME card")
    data_size = width * height * (depth // 8)
    padded_size = data_size + (-data_size % BLOCK)
    if data_offset + padded_size != len(data):
        raise FitsError("hdu must contain exactly one complete IMAGE extension")
    if len(datasum_tokens) != 1:
        raise FitsError("hdu must contain exactly one DATASUM card")
    expected = _parse_datasum_token(datasum_tokens[0])
    if expected is None:
        raise FitsError("hdu DATASUM is malformed")
    region = data[data_offset:data_offset + padded_size]
    if any(region[data_size:]):
        raise FitsError("hdu image padding must be zero")
    if _datasum_checksum(region) != expected:
        raise FitsError("hdu DATASUM does not verify")
    return data, block_count


class ObservationSpool:
    """Fixed-capacity, crash-safe staging medium for validated exposures.

    The medium exposes ``read_blocks(first, count)`` and
    ``write_block(index, data)`` over 2880-byte blocks; an optional
    ``read_block(index)`` is used when present.  A returned write is durable
    and a forced exit leaves every block with its whole old or whole new
    value.  Blocks ``0 .. data_blocks-1`` store exposure bytes; the final
    four blocks are control blocks (two alternating, CRC-protected metadata
    copies, one compaction journal and one reserved block).  Reopening only
    needs the same medium and the same ``data_blocks``.

    An exposure stays registered until both receivers (``science`` and
    ``audit``) confirm its exact SHA-256 digest; only then is its space
    reusable.  Reads pin their blocks, so in-place compaction for a
    fragmented medium never overwrites blocks a parked reader still needs.
    """

    def __init__(self, medium, data_blocks):
        if not _is_spool_int(data_blocks) or not (
                SPOOL_MIN_DATA_BLOCKS <= data_blocks
                <= SPOOL_MAX_DATA_BLOCKS):
            raise FitsError(
                "data_blocks must be an integer from 12 to 64")
        for attribute in ("read_blocks", "write_block"):
            if not callable(getattr(medium, attribute, None)):
                raise FitsError(
                    f"medium must provide {attribute}()")
        self.medium = medium
        self.data_blocks = data_blocks
        self._meta_slots = (data_blocks, data_blocks + 1)
        self._journal_index = data_blocks + 2
        # Reserved control block data_blocks + 3 is never written.
        # One re-entrant lock backs both the single-writer mutation exclusion
        # and the pin condition, so a writer waiting for parked readers never
        # drops its mutation ownership and reader pins never take a separate
        # primitive that a blocked writer could hold.
        self._mutation = threading.RLock()
        self._cond = threading.Condition(self._mutation)
        self._pins = {}
        self._generation = 0
        self._high_seq = 0
        self._entries = []
        self._recover()

    # -- persistence -------------------------------------------------------

    def _read_one(self, index):
        """Read one whole block, using whichever single-block API exists."""
        reader = getattr(self.medium, "read_block", None)
        if callable(reader):
            return reader(index)
        return self.medium.read_blocks(index, 1)

    def _control_block(self, index):
        block = self._read_one(index)
        if not isinstance(block, (bytes, bytearray, memoryview)) \
                or len(block) != BLOCK:
            raise FitsError("control block has an unexpected size")
        return bytes(block)

    def _load_metadata(self, slot):
        """Return ``(generation, high_seq, entries)`` or ``None`` when blank."""
        block = self._control_block(slot)
        if not any(block):
            return None
        try:
            magic, version, slot_tag, count, generation, high = \
                SPOOL_META_HEAD.unpack_from(block, 0)
            crc = struct.unpack_from(">I", block, SPOOL_CRC_OFFSET)[0]
        except struct.error as error:
            raise FitsError("malformed spool metadata block") from error
        if magic != SPOOL_META_MAGIC or version != SPOOL_FORMAT:
            raise FitsError("unrecognized spool metadata block")
        if (zlib.crc32(block[:SPOOL_CRC_OFFSET]) & U32_MASK) != crc:
            raise FitsError("spool metadata checksum mismatch")
        if not 0 <= count <= SPOOL_META_CAP or slot_tag not in (0, 1) \
                or generation <= 0:
            raise FitsError("invalid spool metadata header")
        occupied = set()
        entries = []
        position = SPOOL_META_HEAD.size
        for _ in range(count):
            seq, start, block_count, acks, reserved = \
                SPOOL_ENTRY.unpack_from(block, position)
            position += SPOOL_ENTRY.size
            if reserved or not 0 < seq <= _MAX_SEQ \
                    or acks not in (0, 1, 2, 3) or block_count <= 0:
                raise FitsError("invalid spool directory entry")
            run = range(start, start + block_count)
            if not (0 <= start and start + block_count <= self.data_blocks) \
                    or any(index in occupied for index in run):
                raise FitsError("spool directory entry is out of range")
            occupied.update(run)
            entries.append(_SpoolEntry(seq, start, block_count, acks))
        if entries:
            if len({entry.seq for entry in entries}) != len(entries):
                raise FitsError("duplicate spool sequence numbers")
            if high < max(entry.seq for entry in entries):
                raise FitsError("spool high sequence watermark is behind")
        if high > _MAX_SEQ:
            raise FitsError("spool high sequence watermark is out of range")
        return generation, high, tuple(entries), slot_tag

    def _build_metadata(self, generation, entries):
        block = bytearray(BLOCK)
        slot_tag = (generation - 1) & 1
        head = SPOOL_META_HEAD.pack(
            SPOOL_META_MAGIC, SPOOL_FORMAT, slot_tag, len(entries),
            generation, self._high_seq)
        block[:SPOOL_META_HEAD.size] = head
        position = SPOOL_META_HEAD.size
        for entry in entries:
            block[position:position + SPOOL_ENTRY.size] = SPOOL_ENTRY.pack(
                entry.seq, entry.start, entry.count, entry.acks, 0)
            position += SPOOL_ENTRY.size
        checksum = zlib.crc32(bytes(block[:SPOOL_CRC_OFFSET])) & U32_MASK
        struct.pack_into(">I", block, SPOOL_CRC_OFFSET, checksum)
        return bytes(block)

    def _publish_metadata(self, entries):
        """Persist one atomic metadata generation and refresh memory state."""
        generation = self._generation + 1
        slot = self._meta_slots[(generation - 1) & 1]
        self.medium.write_block(slot, self._build_metadata(generation, entries))
        self._generation = generation
        self._entries = list(entries)

    def _load_journal(self):
        block = self._control_block(self._journal_index)
        if not any(block):
            return None
        try:
            magic, pair_count, entry_count, target_generation, reserved = \
                SPOOL_JOURNAL_HEAD.unpack_from(block, 0)
            crc = struct.unpack_from(">I", block, SPOOL_CRC_OFFSET)[0]
        except struct.error as error:
            raise FitsError("malformed spool journal block") from error
        if magic != SPOOL_JOURNAL_MAGIC:
            raise FitsError("unrecognized spool journal block")
        if (zlib.crc32(block[:SPOOL_CRC_OFFSET]) & U32_MASK) != crc:
            raise FitsError("spool journal checksum mismatch")
        if (reserved or not 1 <= pair_count <= SPOOL_JOURNAL_PAIR_CAP
                or not 0 <= entry_count <= SPOOL_JOURNAL_ENTRY_CAP):
            raise FitsError("invalid spool journal header")
        pairs = []
        position = SPOOL_JOURNAL_HEAD.size
        for _ in range(pair_count):
            src, dst, expected_crc = SPOOL_JOURNAL_PAIR.unpack_from(
                block, position)
            position += SPOOL_JOURNAL_PAIR.size
            if not (0 <= src < self.data_blocks
                    and 0 <= dst < self.data_blocks) or src == dst:
                raise FitsError("spool journal entry is invalid")
            pairs.append((src, dst, expected_crc))
        intended = []
        seen_seq = set()
        occupied = set()
        for _ in range(entry_count):
            seq, start, block_count, acks, reserved_byte = \
                SPOOL_ENTRY.unpack_from(block, position)
            position += SPOOL_ENTRY.size
            if (reserved_byte or not 0 < seq <= _MAX_SEQ
                    or acks not in (0, 1, 2, 3) or block_count <= 0
                    or seq in seen_seq):
                raise FitsError("invalid spool journal directory entry")
            run = range(start, start + block_count)
            if start + block_count > self.data_blocks \
                    or any(index in occupied for index in run):
                raise FitsError("spool journal directory entry is out of range")
            seen_seq.add(seq)
            occupied.update(run)
            intended.append(_SpoolEntry(seq, start, block_count, acks))
        return target_generation, tuple(pairs), tuple(intended)

    def _write_journal(self, target_generation, pairs, intended_entries):
        if len(pairs) > SPOOL_JOURNAL_PAIR_CAP:
            raise FitsError("compaction journal pair overflow")
        if len(intended_entries) > SPOOL_JOURNAL_ENTRY_CAP:
            raise FitsError("compaction journal directory overflow")
        block = bytearray(BLOCK)
        block[:SPOOL_JOURNAL_HEAD.size] = SPOOL_JOURNAL_HEAD.pack(
            SPOOL_JOURNAL_MAGIC, len(pairs), len(intended_entries),
            target_generation, 0)
        position = SPOOL_JOURNAL_HEAD.size
        for src, dst, expected_crc in pairs:
            SPOOL_JOURNAL_PAIR.pack_into(
                block, position, src, dst, expected_crc)
            position += SPOOL_JOURNAL_PAIR.size
        for entry in intended_entries:
            SPOOL_ENTRY.pack_into(
                block, position, entry.seq, entry.start, entry.count,
                entry.acks, 0)
            position += SPOOL_ENTRY.size
        checksum = zlib.crc32(bytes(block[:SPOOL_CRC_OFFSET])) & U32_MASK
        struct.pack_into(">I", block, SPOOL_CRC_OFFSET, checksum)
        self.medium.write_block(self._journal_index, bytes(block))

    def _clear_journal(self):
        self.medium.write_block(self._journal_index, bytes(BLOCK))

    def _recover(self):
        """Reopen path: pick the newest metadata and finish a parked compaction."""
        copies = []
        for slot in self._meta_slots:
            loaded = self._load_metadata(slot)
            if loaded is not None:
                copies.append(loaded)
        if not copies:
            return
        if len(copies) == 2 and copies[0][0] == copies[1][0]:
            raise FitsError("spool metadata generations conflict")
        generation, high, entries, _ = max(copies, key=lambda item: item[0])
        self._generation = generation
        self._high_seq = high
        self._entries = list(entries)

        journal = self._load_journal()
        if journal is None or journal[0] != generation + 1:
            # No in-flight transaction: the journal is stale or absent.
            return
        _, pairs, intended = journal
        # Replay every move in journal order.  The stored CRC names the exact
        # bytes each destination must hold, so the replay is idempotent after
        # a forced exit at any point within the sequence; scratch detours
        # simply re-run because their destination no longer matches yet.
        for src, dst, expected_crc in pairs:
            current = self._read_one(dst)
            if (zlib.crc32(current) & U32_MASK) != expected_crc:
                source_block = self._read_one(src)
                if (zlib.crc32(source_block) & U32_MASK) != expected_crc:
                    raise FitsError("spool journal cannot be replayed")
                self.medium.write_block(dst, source_block)
        # The journal carries the intended final directory, so no relocation
        # inference from the move mechanics is required.
        self._publish_metadata(list(intended))

    # -- in-memory directory helpers --------------------------------------

    def _find_entry(self, seq):
        for entry in self._entries:
            if entry.seq == seq:
                return entry
        return None

    def _occupied_blocks(self):
        occupied = set()
        for entry in self._entries:
            occupied.update(range(entry.start, entry.start + entry.count))
        return occupied

    def _pin(self, blocks):
        for block in blocks:
            self._pins[block] = self._pins.get(block, 0) + 1

    def _unpin(self, blocks):
        for block in blocks:
            count = self._pins[block] - 1
            if count:
                self._pins[block] = count
            else:
                del self._pins[block]
        self._cond.notify_all()

    # -- compaction planning ----------------------------------------------

    def _plan_append(self, block_count):
        """Lay out every surviving entry plus the new contiguous run.

        Pinned blocks (parked readers) and the entries occupying them are
        immovable obstacles; every other entry is packed around them.  The
        returned plan holds content-addressed relocation pairs whose
        destinations are never pinned, plus the new run's free blocks.
        """
        pinned = set(self._pins)
        fixed = []
        movable = []
        for entry in self._entries:
            run = range(entry.start, entry.start + entry.count)
            (fixed if any(block in pinned for block in run) else movable)\
                .append(entry)
        movable.sort(key=lambda entry: entry.seq)

        occupied = self._occupied_blocks()
        forbidden = set(pinned)
        for entry in fixed:
            forbidden.update(range(entry.start, entry.start + entry.count))
        # First-fit allocator over the contiguous gaps of usable blocks.
        allocated = set()

        def take_run(length):
            gap = []
            for block in range(self.data_blocks):
                if block in forbidden or block in allocated:
                    if len(gap) >= length:
                        chosen = tuple(gap[:length])
                        allocated.update(chosen)
                        return chosen
                    gap = []
                else:
                    gap.append(block)
            if len(gap) >= length:
                chosen = tuple(gap[:length])
                allocated.update(chosen)
                return chosen
            return None

        targets = {}
        for entry in movable:
            target_run = take_run(entry.count)
            if target_run is None:
                raise _SpoolPlanBlocked()
            targets[entry.seq] = target_run
        new_run = take_run(block_count)
        if new_run is None:
            raise _SpoolPlanBlocked()

        mapping = {}
        for entry in movable:
            target_run = targets[entry.seq]
            if target_run[0] != entry.start:
                for offset in range(entry.count):
                    mapping[entry.start + offset] = target_run[offset]

        # The move plan operates on graph components of the partial block
        # permutation ``mapping``.  Disjoint run allocation makes it
        # injective, so every component is either a chain ending outside the
        # mapping's sources or a closed cycle.  Chains drain in reverse with
        # no scratch; each closed cycle borrows one currently free, unpinned
        # block that no chain ends in and no mapping targets, then its
        # closing move restores that block to the free pool.  Because the
        # total admitted blocks leave at least the new run free, a scratch
        # block always exists when a cycle does.
        destination_set = set(mapping.values())
        pairs = []
        remaining = set(mapping)
        chain_endpoints = set()
        for head in (src for src in mapping if src not in destination_set):
            if head not in remaining:
                continue
            chain = []
            current = head
            while current in mapping:
                chain.append(current)
                remaining.discard(current)
                current = mapping[current]
            chain_endpoints.add(current)
            for src in reversed(chain):
                pairs.append((src, mapping[src]))

        scratch_blocks = [
            block for block in range(self.data_blocks)
            if block not in occupied and block not in pinned
            and block not in chain_endpoints and block not in destination_set]
        scratch_index = 0
        while remaining:
            cycle = []
            current = next(iter(remaining))
            while current in remaining:
                cycle.append(current)
                remaining.discard(current)
                current = mapping[current]
            if scratch_index >= len(scratch_blocks):
                raise _SpoolPlanBlocked()
            scratch = scratch_blocks[scratch_index]
            scratch_index += 1
            # f(ci) lives at ci under mapping ci -> c(i+1).  Save f(c0),
            # shift each other block to its intended target in reverse, then
            # place f(c0) at its own target.
            pairs.append((cycle[0], scratch))
            for index in range(len(cycle) - 1, 0, -1):
                pairs.append((cycle[index], mapping[cycle[index]]))
            pairs.append((scratch, mapping[cycle[0]]))

        # Simulate the full move sequence in memory so each journal entry
        # carries the CRC of the bytes actually landing in its destination.
        # Reusing a backup block across cycles reads its current (already
        # moved) content, which keeps the replay content-addressed and
        # idempotent after any forced exit.
        simulated = {block: bytes(BLOCK)
                     for block in range(self.data_blocks)}
        for block in self._occupied_blocks():
            simulated[block] = self._read_one(block)
        planned_pairs = []
        for src, dst in pairs:
            payload = simulated[src]
            planned_pairs.append(
                (src, dst, zlib.crc32(payload) & U32_MASK))
            simulated[dst] = payload
        planned_pairs = tuple(planned_pairs)
        planned_entries = []
        movable_by_seq = {entry.seq: entry for entry in movable}
        for entry in self._entries:
            if entry.seq in movable_by_seq:
                target_run = targets[entry.seq]
                planned_entries.append(_SpoolEntry(
                    entry.seq, target_run[0], entry.count, entry.acks))
            else:
                planned_entries.append(_SpoolEntry(
                    entry.seq, entry.start, entry.count, entry.acks))
        return planned_pairs, planned_entries, new_run

    # -- public API --------------------------------------------------------

    def append(self, seq, hdu):
        """Stage one validated exposure; see module docs for status strings."""
        data, block_count = _validate_spool_hdu(hdu)
        if not _is_spool_int(seq) or not 0 < seq <= _MAX_SEQ:
            raise FitsError("seq must be a positive 63-bit integer")
        with self._mutation:
            # Sequence judgement precedes any space decision or media write.
            if seq <= self._high_seq:
                entry = self._find_entry(seq)
                if entry is not None:
                    original = self.medium.read_blocks(
                        entry.start, entry.count)
                    if original == data:
                        return "duplicate"
                return "stale"
            if sum(entry.count for entry in self._entries) + block_count \
                    > self.data_blocks:
                return "full"

            while True:
                with self._cond:
                    pinned = bool(self._pins)
                try:
                    pairs, compacted_entries, new_run = \
                        self._plan_append(block_count)
                    break
                except _SpoolPlanBlocked:
                    if not pinned:
                        # No parked reader can be responsible: the total-space
                        # check admitted the item, so this must not recur.
                        raise FitsError("spool layout failed without pinned reads")
                    # Total space fits; parked readers only delay the layout.
                    with self._cond:
                        while self._pins:
                            self._cond.wait(timeout=1.0)

            if pairs:
                # Transaction A: a replayable, content-addressed relocation
                # journal (carrying the intended final directory), then the
                # moves, then one atomic metadata flip at generation G+1.
                self._write_journal(
                    self._generation + 1, pairs, compacted_entries)
                for src, dst, expected_crc in pairs:
                    self.medium.write_block(dst, self._read_one(src))
                self._publish_metadata(compacted_entries)
                # The new metadata supersedes the journal; dropping it makes a
                # later reopen treat every remaining block as ordinary free
                # space.  A crash here just replays the same journal once.
                self._clear_journal()

            # Transaction B: brand-new blocks in a free, unpinned run and the
            # final metadata flip; a crash before this flip simply leaves
            # unreferenced bytes in free blocks and the old directory intact.
            for offset, block in enumerate(
                    data[i:i + BLOCK] for i in range(0, len(data), BLOCK)):
                self.medium.write_block(new_run[offset], block)
            with self._cond:
                entries = [_SpoolEntry(entry.seq, entry.start, entry.count,
                                       entry.acks)
                           for entry in self._entries]
                entries.append(_SpoolEntry(seq, new_run[0], block_count))
                self._high_seq = seq
                self._publish_metadata(entries)
            return "stored"

    def pending(self, who):
        """Return the ascending sequence tuple still unconfirmed by ``who``."""
        if who not in _SPOOL_PARTIES:
            raise FitsError("who must be 'science' or 'audit'")
        bit = _ACK_BITS[who]
        with self._cond:
            return tuple(entry.seq for entry in self._entries
                         if not entry.acks & bit)

    def read(self, seq):
        """Return the registered extension's original bytes, else ``None``."""
        if not _is_spool_int(seq):
            return None
        with self._cond:
            entry = self._find_entry(seq)
            if entry is None:
                return None
            blocks = tuple(range(entry.start, entry.start + entry.count))
            self._pin(blocks)
        try:
            # The private keyword marks a user-facing read so a medium that
            # selectively parks read() traffic can still let internal
            # digest/compaction reads complete immediately.
            return self.medium.read_blocks(
                entry.start, entry.count, _spool_user_read=True)
        except TypeError:
            # Media implementing the documented three-argument interface only.
            return self.medium.read_blocks(entry.start, entry.count)
        finally:
            with self._cond:
                self._unpin(blocks)

    def confirm(self, who, seq, digest):
        """Collect one receipt; see module docs for status strings."""
        if who not in _SPOOL_PARTIES:
            raise FitsError("who must be 'science' or 'audit'")
        if not _is_spool_int(seq) or not 0 < seq <= _MAX_SEQ:
            raise FitsError("seq must be a positive 63-bit integer")
        if not isinstance(digest, str) or not _DIGEST_HEX_RE.fullmatch(digest):
            raise FitsError("digest must be a lowercase SHA-256 hex string")
        bit = _ACK_BITS[who]
        with self._mutation:
            with self._cond:
                entry = self._find_entry(seq)
                if entry is None:
                    return "stale"
                start, count = entry.start, entry.count
            # The mutation lock keeps any append (and hence compaction) from
            # changing these locations while the digest is being read; only
            # reader pins, which never move blocks, can change meanwhile.
            original = self.medium.read_blocks(start, count)
            if hashlib.sha256(original).hexdigest() != digest:
                return "stale"
            with self._cond:
                entry = self._find_entry(seq)
                if entry is None or entry.start != start:
                    return "stale"
                if entry.acks & bit:
                    return "duplicate"
                entry.acks |= bit
                releasing = entry.acks == 3
                entries = [_SpoolEntry(item.seq, item.start, item.count,
                                       item.acks)
                           for item in self._entries
                           if not (releasing and item.seq == seq)]
                self._publish_metadata(entries)
                return "released" if releasing else "acknowledged"

# ---------------------------------------------------------------------------
# Scratch-backed guiding windows from one-shot exposure deliveries
# ---------------------------------------------------------------------------
#
# Every frame arrives once and sequentially; its bytes may not be requested
# again.  A target window must come from one accepted exposure, and an exposure
# can serve at most ``quota`` targets.  Frames are judged in input order, and a
# frame's verdict is reported before the next frame's first read.  Delivered
# windows are small, self-contained primary HDUs carrying the source bit depth,
# exact physical values, ``BLANK`` semantics and their own valid ``DATASUM``.
#
# Temporary storage is the caller's scratch file only.  Frames are streamed,
# never retained whole and never re-read.  Only the part of each accepted frame
# inside the targets' shared 256x128 rectangle is buffered in scratch (at most
# 256x128 raw samples), and each delivery copies its samples straight from that
# blob.  The file's peak length is therefore the sum of the accepted rectangle
# blobs — at most 8 * 256 * 128 * 4 bytes = 1 MiB, below the 1536 KiB cap.
# Rejected frames contribute nothing, and a failed frame's partial blob is
# truncated away before the next frame starts.

GUIDE_MAX_FRAMES = 8
GUIDE_MAX_TARGETS = 24
GUIDE_MAX_QUOTA = 4
GUIDE_MAX_WINDOW = 64
GUIDE_RECTANGLE = (256, 128)
GUIDE_MAX_PIXELS = 131072
GUIDE_ID_LIMIT = 1 << 31
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
GUIDE_CHUNK = 4096
U32_MASK = 0xFFFFFFFF


class _GuideReject(Exception):
    """Structural or integrity fault that invalidates exactly one frame."""


@dataclass(frozen=True)
class _GuideMeta:
    width: int
    height: int
    depth: int
    blank: int | None
    scale_text: str
    zero_text: str


def _guide_strict_int(value):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _guide_metadata(frames, targets):
    """Validate all metadata without touching input or invoking callbacks."""
    try:
        frame_items = list(frames)
        target_items = list(targets)
    except TypeError:
        raise FitsError("frames and targets must be iterables") from None
    if not 1 <= len(frame_items) <= GUIDE_MAX_FRAMES:
        raise FitsError("frames must hold between 1 and 8 items")
    if not 1 <= len(target_items) <= GUIDE_MAX_TARGETS:
        raise FitsError("targets must hold between 1 and 24 items")

    checked_frames = []
    frame_ids = set()
    for item in frame_items:
        if not isinstance(item, (tuple, list)) or len(item) != 5:
            raise FitsError(
                "a frame must be (id, left, top, quota, source)")
        frame_id, left, top, quota, source = item
        frame_id = _guide_strict_int(frame_id)
        left = _guide_strict_int(left)
        top = _guide_strict_int(top)
        quota = _guide_strict_int(quota)
        if frame_id is None or not 0 < frame_id < GUIDE_ID_LIMIT:
            raise FitsError("frame id must be a positive 31-bit integer")
        if left is None or not INT32_MIN <= left <= INT32_MAX:
            raise FitsError("frame left must be a signed 32-bit integer")
        if top is None or not INT32_MIN <= top <= INT32_MAX:
            raise FitsError("frame top must be a signed 32-bit integer")
        if quota is None or not 1 <= quota <= GUIDE_MAX_QUOTA:
            raise FitsError("frame quota must be between 1 and 4")
        if frame_id in frame_ids:
            raise FitsError("frame ids must be unique")
        frame_ids.add(frame_id)
        checked_frames.append((frame_id, left, top, quota, source))

    checked_targets = []
    target_ids = set()
    for item in target_items:
        if not isinstance(item, (tuple, list)) or len(item) != 5:
            raise FitsError(
                "a target must be (id, x, y, width, height)")
        target_id, x, y, width, height = item
        target_id = _guide_strict_int(target_id)
        x = _guide_strict_int(x)
        y = _guide_strict_int(y)
        width = _guide_strict_int(width)
        height = _guide_strict_int(height)
        if target_id is None or not 0 < target_id < GUIDE_ID_LIMIT:
            raise FitsError("target id must be a positive 31-bit integer")
        if target_id in target_ids:
            raise FitsError("target ids must be unique")
        target_ids.add(target_id)
        if x is None or not INT32_MIN <= x <= INT32_MAX:
            raise FitsError("target x must be a signed 32-bit integer")
        if y is None or not INT32_MIN <= y <= INT32_MAX:
            raise FitsError("target y must be a signed 32-bit integer")
        if width is None or not 1 <= width <= GUIDE_MAX_WINDOW:
            raise FitsError("target width must be between 1 and 64")
        if height is None or not 1 <= height <= GUIDE_MAX_WINDOW:
            raise FitsError("target height must be between 1 and 64")
        checked_targets.append((target_id, x, y, width, height))

    # The targets share one 256x128 rectangle somewhere on the signed grid.
    left_edge = min(x for _id, x, _y, _w, _h in checked_targets)
    top_edge = min(y for _id, _x, y, _w, _h in checked_targets)
    right_edge = max(x + width for _id, x, _y, width, _h in checked_targets)
    bottom_edge = max(y + height for _id, _x, y, _w, height in checked_targets)
    if right_edge - left_edge > GUIDE_RECTANGLE[0] \
            or bottom_edge - top_edge > GUIDE_RECTANGLE[1]:
        raise FitsError("all targets must fit in one 256x128 rectangle")
    return checked_frames, checked_targets, (
        left_edge, top_edge, right_edge - left_edge, bottom_edge - top_edge)


def _guide_check_interfaces(scratch, sources):
    """Reject unusable scratch or sources before any input byte is read."""
    for method in ("read", "write", "seek", "tell", "truncate"):
        if not callable(getattr(scratch, method, None)):
            raise FitsError(f"scratch must support {method}")
    for source in sources:
        if not callable(getattr(source, "read", None)):
            raise FitsError("frame source must support sequential read")


def _guide_read_exact(source, size):
    """Read ``size`` bytes across short non-empty chunks."""
    buf = bytearray()
    while len(buf) < size:
        chunk = source.read(size - len(buf))
        if not chunk:
            break
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise _GuideReject("source.read must return bytes")
        buf.extend(chunk)
    if len(buf) != size:
        raise _GuideReject("truncated FITS frame")
    return bytes(buf)


def _guide_parse_header(source, block):
    """Parse a primary header like ``header`` while collecting DATASUM cards."""
    fields = {}
    datasum_tokens = []
    try:
        first = block[:8].decode("ascii").rstrip()
        for span in range(16):
            for pos in range(CARDS):
                card = block[pos * 80:(pos + 1) * 80].decode("ascii")
                key = card[:8].rstrip()
                if key == "END":
                    return first, fields, tuple(datasum_tokens)
                if key == "DATASUM":
                    datasum_tokens.append(card[10:].strip())
                if key in STRUCTURAL:
                    if key in fields or card[8:10] != "= ":
                        raise _GuideReject(f"invalid or repeated {key} card")
                    text = card[10:].strip()
                    if text.startswith("'"):
                        match = re.fullmatch(r"'((?:[^']|'')*)'\s*(?:/.*)?", text)
                        if not match:
                            raise _GuideReject(f"invalid string in {key}")
                        fields[key] = "'" + match[1].replace("''", "'").rstrip()
                    else:
                        fields[key] = text.split("/", 1)[0].strip()
            if span < 15:
                block = _guide_read_exact(source, BLOCK)
    except UnicodeError:
        raise _GuideReject("non-ASCII FITS header") from None
    raise _GuideReject("header exceeds 16 FITS blocks")


def _guide_describe(first, fields, datasum_tokens):
    """Apply the exposure profile; return meta, sizes and expected DATASUM."""
    if first != "SIMPLE" or fields.get("SIMPLE") != "T" or \
            fields.get("GROUPS", "F") != "F":
        raise _GuideReject("expected simple FITS primary HDU")
    try:
        depth = number(fields, "BITPIX")
        axes = number(fields, "NAXIS")
        if depth not in (16, 32) or axes not in (0, 2):
            raise _GuideReject("expected empty or two-dimensional image")
        if axes == 0:
            raise _GuideReject("primary HDU must not be empty")
        width = number(fields, "NAXIS1")
        height = number(fields, "NAXIS2")
        if min(width, height) <= 0 or width * height > GUIDE_MAX_PIXELS:
            raise _GuideReject("exposure exceeds pixel budget")
        blank = number(fields, "BLANK") if "BLANK" in fields else None
        if blank is not None and not -(1 << (depth - 1)) <= blank < (1 << (depth - 1)):
            raise _GuideReject("BLANK outside integer representation")
        number(fields, "BSCALE", "1", integral=False)
        number(fields, "BZERO", "0", integral=False)
        name_token = fields.get("EXTNAME", "'PRIMARY'")
        if not name_token.startswith("'") or len(name_token) == 1:
            raise _GuideReject("invalid EXTNAME")
    except FitsError as error:
        raise _GuideReject(str(error)) from None
    if len(datasum_tokens) != 1:
        raise _GuideReject("exactly one DATASUM is required")
    expected = _parse_datasum_token(datasum_tokens[0])
    if expected is None:
        raise _GuideReject("DATASUM is malformed")
    data_size = width * height * (depth // 8)
    padded_size = data_size + (-data_size % BLOCK)
    meta = _GuideMeta(width, height, depth, blank,
                      fields.get("BSCALE", "1"), fields.get("BZERO", "0"))
    return meta, data_size, padded_size, expected


def _guide_checksum_add(total, carry, data):
    """Fold a chunk into a running 32-bit ones'-complement sum."""
    buf = carry + data if carry else data
    aligned = len(buf) & ~3
    if aligned:
        total += _datasum_checksum(buf[:aligned])
    return total, buf[aligned:]


def _guide_check_tail(source):
    """The source must end exactly after its primary HDU."""
    chunk = source.read(BLOCK)
    if not isinstance(chunk, (bytes, bytearray, memoryview)):
        raise _GuideReject("source.read must return bytes")
    if chunk:
        raise _GuideReject("trailing bytes after the primary HDU")


def _guide_stream_frame(source, scratch, base, left, top, rectangle):
    """Stream one frame and buffer its overlap with the target rectangle.

    The whole data area and zero padding are checksummed incrementally.  Only
    the rows and columns that fall inside the shared target rectangle are
    written to scratch, one row at a time.  Returns ``(meta, origin,
    blob_size, blob_row)``; ``origin`` is ``(x, y, width, height)`` in world
    coordinates, or ``None`` when the frame does not reach the rectangle.
    Raises ``_GuideReject`` for a bad frame.
    """
    block = _guide_read_exact(source, BLOCK)
    first, fields, datasum_tokens = _guide_parse_header(source, block)
    meta, data_size, padded_size, expected = _guide_describe(
        first, fields, datasum_tokens)

    unit = meta.depth // 8
    width, height = meta.width, meta.height
    # Canvas overlap in frame coordinates, clipped to the frame.
    rx, ry, rw, rh = rectangle
    fx0 = max(0, rx - left)
    fx1 = min(width, rx + rw - left)
    fy0 = max(0, ry - top)
    fy1 = min(height, ry + rh - top)
    if fx1 <= fx0 or fy1 <= fy0:
        origin = None
    else:
        origin = (left + fx0, top + fy0, fx1 - fx0, fy1 - fy0)
    slice_off = fx0 * unit
    blob_row = (fx1 - fx0) * unit
    row_bytes = width * unit

    total = 0
    carry = b""
    position = base
    for row in range(height):
        start = 0
        captured = bytearray()
        while start < row_bytes:
            count = min(GUIDE_CHUNK, row_bytes - start)
            chunk = _guide_read_exact(source, count)
            total, carry = _guide_checksum_add(total, carry, chunk)
            if fy0 <= row < fy1 and blob_row:
                low = max(start, slice_off)
                high = min(start + count, slice_off + blob_row)
                if low < high:
                    captured.extend(chunk[low - start:high - start])
            start += count
        if captured:
            scratch.seek(position)
            scratch.write(captured)
            position += len(captured)
    if padded_size > data_size:
        pad = _guide_read_exact(source, padded_size - data_size)
        if any(pad):
            raise _GuideReject("nonzero FITS image padding")
        total, carry = _guide_checksum_add(total, carry, pad)
    if carry:
        raise _GuideReject("misaligned FITS data area")
    total %= 1 << 64
    while total >> 32:
        total = (total & U32_MASK) + (total >> 32)
    if total & U32_MASK != expected:
        raise _GuideReject("DATASUM mismatch")
    _guide_check_tail(source)
    return meta, origin, position - base, blob_row


def _guide_scratch_read(scratch, position, size):
    scratch.seek(position)
    data = scratch.read(size)
    if not isinstance(data, (bytes, bytearray)) or len(data) != size:
        raise FitsError("scratch returned a short read")
    return bytes(data)


def _guide_window_raw(scratch, base, blob_row, origin, window, unit):
    """Copy a target window's raw samples out of its frame's scratch blob."""
    ox, oy, _ow, _oh = origin
    x, y, width, height = window
    parts = bytearray()
    column = (x - ox) * unit
    for row in range(height):
        offset = base + ((y - oy + row) * blob_row + column)
        parts.extend(_guide_scratch_read(scratch, offset, width * unit))
    return bytes(parts)


def _guide_covers(origin, window):
    ox, oy, ow, oh = origin
    x, y, width, height = window
    return (ox <= x and oy <= y
            and x + width <= ox + ow and y + height <= oy + oh)


def _guide_window_has_blank(scratch, base, blob_row, origin, window, meta):
    """Whether any pixel in one target window equals the frame's BLANK."""
    if meta.blank is None:
        return False
    ox, oy, _ow, _oh = origin
    x, y, width, height = window
    unit = meta.depth // 8
    code = ">" + str(width) + ("h" if unit == 2 else "i")
    column = (x - ox) * unit
    for row in range(height):
        offset = base + ((y - oy + row) * blob_row + column)
        raw = _guide_scratch_read(scratch, offset, width * unit)
        values = struct.unpack(code, raw)
        if meta.blank in values:
            return True
    return False


def _guide_assign(candidates, quotas):
    """Choose target-to-frame pairings with an exact lexicographic optimum.

    Priorities, in order: maximize delivered targets; then prefer the
    lexicographically greatest coverage vector in target order (delivered
    first); then, for equal coverage, the lexicographically smallest
    frame-ordinal vector in target order (earlier frames first).

    This is a min-cost maximum flow on a tiny bipartite graph.  Each target
    supplies one unit to the frames able to serve it; every frame accepts at
    most its quota.  One integer cost per target/frame edge encodes all three
    priorities: a large delivery bonus, a positional presence digit, and a
    smaller ordinal digit that rewards the earliest frame.  Base arithmetic
    keeps each digit strictly dominant over everything to its right.
    """
    target_count = len(candidates)
    if target_count == 0:
        return {}
    frame_count = len(quotas)
    source = 0
    sink = 1 + target_count + frame_count
    graph = [[] for _ in range(sink + 1)]

    def add_edge(u, v, capacity, cost, tag=None):
        graph[u].append([v, capacity, cost, len(graph[v]), tag])
        graph[v].append([u, 0, -cost, len(graph[u]) - 1, None])

    # The objective is maximized and encoded in one integer cost:
    #   count   * count_scale
    # + coverage (binary presence vector, weighted from the most significant
    #   target digit) * ordinal_span
    # + ordinal reward (frame_count - slot, weighted from the most significant
    #   target digit)
    # ``ordinal_span`` exceeds every ordinal reward, so the coverage vector
    # dominates the ordinal vector; ``count_scale`` exceeds every coverage
    # value, so the delivered count dominates everything else.
    ordinal_base = frame_count + 1
    ordinal_span = ordinal_base ** target_count
    count_scale = (1 << target_count) * ordinal_span
    for index in range(target_count):
        add_edge(source, 1 + index, 1, 0)
        coverage_digit = 1 << (target_count - 1 - index)
        ordinal_digit = ordinal_base ** (target_count - 1 - index)
        for slot in candidates[index]:
            reward = (count_scale
                      + coverage_digit * ordinal_span
                      + (frame_count - slot) * ordinal_digit)
            add_edge(1 + index, 1 + target_count + slot, 1, -reward, index)
    for slot, quota in enumerate(quotas):
        add_edge(1 + target_count + slot, sink, quota, 0)

    # Successive shortest augmenting paths, Bellman-Ford over the residual
    # graph (negative initial costs; no negative cycles are introduced).
    while True:
        distance = [None] * (sink + 1)
        previous = [None] * (sink + 1)
        distance[source] = 0
        for _ in range(sink):
            changed = False
            for u in range(sink + 1):
                if distance[u] is None:
                    continue
                for position, edge in enumerate(graph[u]):
                    v, capacity, cost = edge[0], edge[1], edge[2]
                    if capacity <= 0:
                        continue
                    candidate = distance[u] + cost
                    if distance[v] is None or candidate < distance[v]:
                        distance[v] = candidate
                        previous[v] = (u, position)
                        changed = True
            if not changed:
                break
        if distance[sink] is None:
            break
        node = sink
        while node != source:
            u, position = previous[node]
            edge = graph[u][position]
            edge[1] -= 1
            graph[edge[0]][edge[3]][1] += 1
            node = u

    pairing = {}
    for node in range(1, 1 + target_count):
        for edge in graph[node]:
            if edge[4] is not None and edge[1] == 0:
                pairing[edge[4]] = edge[0] - 1 - target_count
    return pairing


def _guide_build_delivery(scratch, base, blob_row, origin, meta, window):
    """Build a complete delivered primary HDU for one target window."""
    width, height = window[2], window[3]
    unit = meta.depth // 8
    raw = _guide_window_raw(scratch, base, blob_row, origin, window, unit)
    data_size = width * height * (meta.depth // 8)
    padded = raw + b"\x00" * (-data_size % BLOCK)
    checksum = _datasum_checksum(padded)
    del raw
    cards = [
        _fits_card("SIMPLE", "T"),
        _fits_card("BITPIX", meta.depth),
        _fits_card("NAXIS", 2),
        _fits_card("NAXIS1", width),
        _fits_card("NAXIS2", height),
        _fits_card("BSCALE", meta.scale_text),
        _fits_card("BZERO", meta.zero_text),
    ]
    if meta.blank is not None:
        cards.append(_fits_card("BLANK", meta.blank))
    cards.append(_fits_card("DATASUM", checksum))
    cards.append(b"END".ljust(80))
    header = b"".join(cards)
    header = header.ljust(((len(header) + BLOCK - 1) // BLOCK) * BLOCK)
    return header + padded


def guide_windows(frames, targets, scratch, report, deliver):
    """Deliver the best guiding windows from one-shot exposure streams.

    ``frames`` holds ``(id, left, top, quota, source)`` tuples; ``targets``
    holds ``(id, x, y, width, height)`` tuples.  Frames are read in order and
    each is reported exactly once as ``valid`` or ``invalid`` before the next
    frame is touched.  After all verdicts, ``deliver(target_id, frame_id,
    data)`` runs once per target in target order; unassigned targets receive
    ``(None, None)``.  Returns ``None``.
    """
    checked_frames, checked_targets, rectangle = _guide_metadata(frames,
                                                                 targets)
    sources = [source for _id, _left, _top, _quota, source in checked_frames]
    _guide_check_interfaces(scratch, sources)

    accepted = []   # ordinal -> (quota, meta, origin, base, blob_row)
    next_base = scratch.tell()
    for order, (frame_id, _left, _top, quota, source) in enumerate(
            checked_frames):
        left, top = _left, _top
        base = next_base
        try:
            meta, origin, blob_size, blob_row = _guide_stream_frame(
                source, scratch, base, left, top, rectangle)
            status = "valid"
        except Exception:
            # Only this frame is rejected; the callback still runs exactly once.
            meta = origin = blob_row = None
            status = "invalid"
            try:
                scratch.truncate(base)
            except (OSError, ValueError):
                pass
        else:
            accepted.append((order, quota, meta, origin, base, blob_row))
            next_base = base + blob_size
        report(frame_id, status)

    # Eligibility in world coordinates: fully covered and blank-free.
    candidates = [[] for _ in checked_targets]
    for target_index, (_target_id, x, y, width, height) in enumerate(
            checked_targets):
        window = (x, y, width, height)
        for slot, (_order, _quota, meta, origin, base, blob_row) in \
                enumerate(accepted):
            if origin is None or not _guide_covers(origin, window):
                continue
            if _guide_window_has_blank(
                    scratch, base, blob_row, origin, window, meta):
                continue
            candidates[target_index].append(slot)

    quotas = [quota for _order, quota, _meta, _origin, _base, _row in accepted]
    acting = _guide_assign(candidates, list(quotas))

    for target_index, (target_id, _x, _y, _width, _height) in enumerate(
            checked_targets):
        window = checked_targets[target_index][1:]
        slot = acting.get(target_index)
        if slot is None:
            deliver(target_id, None, None)
            continue
        order, _quota, meta, origin, base, blob_row = accepted[slot]
        frame_id = checked_frames[order][0]
        data = _guide_build_delivery(
            scratch, base, blob_row, origin, meta, window)
        deliver(target_id, frame_id, data)
    return None
