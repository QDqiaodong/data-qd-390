"""Read integer exposures from the FITS primary array and IMAGE extensions."""

import hashlib
import io
import re
import struct
import threading
import weakref
import zlib
from dataclasses import dataclass, field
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
