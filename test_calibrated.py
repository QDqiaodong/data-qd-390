"""Tests for fits.calibrated_cutouts and its integrity/resource guarantees."""

import inspect
import struct
import tracemalloc
import unittest
from fractions import Fraction
from io import BytesIO

from fits import FitsError, calibrated_cutouts, exposures

BLOCK = 2880


def datasum_of(buf):
    """Canonical FITS DATASUM: folded 32-bit ones' complement word sum."""
    total = 0
    for offset in range(0, len(buf), 4):
        total += struct.unpack_from(">I", buf, offset)[0]
    while total >> 32:
        total = (total & 0xFFFFFFFF) + (total >> 32)
    return total & 0xFFFFFFFF


def card(key, value_text):
    return f"{key:<8}= {value_text:>20}".ljust(80).encode("ascii")


def pack_samples(code, values):
    return struct.pack(">" + str(len(values)) + code, *values)


class HduBuilder:
    """Builds conformant integer IMAGE HDUs with optional DATASUM variants."""

    def __init__(self):
        self.chunks = []
        self.layout = []

    def add(self, name, width, height, depth, raw, *, extra_cards=(),
            datasum="ok", duplicate_datasum=False, nonzero_padding=False,
            first=False):
        bpp = depth // 8
        data_size = width * height * bpp
        padding = (-data_size) % BLOCK
        padded = data_size + padding
        ds_cards = []
        pad_bytes = b"\xAA" * padding if nonzero_padding else b"\x00" * padding
        if datasum == "ok":
            value = str(datasum_of(raw + pad_bytes))
            ds_cards.append(card("DATASUM", value))
            if duplicate_datasum:
                ds_cards.append(card("DATASUM", value))
        elif datasum == "missing":
            pass
        elif datasum == "malformed":
            ds_cards.append(card("DATASUM", "not-an-integer"))
        elif datasum == "wrong":
            ds_cards.append(card("DATASUM",
                                 str((datasum_of(raw + b"\x00" * padding) + 7)
                                     & 0xFFFFFFFF)))
        mandatory = (
            [card("SIMPLE", "T")] if first else
            [card("XTENSION", "'IMAGE   '")]
        )
        header = b"".join(mandatory + [
            card("BITPIX", str(depth)),
            card("NAXIS", "2"),
            card("NAXIS1", str(width)),
            card("NAXIS2", str(height)),
        ])
        if not first:
            header += b"".join([card("PCOUNT", "0"), card("GCOUNT", "1")])
        header += b"".join(card(k, v) for k, v in extra_cards)
        header += b"".join(ds_cards)
        if name is not None:
            header += card("EXTNAME", f"'{name}'")
        header = (header + b"END".ljust(80))
        header = header.ljust(((len(header) + BLOCK - 1) // BLOCK) * BLOCK)
        chunk = header + raw + pad_bytes
        offset = sum(len(c) for c in self.chunks)
        self.chunks.append(chunk)
        self.layout.append({
            "name": name, "offset": offset, "header_bytes": len(header),
            "data_off": offset + len(header), "data_size": data_size,
            "padded": padded,
        })
        return self.layout[-1]

    def bytes(self):
        return b"".join(self.chunks)


class CountingShortReadStream:
    """Wraps bytes with a read counter and optional maximum chunk size."""

    def __init__(self, data, chunk=None):
        self.bio = BytesIO(data)
        self.chunk = chunk
        self.bytes_read = 0
        self.ranges = []

    def read(self, size=-1):
        if size is None or size < 0:
            chunk = self.bio.read()
        elif self.chunk is not None:
            chunk = self.bio.read(min(size, self.chunk))
        else:
            chunk = self.bio.read(size)
        self.bytes_read += len(chunk)
        if chunk:
            self.ranges.append((self.bio.tell() - len(chunk), len(chunk)))
        return chunk

    def seek(self, offset, whence=0):
        return self.bio.seek(offset, whence)

    def tell(self):
        return self.bio.tell()


def make_calibrated_archive():
    """The acceptance-style batch: healthy shared flat, stale bad flat,
    unrelated big exposure and a final padding-truncated HDU."""
    b = HduBuilder()
    b.add("PRIMARY", 2, 2, 16, pack_samples("h", [1, 2, 3, 4]), first=True)

    science = [
        4, -32768, 2, 0,
        6, 8, 10, 12,
        0, 0, 0, 0,
        0, 0, 0, 0,
    ]
    b.add("SCI", 4, 4, 16, pack_samples("h", science),
          extra_cards=[("BSCALE", "0.5D0"), ("BZERO", "0"),
                       ("BLANK", "-32768")])
    flat = [
        2, 4, 2, 2,
        3, 0, 5, 6,
        2, 2, 2, 2,
        8, 8, 8, 8,
    ]
    b.add("FLAT", 4, 4, 32, pack_samples("i", flat))
    mask = [
        0, 0, 0, 1,
        0, -9, 0, 0,
        0, 0, 0, 0,
        0, 0, 0, 0,
    ]
    b.add("MASK", 4, 4, 16, pack_samples("h", mask),
          extra_cards=[("BLANK", "-9")])

    b.add("SCI2", 4, 4, 32, pack_samples("i", [0, 6, 12, 0] * 4))
    b.add("MASK2", 4, 4, 16, pack_samples("h", [0] * 16))

    bad_flat_layout = b.add("FLAT_BAD", 4, 4, 32,
                            pack_samples("i", [7] * 15 + [9]))
    b.add("BIG", 100, 100, 32,
          pack_samples("i", [((i * 2654435761) & 0x7FFFFFFF)
                             for i in range(10000)]))
    # Duplicate name, shape mismatch and every DATASUM failure mode.
    b.add("DUP", 4, 4, 16, pack_samples("h", [1] * 16))
    b.add("DUP", 4, 4, 16, pack_samples("h", [2] * 16))
    b.add("SMALL", 2, 2, 16, pack_samples("h", [0] * 4))
    b.add("NODS", 4, 4, 16, pack_samples("h", [0] * 16), datasum="missing")
    b.add("DUPDS", 4, 4, 16, pack_samples("h", [0] * 16),
          duplicate_datasum=True)
    b.add("BADDS", 4, 4, 16, pack_samples("h", [0] * 16),
          datasum="malformed")
    b.add("PADNZ", 4, 4, 16, pack_samples("h", [0] * 16),
          nonzero_padding=True)
    b.add("WRONGDS", 4, 4, 16, pack_samples("h", [0] * 16),
          datasum="wrong")
    # TRUNC is last; its padding is cut after building.
    trunc_layout = b.add("TRUNC", 4, 4, 16, pack_samples("h", [3] * 16))

    data = bytearray(b.bytes())
    # Modify FLAT_BAD pixel (3,3), outside request window (0,0,2,1).
    patch = bad_flat_layout["data_off"] + (3 * 4 + 3) * 4
    data[patch:patch + 4] = struct.pack(">i", -12345)
    # Cut 300 bytes from the tail, removing part of TRUNC's zero padding.
    data = bytes(data[:-300])
    return data, b.layout, bad_flat_layout, trunc_layout


ACCEPTANCE_REQUESTS = [
    ("SCI", "FLAT", "MASK", (0, 0, 4, 2)),    # 0 full first two rows
    ("SCI", "FLAT", "MASK", (1, 0, 2, 2)),    # 1 sub-window shares FLAT
    ("SCI2", "FLAT", "MASK2", (0, 0, 2, 2)),  # 2 different trio, same FLAT
    ("SCI", "FLAT_BAD", "MASK", (0, 0, 2, 1)),  # 3 stale DATASUM flat
    ("SCI", "FLAT", "TRUNC", (0, 0, 2, 2)),    # 4 truncated padding mask
    ("GHOST", "FLAT", "MASK", (0, 0, 1, 1)),  # 5 missing
    ("DUP", "FLAT", "MASK", (0, 0, 1, 1)),     # 6 ambiguous
    ("GHOST", "DUP", "MASK", (0, 0, 1, 1)),    # 7 missing wins over ambiguous
    ("SCI", "FLAT", "SMALL", (0, 0, 1, 1)),    # 8 shape
    ("SCI", "FLAT", "MASK", (3, 0, 2, 1)),     # 9 x+w out of bounds
    ("SCI", "FLAT", "MASK", (0, 0, 1, 257)),   # 10 too many pixels
    ("SCI", "FLAT", "NODS", (0, 0, 1, 1)),     # 11 DATASUM missing
    ("SCI", "FLAT", "DUPDS", (0, 0, 1, 1)),    # 12 DATASUM duplicate
    ("SCI", "FLAT", "BADDS", (0, 0, 1, 1)),    # 13 DATASUM malformed
    ("SCI", "FLAT", "PADNZ", (0, 0, 1, 1)),    # 14 nonzero padding
    ("SCI", "FLAT", "WRONGDS", (0, 0, 1, 1)),  # 15 checksum mismatch
]


class CalibratedCutoutsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.layout, _, cls.trunc = make_calibrated_archive()

    def test_returns_generator_in_request_order(self):
        stream = BytesIO(self.data)
        result = calibrated_cutouts(stream, ACCEPTANCE_REQUESTS)
        self.assertTrue(inspect.isgenerator(result))
        outcomes = list(result)
        self.assertEqual(len(outcomes), len(ACCEPTANCE_REQUESTS))
        reasons = [r[1] for r in outcomes if r[1] is not None]
        self.assertEqual(reasons, [
            "integrity", "integrity", "missing", "ambiguous", "missing",
            "shape", "window", "window", "integrity", "integrity",
            "integrity", "integrity", "integrity",
        ])

    def test_exact_fractions_blank_mask_and_valid_zero(self):
        outcomes = list(calibrated_cutouts(BytesIO(self.data),
                                           ACCEPTANCE_REQUESTS))
        # Request 0: whole width, rows 0..1 (8 positions, row-major).
        pixels, reason = outcomes[0]
        self.assertIsNone(reason)
        self.assertEqual(pixels, (
            Fraction(1, 1),          # (0,0) sci=2 / flat=2
            None,                    # (1,0) SCI BLANK
            Fraction(1, 2),          # (2,0) sci=1 / flat=2
            None,                    # (3,0) MASK physical 1 != 0
            Fraction(1, 1),          # (0,1) sci=3 / flat=3
            None,                    # (1,1) MASK BLANK (flat is 0 too)
            Fraction(1, 1),          # (2,1) sci=5 / flat=5
            Fraction(1, 1),           # (3,1) sci=6 / flat=6
        ))
        # Every delivered value is an exact Fraction; zero is retained as such.
        self.assertTrue(all(v is None or isinstance(v, Fraction) for v in pixels))

        # Request 1: columns 1..2, rows 0..1 -> crop order verified.
        pixels1, reason1 = outcomes[1]
        self.assertIsNone(reason1)
        self.assertEqual(pixels1, (None, Fraction(1, 2), None, Fraction(1, 1)))

        # Request 2 shares FLAT with the others; SCI2/MASK2 are unscaled.
        pixels2, reason2 = outcomes[2]
        self.assertIsNone(reason2)
        # SCI2 row0 [0,6,12,0], FLAT row0 [2,4,2,2], window cols0..1 rows0..1:
        # (0,0)=0/2 valid zero; (1,0)=6/4=3/2; (0,1)=0/3=0; (1,1)=8/0 -> flat zero
        self.assertEqual(pixels2, (
            Fraction(0, 1), Fraction(3, 2), Fraction(0, 1), None))
        self.assertIsNot(pixels2[0], None)
        self.assertEqual(pixels2[0], 0)
        self.assertIsInstance(pixels2[0], Fraction)

    def test_bad_flat_only_affects_windows_referencing_it(self):
        outcomes = list(calibrated_cutouts(BytesIO(self.data),
                                           ACCEPTANCE_REQUESTS))
        self.assertEqual(outcomes[3], (None, "integrity"))
        # Healthy windows delivered before and after the bad-flat request.
        self.assertIsNone(outcomes[0][1])
        self.assertIsNone(outcomes[1][1])
        self.assertIsNone(outcomes[2][1])

    def test_truncated_trailing_padding_is_integrity(self):
        outcomes = list(calibrated_cutouts(BytesIO(self.data),
                                           ACCEPTANCE_REQUESTS))
        self.assertEqual(outcomes[4], (None, "integrity"))
        # The truncation removed bytes from the final TRUNC HDU only.
        trunc_entry = next(L for L in self.layout if L["name"] == "TRUNC")
        self.assertLess(len(self.data),
                        trunc_entry["data_off"] + trunc_entry["padded"])

    def test_short_read_stream_matches_and_bounds_hold(self):
        # The full acceptance batch, consumed through a short-read counting
        # stream inside one tracemalloc interval: both resource caps are checked
        # against that single call.
        requests = ACCEPTANCE_REQUESTS
        plain = list(calibrated_cutouts(BytesIO(self.data), requests))

        stream = CountingShortReadStream(self.data, chunk=7)
        tracemalloc.start(25)
        consumed = list(calibrated_cutouts(stream, requests))
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertEqual(consumed, plain)

        header_total = sum(L["header_bytes"] for L in self.layout)
        # Names that resolve to exactly one HDU and are referenced by the batch.
        referenced_unique = [
            "SCI", "FLAT", "MASK", "SCI2", "MASK2", "FLAT_BAD", "TRUNC",
            "SMALL", "NODS", "DUPDS", "BADDS", "PADNZ", "WRONGDS",
        ]
        by_name = {}
        for L in self.layout:
            by_name.setdefault(L["name"], []).append(L)
        data_budget = 0
        for name in referenced_unique:
            entry = by_name[name][0]
            if name == "TRUNC":  # tail padding was cut away
                data_budget += min(entry["padded"],
                                   len(self.data) - entry["data_off"])
            else:
                data_budget += entry["padded"]
        cap = header_total + data_budget + 256 * 1024
        self.assertLessEqual(stream.bytes_read, cap)
        self.assertLessEqual(peak, 6 * 1024 * 1024)

    def test_unrelated_large_data_is_never_read(self):
        requests = [("SCI", "FLAT", "MASK", (0, 0, 2, 2))]
        stream = CountingShortReadStream(self.data, chunk=17)
        outcomes = list(calibrated_cutouts(stream, requests))
        self.assertIsNone(outcomes[0][1])
        big = next(L for L in self.layout if L["name"] == "BIG")
        start, end = big["data_off"], big["data_off"] + big["padded"]
        for offset, length in stream.ranges:
            self.assertFalse(offset < end and offset + length > start,
                             "large unrelated data region was read")

    def test_shared_hdu_data_read_once(self):
        # Five requests share FLAT; the counting stream must bill its data
        # region exactly once (its padded length), regardless of request count.
        requests = [
            ("SCI", "FLAT", "MASK", (x, y, 1, 1))
            for y in range(2) for x in range(3)
        ][:5]
        stream = CountingShortReadStream(self.data)
        list(calibrated_cutouts(stream, requests))
        flat = next(L for L in self.layout if L["name"] == "FLAT")
        # Reads overlapping the FLAT data region must total its full padded
        # size exactly once (short reads fragment but never re-read).
        overlap_bytes = 0
        for offset, length in stream.ranges:
            lo = max(offset, flat["data_off"])
            hi = min(offset + length, flat["data_off"] + flat["padded"])
            if hi > lo:
                overlap_bytes += hi - lo
        self.assertEqual(overlap_bytes, flat["padded"])

    def test_empty_archive_all_missing(self):
        outcomes = list(calibrated_cutouts(
            BytesIO(b""), [("A", "B", "C", (0, 0, 1, 1))]))
        self.assertEqual(outcomes, [(None, "missing")])

    def test_request_count_bounds(self):
        with self.assertRaises(ValueError):
            list(calibrated_cutouts(BytesIO(self.data), []))
        too_many = [("SCI", "FLAT", "MASK", (0, 0, 1, 1))] * 65
        with self.assertRaises(ValueError):
            list(calibrated_cutouts(BytesIO(self.data), too_many))

    def test_structural_errors_still_raise_fits_error(self):
        # Truncated first header block.
        with self.assertRaises(FitsError):
            list(calibrated_cutouts(BytesIO(b"SIMPLE"),
                                   [("A", "B", "C", (0, 0, 1, 1))]))

        # Repeated structural card, using the baseline helper.
        from sample import hdu
        bad = hdu([("SIMPLE", "T"), ("BITPIX", 16), ("NAXIS", 2),
                   ("NAXIS", 2)])
        with self.assertRaisesRegex(FitsError, "repeated NAXIS"):
            list(calibrated_cutouts(BytesIO(bad),
                                    [("A", "B", "C", (0, 0, 1, 1))]))

        # Pixel budget preserved.
        huge = hdu([("SIMPLE", "T"), ("BITPIX", 16), ("NAXIS", 2),
                    ("NAXIS1", 1 << 30), ("NAXIS2", 8)])
        with self.assertRaisesRegex(FitsError, "pixel budget"):
            list(calibrated_cutouts(BytesIO(huge),
                                    [("A", "B", "C", (0, 0, 1, 1))]))

    def test_exposures_still_delivers_full_frame_with_bad_datasum(self):
        # The original API keeps its original rules: DATASUM is not consulted,
        # and the deliberately non-zero padding HDU still aborts the walk
        # exactly as in the baseline.  FLAT_BAD was delivered before that.
        frames = []
        with self.assertRaises(FitsError):
            for frame in exposures(BytesIO(self.data)):
                frames.append(frame)
        names = {frame.name for frame in frames}
        self.assertIn("FLAT_BAD", names)
        bad = next(frame for frame in frames if frame.name == "FLAT_BAD")
        # The tampered final pixel is decoded from the delivered full frame.
        self.assertEqual(bad.pixels[-1], -12345)


class WindowValidationTests(unittest.TestCase):
    def _archive(self):
        b = HduBuilder()
        b.add(None, 2, 2, 16, pack_samples("h", [0] * 4), first=True)
        b.add("S", 16, 16, 16, pack_samples("h", [0] * 256))
        b.add("F", 16, 16, 32, pack_samples("i", [1] * 256))
        b.add("M", 16, 16, 16, pack_samples("h", [0] * 256))
        return b.bytes()

    def reason(self, window):
        data = self._archive()
        return list(calibrated_cutouts(
            BytesIO(data), [("S", "F", "M", window)]))[0][1]

    def test_window_rules(self):
        self.assertIsNone(self.reason((0, 0, 1, 1)))
        self.assertIsNone(self.reason((15, 15, 1, 1)))
        self.assertIsNone(self.reason((0, 0, 16, 16)))  # exactly 256 pixels
        self.assertEqual(self.reason((0, 0, 17, 16)), "window")   # >256 + OOB
        self.assertEqual(self.reason((15, 0, 2, 1)), "window")     # x+w OOB
        self.assertEqual(self.reason((0, 15, 1, 2)), "window")    # y+h OOB
        self.assertEqual(self.reason((0, 0, 1, 257)), "window")   # >256
        self.assertEqual(self.reason((-1, 0, 1, 1)), "window")
        self.assertEqual(self.reason((0, -1, 1, 1)), "window")
        self.assertEqual(self.reason((0, 0, 0, 1)), "window")
        self.assertEqual(self.reason((0, 0, 1, 0)), "window")
        self.assertEqual(self.reason((0, 0, 1.0, 1)), "window")
        self.assertEqual(self.reason((0, 0, 1, 1.0)), "window")


class DatasumVectorTests(unittest.TestCase):
    def test_checksum_matches_known_fold(self):
        # All-0xFF 2880 bytes: 720 words of 0xFFFFFFFF fold to -0.
        self.assertEqual(datasum_of(b"\xff" * BLOCK), 0xFFFFFFFF)
        self.assertEqual(datasum_of(b"\x00" * BLOCK), 0)


if __name__ == "__main__":
    unittest.main()
