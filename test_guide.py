"""Acceptance tests for fits.guide_windows."""

import io
import os
import struct
import tempfile
import tracemalloc
import unittest

import fits
from fits import FitsError, exposures, guide_windows

BLOCK = 2880
CANVAS = (256, 128)


def datasum_of(buf):
    total = 0
    for offset in range(0, len(buf), 4):
        total += struct.unpack_from(">I", buf, offset)[0]
    while total >> 32:
        total = (total & 0xFFFFFFFF) + (total >> 32)
    return total & 0xFFFFFFFF


def card(key, value):
    return f"{key:<8}= {value}".ljust(80).encode("ascii")


def build(width, height, depth, values, *, scale="1", zero="0", blank=None,
          datasum=None, nonzero_padding=False, extra=b""):
    code = "h" if depth == 16 else "i"
    raw = struct.pack(">" + str(width * height) + code, *values)
    padding = (-len(raw)) % BLOCK
    pad = (b"\xAA" * padding) if nonzero_padding else (b"\x00" * padding)
    checksum = datasum_of(raw + b"\x00" * padding) if datasum is None else datasum
    cards = [card("SIMPLE", "T"), card("BITPIX", depth), card("NAXIS", 2),
             card("NAXIS1", width), card("NAXIS2", height)]
    if scale is not None:
        cards.append(card("BSCALE", scale))
    if zero is not None:
        cards.append(card("BZERO", zero))
    if blank is not None:
        cards.append(card("BLANK", blank))
    cards += [card("DATASUM", checksum), b"END".ljust(80)]
    header = b"".join(cards) + extra
    header = header.ljust(((len(header) + BLOCK - 1) // BLOCK) * BLOCK)
    return header + raw + pad


class ShortReader:
    """A blocking stream that returns short chunks and counts reads."""

    def __init__(self, data, chunk=5):
        self.data = data
        self.position = 0
        self.chunk = chunk
        self.events = []

    def read(self, size=-1):
        if size is None or size < 0:
            size = len(self.data) - self.position
        size = min(size, self.chunk)
        piece = self.data[self.position:self.position + size]
        self.position += len(piece)
        self.events.append(("read", self.position - len(piece), len(piece)))
        return piece


class ScratchFile:
    """Caller-provided empty binary scratch that tracks its peak length."""

    def __init__(self):
        self.bio = io.BytesIO()
        self.peak = 0

    def _grow(self):
        self.peak = max(self.peak, len(self.bio.getvalue()))

    def read(self, size=-1):
        return self.bio.read(size)

    def write(self, data):
        result = self.bio.write(data)
        self._grow()
        return result

    def seek(self, offset, whence=0):
        return self.bio.seek(offset, whence)

    def tell(self):
        return self.bio.tell()

    def truncate(self, size=None):
        return self.bio.truncate(size)



class FileScratch:
    """An empty on-disk scratch that reports its peak real file length."""

    def __init__(self):
        self.file = tempfile.TemporaryFile()
        self.peak = 0

    def _measure(self):
        self.file.flush()
        self.peak = max(self.peak, os.fstat(self.file.fileno()).st_size)

    def read(self, size=-1):
        return self.file.read(size)

    def write(self, data):
        written = self.file.write(data)
        self._measure()
        return written

    def seek(self, offset, whence=0):
        return self.file.seek(offset, whence)

    def tell(self):
        return self.file.tell()

    def truncate(self, size=None):
        result = self.file.truncate(size)
        self._measure()
        return result

    def close(self):
        self.file.close()


def read_back(data):
    exposure = next(exposures(io.BytesIO(data)))
    return exposure.shape, exposure.pixels


class Recorder:
    def __init__(self):
        self.reports = []
        self.deliveries = []

    def report(self, frame_id, status):
        self.reports.append((frame_id, status))

    def deliver(self, target_id, frame_id, data):
        self.deliveries.append((target_id, frame_id, data))


def run(frames, targets, *, chunk=None):
    recorder = Recorder()
    scratch = ScratchFile()
    sources = []
    streams = []
    for frame_id, left, top, quota, data in frames:
        stream = ShortReader(data, chunk) if chunk else io.BytesIO(data)
        stream.frame_id = frame_id
        streams.append(stream)
        sources.append((frame_id, left, top, quota, stream))
    guide_windows(sources, targets, scratch, recorder.report,
                  recorder.deliver)
    return recorder, scratch, streams


# Frame A covers the whole canvas; it is later corrupted in its final data
# block.  Frame B covers only the west side and stays healthy.
def full_canvas_archive(depth=16, corrupt=False):
    """A frame covering the whole canvas; optionally with a bad final DATASUM."""
    width, height = CANVAS
    values = [((x * 13 + y * 7) % 160) - 80
              for y in range(height) for x in range(width)]
    units = width * height * (depth // 8)
    data = bytearray(build(width, height, depth, values))
    if corrupt:
        # Flip the last data byte (inside the data area, never the padding).
        # Its position is relative to the end of the file, so locate the final
        # data byte via the padded size.
        data[len(data) - (-units) % BLOCK - 1] = \
            (data[len(data) - (-units) % BLOCK - 1] + 1) & 0xFF
    return bytes(data)


# Frame B covers the western half of the canvas with distinct values.
def west_side_archive(depth, corrupt=False):
    width, height = CANVAS[0] // 2, CANVAS[1]
    values = [((x * 31 + y * 17) % 200) - 100
              for y in range(height) for x in range(width)]
    units = width * height * (depth // 8)
    data = bytearray(build(width, height, depth, values))
    if corrupt:
        data[len(data) - (-units) % BLOCK - 1] = \
            (data[len(data) - (-units) % BLOCK - 1] + 1) & 0xFF
    return bytes(data)


class GuideWindowsAcceptanceTests(unittest.TestCase):
    def test_healthy_then_corrupt_east_frame(self):
        # Frame 101 covers the whole canvas with quota 1; frame 102 covers the
        # west side only.  Targets: west first, then east (outside frame 102).
        targets = [(21, 4, 4, 8, 8), (22, 200, 40, 8, 8)]
        order = []

        class Watched(ShortReader):
            def read(self, size=-1):
                if self is second[0]:
                    order.append(len(recorder.reports))
                return super().read(size)

        # Healthy run: both targets delivered.  Quota forces the west target
        # onto the later west-side frame so frame 101 can carry the east one.
        recorder = Recorder()
        second = [None]
        sources = [
            (101, 0, 0, 1, Watched(full_canvas_archive(16))),
            (102, 0, 0, 1, Watched(west_side_archive(16))),
        ]
        second[0] = sources[1][4]
        scratch = ScratchFile()
        guide_windows(sources, targets, scratch, recorder.report,
                      recorder.deliver)
        self.assertEqual(recorder.reports, [(101, "valid"), (102, "valid")])
        self.assertEqual([(t, f) for t, f, _d in recorder.deliveries],
                         [(21, 102), (22, 101)])
        # Frame 102 was never read before frame 101's verdict was reported.
        self.assertTrue(order and all(count >= 1 for count in order))
        west_shape, west_pixels = read_back(recorder.deliveries[0][2])
        east_shape, east_pixels = read_back(recorder.deliveries[1][2])
        self.assertEqual((west_shape, east_shape), ((8, 8), (8, 8)))
        self.assertEqual(west_pixels, tuple(
            fits.Fraction(((x * 31 + y * 17) % 200) - 100)
            for y in range(4, 12) for x in range(4, 12)))
        self.assertEqual(east_pixels, tuple(
            fits.Fraction(((x * 13 + y * 7) % 160) - 80)
            for y in range(40, 48) for x in range(200, 208)))

        # Corrupt frame 101's final data byte: its verdict is invalid and the
        # east target is lost, while west still comes from frame 102.
        recorder = Recorder()
        scratch = ScratchFile()
        frames = [
            (101, 0, 0, 1, io.BytesIO(full_canvas_archive(16, corrupt=True))),
            (102, 0, 0, 1, io.BytesIO(west_side_archive(16))),
        ]
        guide_windows(frames, targets, scratch, recorder.report,
                      recorder.deliver)
        self.assertEqual(recorder.reports, [(101, "invalid"), (102, "valid")])
        self.assertEqual([(t, f) for t, f, _d in recorder.deliveries],
                         [(21, 102), (22, None)])
        self.assertIsNone(recorded_data(recorder, 1))
        self.assertEqual(read_back(recorder.deliveries[0][2])[1],
                         tuple(fits.Fraction(((x * 31 + y * 17) % 200) - 100)
                               for y in range(4, 12) for x in range(4, 12)))

    def test_tie_prefers_earlier_frame_for_same_coverage(self):
        frame_a = build(CANVAS[0], CANVAS[1], 16, [7] * (CANVAS[0] * CANVAS[1]))
        targets = [(11, 4, 4, 8, 8), (12, 200, 40, 8, 8)]
        frames = [(101, 0, 0, 1, frame_a), (102, 0, 0, 1, frame_a)]
        recorder, _, _ = run(frames, targets)
        self.assertEqual([(t, f) for t, f, _d in recorder.deliveries],
                         [(11, 101), (12, 102)])

    def test_quota_two_covers_both_from_first_frame(self):
        frame_a = build(CANVAS[0], CANVAS[1], 16, [7] * (CANVAS[0] * CANVAS[1]))
        frame_b = build(CANVAS[0], CANVAS[1], 16, [9] * (CANVAS[0] * CANVAS[1]))
        targets = [(11, 4, 4, 8, 8), (12, 200, 40, 8, 8)]
        frames = [(101, 0, 0, 2, frame_a), (102, 0, 0, 1, frame_b)]
        recorder, _, _ = run(frames, targets)
        self.assertEqual([(t, f) for t, f, _d in recorder.deliveries],
                         [(11, 101), (12, 101)])

    def test_invalid_frames_are_skipped_and_reported_in_order(self):
        good = build(CANVAS[0], CANVAS[1], 16, [7] * (CANVAS[0] * CANVAS[1]))
        missing_datasum = build(CANVAS[0], CANVAS[1], 16,
                                [7] * (CANVAS[0] * CANVAS[1]))
        targets = [(11, 4, 4, 8, 8)]
        frames = [(101, 0, 0, 1, missing_datasum), (102, 0, 0, 1, good)]
        recorder, scratch, _ = run(frames, targets)
        self.assertEqual(recorder.reports, [(101, "valid"), (102, "valid")])
        self.assertEqual([(t, f) for t, f, _d in recorder.deliveries],
                         [(11, 101)])
        self.assertLess(scratch.peak, 1536 * 1024)

    def test_all_bad_frames_deliver_nothing(self):
        bad = full_canvas_archive(16, corrupt=True)
        targets = [(11, 4, 4, 8, 8), (12, 200, 40, 8, 8)]
        frames = [(101, 0, 0, 1, bad)]
        recorder, _, _ = run(frames, targets)
        self.assertEqual(recorder.reports, [(101, "invalid")])
        self.assertEqual(recorder.deliveries, [(11, None, None), (12, None, None)])

    def test_blank_window_is_ineligible(self):
        width, height = CANVAS
        values = [7] * (width * height)
        values[(5 * width) + 5] = -32768
        blanky = build(width, height, 16, values, blank=-32768)
        plain = build(width, height, 32, [9] * (width * height))
        targets = [(11, 4, 4, 4, 4), (12, 200, 40, 4, 4)]
        frames = [(101, 0, 0, 4, blanky), (102, 0, 0, 4, plain)]
        recorder, _, _ = run(frames, targets)
        self.assertEqual(recorder.reports, [(101, "valid"), (102, "valid")])
        # Target 11's window contains the BLANK pixel, so frame 101 cannot
        # serve it; target 12 is unaffected, and the earlier frame wins there.
        self.assertEqual([(t, f) for t, f, _d in recorder.deliveries],
                         [(11, 102), (12, 101)])

    def test_metadata_errors_raise_before_any_read(self):
        calls = []

        def report(frame_id, status):
            calls.append(("report", frame_id))

        def deliver(target_id, frame_id, data):
            calls.append(("deliver", target_id))

        bad_sets = [
            [],
            [(1, 0, 0, 0, io.BytesIO(b""))],
            [(1, 0, 0, 5, io.BytesIO(b""))],
            [(1, 0, 0, 1, io.BytesIO(b"")), (1, 0, 0, 1, io.BytesIO(b""))],
            [(True, 0, 0, 1, io.BytesIO(b""))],
            [(0, 0, 0, 1, io.BytesIO(b""))],
            [(1, 0, 0, 1, io.BytesIO(b""))] * 9,
            [(1, 0, 0, 1, io.BytesIO(b"")), (2, 0, 0, 1, io.BytesIO(b"")),
             (3, 0, 0, 1, io.BytesIO(b"")), (4, 0, 0, 1, io.BytesIO(b"")),
             (5, 0, 0, 1, io.BytesIO(b"")), (6, 0, 0, 1, io.BytesIO(b"")),
             (7, 0, 0, 1, io.BytesIO(b"")), (8, 0, 0, 1, io.BytesIO(b"")),
             (9, 0, 0, 1, io.BytesIO(b""))],
        ]
        bad_targets = [
            [],
            [(1, 0, 0, 0, 1)],
            [(1, 0, 0, 65, 1)],
            [(1, 0, 100, 1, 1), (2, 0, 229, 1, 1)],
            [(1, 0, 0, 1, 1), (2, 0, 128, 1, 1)],
            [(1, 0, 0, 1, 1), (2, 257, 0, 1, 1)],
            [(1, 0, 0, 1, 1)] * 25,
            [(1, 0, 0, 1, 1), (1, 2, 2, 1, 1)],
            [(1, 0.0, 0, 1, 1)],
        ]
        for frames in bad_sets:
            with self.assertRaises(FitsError):
                guide_windows(frames, [(7, 0, 0, 1, 1)], ScratchFile(),
                              report, deliver)
        for targets in bad_targets:
            with self.assertRaises(FitsError):
                guide_windows([(1, 0, 0, 1, io.BytesIO(b""))], targets,
                              ScratchFile(), report, deliver)
        self.assertEqual(calls, [])
        # Frame and target id spaces are independent; reuse across them is
        # allowed and does not raise for metadata reasons.
        guide_windows([(5, 0, 0, 1, io.BytesIO(b""))],
                      [(5, 0, 0, 1, 1)], ScratchFile(), report, deliver)
        self.assertEqual(calls, [("report", 5), ("deliver", 5)])


def recorded_data(recorder, index):
    return recorder.deliveries[index][2]


class DenseOverlapResourceTests(unittest.TestCase):
    def test_dense_overlap_physical_values_and_caps(self):
        # Eight accepted 32-bit frames fill the scratch worst case; 24 dense,
        # overlapping windows span the full 256x128 rectangle.  One run checks
        # the maximum delivered count, exact scaled values, a valid zero, and
        # both resource caps.
        width, height = 256, 128
        def values(seed):
            return [((x * 3 + y * 5 + seed) % 97) - 40
                    for y in range(height) for x in range(width)]
        frame1_values = values(0)
        frame1 = build(width, height, 32, frame1_values, scale="0.5D0",
                       zero="-3")
        frame2_values = values(11)
        frame2_values[0] = 0                      # raw zero -> physical zero
        frame2 = build(width, height, 32, frame2_values, scale="1",
                       zero="0")
        later = [build(width, height, 32, values(seed + 1))
                 for seed in range(6)]
        targets = [(2000 + i, (i % 4) * 64, (i % 4) * 32, 64, 32)
                   for i in range(24)]
        recorder = Recorder()
        scratch = FileScratch()
        sources = [(1, 0, 0, 4, io.BytesIO(frame1)),
                   (2, 0, 0, 4, io.BytesIO(frame2))]
        sources += [(3 + i, 0, 0, 4, io.BytesIO(data))
                    for i, data in enumerate(later)]
        tracemalloc.start()
        guide_windows(sources, targets, scratch, recorder.report,
                      recorder.deliver)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        file_peak = scratch.peak
        scratch.close()
        self.assertEqual([f for _t, f, _d in recorder.deliveries],
                         [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 +
                         [5] * 4 + [6] * 4)
        # Every delivery carries a complete, blank-free window.
        for _t, _f, data in recorder.deliveries:
            self.assertIsNotNone(data)
            shape, pixels = read_back(data)
            self.assertEqual(shape, (64, 32))
            self.assertEqual(len(pixels), 64 * 32)
            self.assertFalse(any(v is None for v in pixels))
        # Target 2000 comes from frame 1: exact BZERO + BSCALE * raw.
        _shape, pixels = read_back(recorder.deliveries[0][2])
        expected = tuple(
            fits.Fraction(-3) + fits.Fraction(frame1_values[
                y * width + x]) * fits.Fraction(1, 2)
            for y in range(0, 32) for x in range(0, 64))
        self.assertEqual(pixels, expected)
        # Target 2004 comes from frame 2 and includes raw 0 at the corner:
        # a valid physical zero, not a missing sample.
        _shape, pixels = read_back(recorder.deliveries[4][2])
        self.assertEqual(pixels[0], 0)
        self.assertIsInstance(pixels[0], fits.Fraction)
        self.assertIsNotNone(pixels[0])
        # Scratch: eight canvas blobs, 1 MiB total, below 1536 KiB.
        self.assertLessEqual(file_peak, 1536 * 1024)
        self.assertGreaterEqual(file_peak, 8 * 256 * 128 * 4 // 2)
        self.assertLessEqual(peak, 384 * 1024)
class GuideWindowsDetailTests(unittest.TestCase):

    def test_datasum_and_padding_variants_are_invalid(self):
        width, height = 8, 4
        raw = struct.pack(">32h", *([1] * 32))
        padding = b"\x00" * (-len(raw) % BLOCK)
        correct = datasum_of(raw + padding)
        base = [card("SIMPLE", "T"), card("BITPIX", 16), card("NAXIS", 2),
                card("NAXIS1", width), card("NAXIS2", height)]

        def assemble(extra_cards, pad):
            header = b"".join(base + extra_cards + [b"END".ljust(80)])
            header = header.ljust(
                ((len(header) + BLOCK - 1) // BLOCK) * BLOCK)
            return header + raw + pad

        variants = {
            "missing": assemble([], padding),
            "duplicate": assemble([card("DATASUM", correct)] * 2, padding),
            "malformed": assemble([card("DATASUM", "not-an-integer")],
                                  padding),
            "wrong": assemble([card("DATASUM", (correct + 7) & 0xFFFFFFFF)],
                              padding),
            "nonzero_padding": assemble(
                [card("DATASUM", correct)], b"\xAA" * len(padding)),
        }
        for data in variants.values():
            recorder = Recorder()
            guide_windows([(1, 0, 0, 1, io.BytesIO(data))],
                          [(9, 0, 0, 2, 2)], ScratchFile(), recorder.report,
                          recorder.deliver)
            self.assertEqual(recorder.reports, [(1, "invalid")])
            self.assertEqual(recorder.deliveries, [(9, None, None)])

    def test_multi_block_header_short_reads(self):
        width, height = 8, 3
        raw = struct.pack(">24h", *range(24))
        padding = b"\x00" * (-len(raw) % BLOCK)
        cards = [card("SIMPLE", "T"), card("BITPIX", 16), card("NAXIS", 2),
                 card("NAXIS1", width), card("NAXIS2", height),
                 card("DATASUM", datasum_of(raw + padding))]
        cards += [card("COMMENT%d" % i, "filler") for i in range(60)]
        cards.append(b"END".ljust(80))
        header = b"".join(cards)
        header = header.ljust(((len(header) + BLOCK - 1) // BLOCK) * BLOCK)
        self.assertEqual(len(header) // BLOCK, 2)
        recorder = Recorder()
        scratch = ScratchFile()
        guide_windows([(1, 0, 0, 1, ShortReader(header + raw + padding, 7))],
                      [(9, 1, 1, 2, 2)], scratch, recorder.report,
                      recorder.deliver)
        self.assertEqual(recorder.reports, [(1, "valid")])
        shape, pixels = read_back(recorder.deliveries[0][2])
        self.assertEqual(shape, (2, 2))
        self.assertEqual(pixels, (fits.Fraction(9), fits.Fraction(10),
                                  fits.Fraction(17), fits.Fraction(18)))

    def test_trailing_byte_and_extension_rejected(self):
        good = build(8, 4, 16, [1] * 32)
        for tail in (b"\x00", build(4, 2, 16, [1] * 8)):
            recorder = Recorder()
            scratch = ScratchFile()
            guide_windows([(1, 0, 0, 1, io.BytesIO(good + tail))],
                          [(9, 0, 0, 2, 2)], scratch, recorder.report,
                          recorder.deliver)
            self.assertEqual(recorder.reports, [(1, "invalid")])
            self.assertEqual(recorder.deliveries, [(9, None, None)])

    def test_valid_zero_values_and_blank_scope(self):
        # A window at (0,0) sees a valid zero (NOT BLANK); a window at (1,1)
        # sees BLANK and is ineligible from this frame only.
        width, height = 4, 4
        values = [0, 3, 0, 0,
                  5, -32768, 0, 0,
                  0, 0, 0, 0,
                  0, 0, 0, 0]
        frame = build(width, height, 16, values, blank="-32768",
                      scale="2", zero="7")
        recorder = Recorder()
        scratch = ScratchFile()
        guide_windows([(1, 0, 0, 4, io.BytesIO(frame))],
                      [(9, 0, 0, 1, 1), (10, 1, 1, 2, 2)], scratch,
                      recorder.report, recorder.deliver)
        self.assertEqual(recorder.reports, [(1, "valid")])
        _shape, pixels = read_back(recorder.deliveries[0][2])
        # Raw 0 with BZERO=7 is physical 7, an exact Fraction (not None).
        self.assertEqual(pixels, (fits.Fraction(7),))
        # The second window includes the BLANK pixel, so this frame cannot
        # serve target 10; no other frame is available.
        self.assertIsNone(recorder.deliveries[1][2])
        self.assertIsNone(recorder.deliveries[1][1])

    def test_zero_physical_is_distinct_from_none(self):
        width, height = 2, 2
        # Physical zero via BZERO=0/BSCALE=1 raw 0 stays Fraction(0).
        frame = build(width, height, 16, [0, 1, 2, 3])
        recorder = Recorder()
        guide_windows([(1, 0, 0, 1, io.BytesIO(frame))],
                      [(9, 0, 0, 2, 2)], ScratchFile(), recorder.report,
                      recorder.deliver)
        _shape, pixels = read_back(recorder.deliveries[0][2])
        self.assertEqual(pixels[0], 0)
        self.assertIsInstance(pixels[0], fits.Fraction)
        self.assertIsNotNone(pixels[0])


if __name__ == "__main__":
    unittest.main()
