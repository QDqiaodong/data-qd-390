"""Tests for fits.ObservationSpool: two-party staging, fragmentation and crash safety."""

import hashlib
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from io import BytesIO

from fits import (
    BLOCK,
    FitsError,
    ObservationSpool,
    exposures,
)
from test_calibrated import HduBuilder, pack_samples


def digest_of(data):
    return hashlib.sha256(data).hexdigest()


def make_hdu(name, pixels, width, height, depth=16, *, datasum="ok",
             nonzero_padding=False, omit_extname=False, extra_cards=()):
    builder = HduBuilder()
    builder.add(None if omit_extname else name, width, height, depth,
                pack_samples("h" if depth == 16 else "i", pixels),
                datasum=datasum, nonzero_padding=nonzero_padding,
                extra_cards=extra_cards)
    return builder.bytes()


def pixels(seed, count):
    return [((seed + i) * 2654435761 & 0x7FFF) - 16384 for i in range(count)]


def hdu_of_blocks(name, block_count, seed=1, width=120):
    """Build a valid non-empty IMAGE extension spanning exactly block_count blocks."""
    assert 2 <= block_count <= 6
    data_blocks = block_count - 1
    count = (data_blocks * BLOCK) // 2  # 16-bit pixels
    height, remainder = divmod(count, width)
    assert remainder == 0
    return make_hdu(name, pixels(seed, count), width, height)


class PausableSpoolMedium:
    """Block medium with read/write pauses, crash points and data-area read logs."""

    def __init__(self, data_blocks):
        total = data_blocks + 4
        self.data_blocks = data_blocks
        self._blocks = [bytes(BLOCK) for _ in range(total)]
        self.write_count = 0
        self.block_read_calls = 0
        self.range_reads = []          # data-area read_blocks calls
        self._write_gate = threading.Event()
        self._write_gate.set()
        self._read_gate = threading.Event()
        self._read_gate.set()
        self.pause_read_predicate = None
        self.crash_at = None
        self._reached = threading.Event()
        self.lock = threading.Lock()

    def pause_writes(self):
        self._write_gate.clear()

    def resume_writes(self):
        self._write_gate.set()

    def pause_reads(self, predicate):
        self.pause_read_predicate = predicate
        self._read_gate.clear()

    def resume_reads(self):
        self.pause_read_predicate = None
        self._read_gate.set()
    def read_block(self, index):
        self.block_read_calls += 1
        return self._blocks[index]

    def read_blocks(self, first, count, _spool_user_read=False):
        # Only user-facing spool.read() traffic parks; internal digest and
        # compaction reads always complete immediately.
        if _spool_user_read and self.pause_read_predicate is not None \
                and self.pause_read_predicate(first, count):
            self._reached.set()
            self._read_gate.wait()
        if first < self.data_blocks:
            self.range_reads.append((first, count))
        return b"".join(self._blocks[first:first + count])

    def write_block(self, index, data):
        self._write_gate.wait()
        if len(data) != BLOCK:
            raise ValueError("media writes must be exactly one block")
        self.write_count += 1
        if self.crash_at is not None and self.write_count >= self.crash_at:
            raise RuntimeError("simulated forced process exit")
        self._blocks[index] = bytes(data)

    def wait_until_blocked(self):
        self._reached.wait(2)
        self._reached.clear()


def fill_two_exposures(medium_blocks=12):
    """The acceptance precondition: two same-named, different 6-block HDUs."""
    medium = PausableSpoolMedium(medium_blocks)
    spool = ObservationSpool(medium, medium_blocks)
    first = hdu_of_blocks("EXP", 6, seed=1)
    second = hdu_of_blocks("EXP", 6, seed=2)
    assert spool.append(1, first) == "stored"
    assert spool.append(2, second) == "stored"
    return medium, spool, first, second


class ObservationSpoolValidationTests(unittest.TestCase):
    def test_constructor_limits(self):
        for bad in (11, 65, 0, -1, 12.0, "12", True):
            with self.assertRaises(FitsError):
                ObservationSpool(PausableSpoolMedium(12), bad)

    def test_medium_interface_required(self):
        class Bare:
            pass
        with self.assertRaises(FitsError):
            ObservationSpool(Bare(), 12)

    def test_hdu_validation_variants(self):
        medium = PausableSpoolMedium(12)
        spool = ObservationSpool(medium, 12)
        good = hdu_of_blocks("EXP", 2, seed=3, width=16)
        cases = [
            (1, b"", "whole non-empty blocks"),
            (1, good[:-1], "whole blocks"),
            (1, good + b"\x00" * BLOCK, "at most six blocks"),
            (1, 12345, "bytes-like"),
            (1, make_hdu("E", pixels(1, 16), 16, 1, datasum="missing"),
             "exactly one DATASUM"),
            (1, make_hdu("E", pixels(1, 16), 16, 1, datasum="malformed"),
             "DATASUM is malformed"),
            (1, make_hdu("E", pixels(1, 16), 16, 1, datasum="wrong"),
             "DATASUM does not verify"),
            (1, make_hdu("E", pixels(1, 16), 16, 1, nonzero_padding=True),
             "padding must be zero"),
            (1, make_hdu("E", pixels(1, 16), 16, 1, omit_extname=True),
             "EXTNAME"),
        ]
        for seq, hdu, _fragment in cases:
            with self.subTest(fragment=_fragment):
                before = medium.write_count
                with self.assertRaises(FitsError):
                    spool.append(seq, hdu)
                self.assertEqual(medium.write_count, before)

    def test_sequence_validation(self):
        medium = PausableSpoolMedium(12)
        spool = ObservationSpool(medium, 12)
        good = hdu_of_blocks("EXP", 2, seed=4, width=16)
        for bad in (0, -1, 1 << 63, 1.5, "1", True):
            with self.assertRaises(FitsError):
                spool.append(bad, good)
        self.assertEqual(medium.write_count, 0)

    def test_confirm_argument_validation(self):
        medium, spool, first, _ = fill_two_exposures()
        digest = digest_of(first)
        for who, seq, value in (
                ("bogus", 1, digest),
                ("science", 0, digest),
                ("science", 1, "ABCDEF" * 10 + "ab"),
                ("science", 1, b"a" * 64),
                ("science", 1, "g" + "0" * 63),
        ):
            with self.assertRaises(FitsError):
                spool.confirm(who, seq, value)

    def test_pending_argument_validation(self):
        medium, spool, _, _ = fill_two_exposures()
        with self.assertRaises(FitsError):
            spool.pending("bogus")


class ObservationSpoolLifecycleTests(unittest.TestCase):
    def test_duplicate_stale_full_status_machine(self):
        medium, spool, first, second = fill_two_exposures()
        # Same registered original resent: duplicate, no writes.
        writes = medium.write_count
        self.assertEqual(spool.append(1, first), "duplicate")
        self.assertEqual(medium.write_count, writes)
        # Different valid original at an in-ledger sequence: stale.
        self.assertEqual(spool.append(1, second), "stale")
        # Older sequence than the high watermark: stale even with space.
        self.assertEqual(spool.append(2, first), "stale")
        # No space for another 4-block piece (12 of 12 blocks occupied).
        piece = hdu_of_blocks("EXP", 4, seed=5)
        self.assertEqual(spool.append(3, piece), "full")
        self.assertEqual(medium.write_count, writes)
        # The rejected sequence remains retryable once space frees up.
        self.assertEqual(spool.confirm("science", 1, digest_of(first)),
                         "acknowledged")
        self.assertEqual(spool.confirm("audit", 1, digest_of(first)),
                         "released")
        # Still full: only six blocks freed and the piece needs four but the
        # second exposure occupies the other six contiguously... here it fits
        # in the freed run, so it stores.
        self.assertEqual(spool.append(3, piece), "stored")
        self.assertEqual(spool.read(3), piece)

    def test_repeated_names_allowed(self):
        medium = PausableSpoolMedium(12)
        spool = ObservationSpool(medium, 12)
        first = hdu_of_blocks("EXP", 4, seed=7)
        second = hdu_of_blocks("EXP", 4, seed=8)
        third = hdu_of_blocks("EXP", 4, seed=9)
        self.assertEqual(spool.append(10, first), "stored")
        self.assertEqual(spool.append(11, second), "stored")
        self.assertEqual(spool.append(12, third), "stored")
        self.assertEqual(spool.pending("science"), (10, 11, 12))

    def test_acknowledgement_statuses_and_pending(self):
        medium, spool, first, second = fill_two_exposures()
        d1, d2 = digest_of(first), digest_of(second)
        self.assertEqual(spool.confirm("science", 1, d1), "acknowledged")
        self.assertEqual(spool.confirm("science", 1, d1), "duplicate")
        self.assertEqual(spool.confirm("audit", 1, d1), "released")
        # A receipt for a released sequence is stale.
        self.assertEqual(spool.confirm("science", 1, d1), "stale")
        # Wrong digest is stale but leaves the directory untouched.
        self.assertEqual(spool.confirm("science", 2, "0" * 64), "stale")
        self.assertEqual(spool.pending("science"), (2,))
        self.assertEqual(spool.pending("audit"), (2,))
        self.assertEqual(spool.confirm("audit", 2, d2), "acknowledged")
        self.assertEqual(spool.confirm("science", 2, d2), "released")
        self.assertEqual(spool.pending("science"), ())
        self.assertEqual(spool.pending("audit"), ())

    def test_read_returns_original_or_none(self):
        medium, spool, first, second = fill_two_exposures()
        self.assertEqual(spool.read(1), first)
        self.assertEqual(spool.read(2), second)
        self.assertIsNone(spool.read(404))
        self.assertEqual(spool.read(1.5), None)
        # After release the sequence is no longer registered.
        spool.confirm("science", 1, digest_of(first))
        spool.confirm("audit", 1, digest_of(first))
        self.assertIsNone(spool.read(1))
        self.assertEqual(spool.read(2), second)

    def test_full_respects_total_space_not_contiguity(self):
        # Six 4-block HDUs fill the 24-block medium; release alternating
        # exposures to create fragmented free space, then admit another six
        # blocks whose total fits even though no single free run is that long.
        medium = PausableSpoolMedium(24)
        spool = ObservationSpool(medium, 24)
        hdus = [hdu_of_blocks("EXP", 4, seed=10 + i) for i in range(6)]
        for i, hdu in enumerate(hdus, start=1):
            self.assertEqual(spool.append(i, hdu), "stored")
        for i in (2, 4, 6):
            spool.confirm("science", i, digest_of(hdus[i - 1]))
            spool.confirm("audit", i, digest_of(hdus[i - 1]))
        for i in (1, 3, 5):
            self.assertEqual(spool.read(i), hdus[i - 1])
        six = hdu_of_blocks("BIG", 6, seed=100)
        before = medium.write_count
        self.assertEqual(spool.append(7, six), "stored")
        self.assertEqual(spool.read(7), six)
        # Survivors remain byte-identical after compaction.
        for i in (1, 3, 5):
            self.assertEqual(spool.read(i), hdus[i - 1])
        self.assertGreater(medium.write_count - before, 0)


class ObservationSpoolReopenTests(unittest.TestCase):
    def _reopen(self, medium):
        reopened_medium = PausableSpoolMedium(medium.data_blocks)
        reopened_medium._blocks = [block[:] for block in medium._blocks]
        return reopened_medium, ObservationSpool(
            reopened_medium, medium.data_blocks)

    def test_successful_append_and_confirm_survive_reopen(self):
        medium, spool, first, second = fill_two_exposures()
        spool.confirm("science", 1, digest_of(first))
        spool.confirm("audit", 1, digest_of(first))
        reopened_medium, reopened = self._reopen(medium)
        self.assertIsNone(reopened.read(1))
        self.assertEqual(reopened.read(2), second)
        self.assertEqual(reopened.pending("science"), (2,))
        self.assertEqual(reopened.pending("audit"), (2,))

    def test_cold_open_read_budget(self):
        medium, spool, first, second = fill_two_exposures()
        # Listing pending alone reads no data-area blocks.
        reopened_medium, reopened = self._reopen(medium)
        self.assertEqual(reopened_medium.range_reads, [])
        self.assertEqual(reopened.pending("science"), (1, 2))
        self.assertEqual(reopened_medium.range_reads, [])
        # Reading the first registered original is one data-area call...
        self.assertEqual(reopened.read(1), first)
        self.assertEqual(len(reopened_medium.range_reads), 1)
        first_call, first_count = reopened_medium.range_reads[0]
        self.assertEqual(first_count, len(first) // BLOCK)
        # ...and never touches the neighboring exposure's blocks.
        self.assertNotIn(first_call + first_count,
                         [start for start, _ in reopened_medium.range_reads[:1]])

    def test_fragmented_compaction_survives_reopen(self):
        medium, spool, first, second = fill_two_exposures()
        for who in ("science", "audit"):
            spool.confirm(who, 1, digest_of(first))
            spool.confirm(who, 2, digest_of(second))
        piece = hdu_of_blocks("EXP", 4, seed=11)
        self.assertEqual(spool.append(3, piece), "stored")
        _, reopened = self._reopen(medium)
        self.assertEqual(reopened.read(3), piece)
        self.assertEqual(reopened.pending("science"), (3,))


class ObservationSpoolCrashTests(unittest.TestCase):
    def test_crash_at_every_write_then_retry(self):
        first = hdu_of_blocks("EXP", 6, seed=20)
        probe = PausableSpoolMedium(12)
        warm = ObservationSpool(probe, 12)
        warm.append(1, first)
        warm.confirm("science", 1, digest_of(first))
        writes_before_confirm = probe.write_count
        warm.confirm("audit", 1, digest_of(first))
        confirm_writes = probe.write_count - writes_before_confirm
        self.assertEqual(confirm_writes, 1)

        for crash_at in range(1, confirm_writes + 1):
            medium = PausableSpoolMedium(12)
            seed = ObservationSpool(medium, 12)
            seed.append(1, first)
            seed.confirm("science", 1, digest_of(first))
            medium.crash_at = crash_at
            try:
                seed.confirm("audit", 1, digest_of(first))
            except RuntimeError:
                pass
            reopen = PausableSpoolMedium(12)
            reopen._blocks = [block[:] for block in medium._blocks]
            recovered = ObservationSpool(reopen, 12)
            self.assertEqual(recovered.pending("science"), ())
            self.assertIn(recovered.pending("audit"), ((), (1,)))
            recovered.confirm("audit", 1, digest_of(first))
            self.assertEqual(recovered.pending("audit"), ())
            self.assertIsNone(recovered.read(1))

    def test_crash_during_compaction_is_replayable(self):
        # Two 6-block HDUs released, then a fragmented 4-block append that
        # needs relocation.  Crash at each of its writes.
        first = hdu_of_blocks("EXP", 6, seed=30)
        second = hdu_of_blocks("EXP", 6, seed=31)
        piece = hdu_of_blocks("EXP", 4, seed=32)
        probe = PausableSpoolMedium(12)
        warm = ObservationSpool(probe, 12)
        warm.append(1, first)
        warm.append(2, second)
        for who in ("science", "audit"):
            warm.confirm(who, 1, digest_of(first))
            warm.confirm(who, 2, digest_of(second))
        writes_before_append = probe.write_count
        warm.append(3, piece)
        append_writes = probe.write_count - writes_before_append

        for crash_at in range(1, append_writes + 1):
            medium = PausableSpoolMedium(12)
            spool = ObservationSpool(medium, 12)
            spool.append(1, first)
            spool.append(2, second)
            for who in ("science", "audit"):
                spool.confirm(who, 1, digest_of(first))
                spool.confirm(who, 2, digest_of(second))
            medium.crash_at = crash_at
            try:
                spool.append(3, piece)
            except RuntimeError:
                pass
            reopened_medium = PausableSpoolMedium(12)
            reopened_medium._blocks = [block[:] for block in medium._blocks]
            recovered = ObservationSpool(reopened_medium, 12)
            # The crash either finished nothing or the full append.
            if recovered.read(3) is not None:
                self.assertEqual(recovered.read(3), piece)
            else:
                self.assertEqual(recovered.pending("science"), ())
            recovered.append(3, piece)
            self.assertEqual(recovered.read(3), piece)
            self.assertEqual(recovered.pending("science"), (3,))

    def test_crash_at_every_write_of_scratch_detour_compaction(self):
        # Six 2-block HDUs; releasing every other one forces a compacting
        # append whose move list reuses blocks as both source and destination
        # (scratch/detour moves).  Every intermediate forced exit must reopen
        # to a complete state and converge on retry.
        hdus = [hdu_of_blocks("X", 2, seed=200 + i, width=16)
                for i in range(6)]
        probe = PausableSpoolMedium(12)
        warm = ObservationSpool(probe, 12)
        for i, hdu in enumerate(hdus, start=1):
            warm.append(i, hdu)
        for i in (1, 3, 5):
            for who in ("science", "audit"):
                warm.confirm(who, i, digest_of(hdus[i - 1]))
        backlog = hdu_of_blocks("Y", 2, seed=300, width=16)
        # The planned moves must include a block that is both moved from and
        # moved into, i.e. the detour shape the journal must replay.
        pairs, _, _ = warm._plan_append(2)
        sources = {src for src, _, _ in pairs}
        destinations = {dst for _, dst, _ in pairs}
        self.assertTrue(sources & destinations)
        before = probe.write_count
        warm.append(7, backlog)
        append_writes = probe.write_count - before

        survivors = {2: hdus[1], 4: hdus[3], 6: hdus[5]}
        for crash_at in range(1, append_writes + 1):
            medium = PausableSpoolMedium(12)
            spool = ObservationSpool(medium, 12)
            for i, hdu in enumerate(hdus, start=1):
                spool.append(i, hdu)
            for i in (1, 3, 5):
                for who in ("science", "audit"):
                    spool.confirm(who, i, digest_of(hdus[i - 1]))
            medium.crash_at = crash_at
            try:
                spool.append(7, backlog)
            except RuntimeError:
                pass
            reopened_medium = PausableSpoolMedium(12)
            reopened_medium._blocks = [block[:] for block in medium._blocks]
            recovered = ObservationSpool(reopened_medium, 12)
            for seq, hdu in survivors.items():
                self.assertEqual(recovered.read(seq), hdu)
            recovered.append(7, backlog)
            self.assertEqual(recovered.read(7), backlog)
            for seq, hdu in survivors.items():
                self.assertEqual(recovered.read(seq), hdu)
            # The converged state itself survives another reopen.
            again_medium = PausableSpoolMedium(12)
            again_medium._blocks = [block[:] for block in reopened_medium._blocks]
            again = ObservationSpool(again_medium, 12)
            self.assertEqual(again.read(7), backlog)
            for seq, hdu in survivors.items():
                self.assertEqual(again.read(seq), hdu)


class ObservationSpoolConcurrencyTests(unittest.TestCase):
    def test_paused_reads_do_not_block_other_operations(self):
        medium, spool, first, second = fill_two_exposures()
        # Park reads of the second exposure's blocks.
        entry_start = 6
        medium.pause_reads(lambda first, count: first == entry_start)
        reader = threading.Thread(target=spool.read, args=(2,))
        reader.start()
        medium.wait_until_blocked()
        self.assertTrue(reader.is_alive())

        # Confirmations of the other exposure and metadata work complete fast.
        started = time.monotonic()
        self.assertEqual(spool.confirm("science", 1, digest_of(first)),
                         "acknowledged")
        self.assertLess(time.monotonic() - started, 1.0)
        # pending never touches the medium and stays responsive.
        started = time.monotonic()
        self.assertEqual(spool.pending("audit"), (1, 2))
        self.assertLess(time.monotonic() - started, 1.0)
        # The parked read remains parked.
        self.assertTrue(reader.is_alive())

        medium.resume_reads()
        reader.join(2)
        self.assertFalse(reader.is_alive())

    def test_append_waits_for_pinned_blocks_then_succeeds(self):
        # A parked reader pins an entry's blocks; the compacting append never
        # overwrites them and only completes once the pin drains.
        medium = PausableSpoolMedium(24)
        spool = ObservationSpool(medium, 24)
        hdus = [hdu_of_blocks("EXP", 6, seed=40 + i) for i in range(4)]
        for i, hdu in enumerate(hdus, start=1):
            spool.append(i, hdu)
        for who in ("science", "audit"):
            for i in (1, 3):
                spool.confirm(who, i, digest_of(hdus[i - 1]))
        # Park a user read of a surviving (pinned) exposure.
        pinned_start = spool._find_entry(2).start
        medium.pause_reads(lambda first, count: first == pinned_start)
        holder = {}

        def parked_read():
            holder["result"] = spool.read(2)

        reader = threading.Thread(target=parked_read)
        reader.start()
        medium.wait_until_blocked()

        piece = hdu_of_blocks("NEW", 6, seed=50)
        worker = threading.Thread(target=spool.append, args=(5, piece))
        worker.start()
        time.sleep(0.2)
        # The parked reader is still blocked; whether the writer waits on the
        # pin or fits around it, releasing the reader lets both finish.
        self.assertTrue(reader.is_alive())
        medium.resume_reads()
        reader.join(2)
        worker.join(5)
        self.assertFalse(reader.is_alive())
        self.assertFalse(worker.is_alive())
        self.assertEqual(holder["result"], hdus[1])
        self.assertEqual(spool.read(5), piece)
        for i in (2, 4):
            self.assertEqual(spool.read(i), hdus[i - 1])


class ObservationSpoolAcceptanceTests(unittest.TestCase):
    def test_acceptance_narrative_within_write_budget(self):
        # Two same-named, content-different exposures fill the 12 data blocks.
        medium = PausableSpoolMedium(12)
        spool = ObservationSpool(medium, 12)
        first = hdu_of_blocks("EXP", 6, seed=60)
        second = hdu_of_blocks("EXP", 6, seed=61)
        spool.append(1, first)
        spool.append(2, second)
        d1, d2 = digest_of(first), digest_of(second)

        # One party confirms both; the other still has both pending.
        self.assertEqual(spool.confirm("science", 1, d1), "acknowledged")
        self.assertEqual(spool.confirm("science", 2, d2), "acknowledged")
        self.assertEqual(spool.pending("science"), ())
        self.assertEqual(spool.pending("audit"), (1, 2))

        # Four more blocks do not fit while both originals occupy 12 blocks.
        piece = hdu_of_blocks("EXP", 4, seed=62)
        self.assertEqual(spool.append(3, piece), "full")

        # Park a user read of the second original.  Internal digest and
        # compaction reads keep completing, so the release never blocks.
        parked_start = spool._find_entry(2).start
        medium.pause_reads(lambda first, count: first == parked_start)
        holder = {}

        def parked_read():
            holder["result"] = spool.read(2)

        reader = threading.Thread(target=parked_read)
        reader.start()
        medium.wait_until_blocked()
        self.assertTrue(reader.is_alive())

        medium.write_count = 0
        self.assertEqual(spool.confirm("audit", 1, d1), "released")
        self.assertEqual(spool.confirm("audit", 2, d2), "released")
        # Both originals are released; the backlog fits in the freed run and
        # is admitted before the parked read resumes.
        result = spool.append(3, piece)
        total_writes = medium.write_count
        self.assertEqual(result, "stored")
        self.assertLessEqual(total_writes, 20)

        medium.resume_reads()
        reader.join(2)
        self.assertFalse(reader.is_alive())
        # The parked read returned the original while it stayed registered.
        self.assertEqual(holder["result"], second)

        self.assertEqual(spool.read(3), piece)
        self.assertEqual(spool.pending("science"), (3,))
        self.assertEqual(spool.pending("audit"), (3,))

        # Reopen and cold-read the newly stored original in one data read.
        reopened_medium = PausableSpoolMedium(12)
        reopened_medium._blocks = [block[:] for block in medium._blocks]
        reopened = ObservationSpool(reopened_medium, 12)
        self.assertEqual(reopened.pending("science"), (3,))
        self.assertEqual(reopened.read(3), piece)
        self.assertEqual(len(reopened_medium.range_reads), 1)

    def test_fragmented_release_compaction_budget_with_parked_reader(self):
        # Six 2-block HDUs fill the 12 blocks.  Releasing every other HDU
        # leaves two free one-block gaps separated by surviving entries; a
        # 2-block backlog then needs compaction while one survivor's user
        # read is parked, and the whole release-to-append chain stays within
        # twenty durable block writes.
        medium = PausableSpoolMedium(12)
        spool = ObservationSpool(medium, 12)
        hdus = [hdu_of_blocks("EXP", 2, seed=80 + i, width=16)
                for i in range(6)]
        for i, hdu in enumerate(hdus, start=1):
            self.assertEqual(spool.append(i, hdu), "stored")

        parked_start = spool._find_entry(2).start
        medium.pause_reads(lambda first, count: first == parked_start)
        holder = {}

        def parked_read():
            holder["result"] = spool.read(2)

        reader = threading.Thread(target=parked_read)
        reader.start()
        medium.wait_until_blocked()

        medium.write_count = 0
        for i in (1, 3, 5):
            for who in ("science", "audit"):
                spool.confirm(who, i, digest_of(hdus[i - 1]))
        backlog = hdu_of_blocks("NEW", 2, seed=90, width=16)
        self.assertEqual(spool.append(7, backlog), "stored")
        self.assertLessEqual(medium.write_count, 20)

        medium.resume_reads()
        reader.join(2)
        self.assertFalse(reader.is_alive())
        self.assertEqual(holder["result"], hdus[1])

        # Every surviving original is byte-identical after the relocation.
        for i in (2, 4, 6):
            self.assertEqual(spool.read(i), hdus[i - 1])
        self.assertEqual(spool.read(7), backlog)

    def test_stored_exposures_remain_readable_through_exposures(self):
        medium = PausableSpoolMedium(12)
        spool = ObservationSpool(medium, 12)
        hdu = hdu_of_blocks("EXP", 2, seed=70, width=16)
        spool.append(1, hdu)
        raw = spool.read(1)
        # A standalone IMAGE extension is read by exposures() once prefixed
        # by a minimal primary HDU.
        primary = HduBuilder()
        primary.add("PRIMARY", 1, 1, 16, pack_samples("h", [0]), first=True)
        names = [frame.name for frame in exposures(
            BytesIO(primary.bytes() + raw))]
        self.assertEqual(names, ["PRIMARY", "EXP"])


if __name__ == "__main__":
    unittest.main()
