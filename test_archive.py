"""Tests for fits.ObservationArchive: batch replace, versions and crash recovery."""

import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from fits import BLOCK, FitsError, ObservationArchive, calibrated_cutouts, exposures
from test_calibrated import HduBuilder, pack_samples


SPARE = 20


class PausableMedium:
    """Block medium with whole-block durability, write pauses and fault injection."""

    def __init__(self, blocks):
        self._blocks = list(blocks)
        self.write_count = 0
        self.read_count = 0
        self._gate = threading.Event()
        self._gate.set()
        self.fail_after = None
        self.crash_at = None
        self.block_after = None
        self._reached = threading.Event()
        self.lock = threading.Lock()

    def pause_writes(self):
        self._gate.clear()

    def resume_writes(self):
        self.block_after = None
        self._gate.set()

    def read_block(self, index):
        # Reads never take the write-side lock: a blocked writer must not keep
        # readers from observing complete blocks.
        self.read_count += 1
        return self._blocks[index]

    def write_block(self, index, data):
        self._gate.wait()
        with self.lock:
            if len(data) != BLOCK:
                raise ValueError("media writes must be exactly one block")
            self.write_count += 1
            if self.crash_at is not None and self.write_count >= self.crash_at:
                raise RuntimeError("simulated forced process exit")
            if self.fail_after is not None and self.write_count > self.fail_after:
                raise RuntimeError("simulated media fault")
            self._blocks[index] = bytes(data)
            if (self.block_after is not None
                    and self.write_count == self.block_after):
                self._reached.set()
                # Park while still holding the write lock: subsequent writes
                # cannot pass until resume_writes() clears the block point.
                self._gate.clear()
                self._gate.wait()

    def wait_until_blocked(self):
        self._reached.wait(2)


def make_archive():
    """Archive larger than the spare area with two replaceable named exposures."""
    builder = HduBuilder()
    builder.add("PRIMARY", 4, 4, 16, pack_samples("h", list(range(16))),
                first=True)
    alpha_layout = builder.add(
        "ALPHA", 1440, 4, 16,
        pack_samples("h", [(i * 7) % 30000 - 15000 for i in range(5760)]))
    builder.add("KEEP", 4, 4, 32, pack_samples("i", [9, 8, 7, 6] * 4))
    beta_layout = builder.add(
        "BETA", 1440, 2, 16,
        pack_samples("h", [(i * 13) % 30000 - 15000 for i in range(2880)]))
    builder.add("BIG", 300, 300, 32,
                pack_samples("i", [((i * 2654435761) & 0x7FFFFFFF)
                                   for i in range(90000)]))
    data = builder.bytes()
    assert len(data) % BLOCK == 0
    archive_blocks = len(data) // BLOCK
    blocks = [data[i:i + BLOCK] for i in range(0, len(data), BLOCK)]
    blocks += [bytes(BLOCK) for _ in range(SPARE)]
    return blocks, builder.layout, alpha_layout, beta_layout, archive_blocks


def replacement_hdu(name, width, height, depth, pixels, *, bad_datasum=False):
    builder = HduBuilder()
    if bad_datasum:
        builder.add(name, width, height, depth,
                    pack_samples("h" if depth == 16 else "i", pixels),
                    datasum="wrong")
    else:
        builder.add(name, width, height, depth,
                    pack_samples("h" if depth == 16 else "i", pixels))
    return builder.bytes()


def open_archive(blocks, archive_blocks):
    medium = PausableMedium(blocks)
    return medium, ObservationArchive(medium, archive_blocks)


def pixels_of(view, wanted):
    view.seek(0)
    for frame in exposures(view):
        if frame.name == wanted:
            return frame.pixels
    raise KeyError(wanted)


def names_in(view):
    view.seek(0)
    return [frame.name for frame in exposures(view)]


class ObservationArchiveTests(unittest.TestCase):
    def setUp(self):
        (self.blocks, self.layout, self.alpha, self.beta,
         self.archive_blocks) = make_archive()
        self.alpha_new = [(i * 11 + 3) % 30000 - 15000 for i in range(5760)]
        self.beta_new = [(i * 17 + 5) % 30000 - 15000 for i in range(2880)]

    def _replacements(self, *, bad_alpha=False, bad_beta=False):
        alpha_bytes = replacement_hdu(
            "ALPHA", 1440, 4, 16, self.alpha_new, bad_datasum=bad_alpha)
        beta_bytes = replacement_hdu(
            "BETA", 1440, 2, 16, self.beta_new, bad_datasum=bad_beta)
        return [("ALPHA", alpha_bytes), ("BETA", beta_bytes)]

    def test_archive_larger_than_spare_area(self):
        # The acceptance precondition: the archive itself dwarfs the 20 spares.
        self.assertGreater(self.archive_blocks, SPARE + 16)

    def test_invalid_batch_writes_nothing_and_keeps_old_archive(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        before = medium._blocks[:self.archive_blocks]
        with self.assertRaises(FitsError):
            archive.replace(self._replacements(bad_beta=True))
        self.assertEqual(medium.write_count, 0)
        self.assertEqual(medium._blocks[:self.archive_blocks], before)
        with archive.snapshot() as view:
            self.assertEqual(
                pixels_of(view, "BETA"),
                tuple((i * 13) % 30000 - 15000 for i in range(2880)))

    def test_input_validation_variants_all_reject_without_writes(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        good = replacement_hdu("ALPHA", 1440, 4, 16, self.alpha_new)

        bad_batches = [
            [],
            [("ALPHA", good)] * 5,
            [("ALPHA", good), ("alpha", good)],
            [("GHOST", good)],
            [("KEEP", good)],
            [("ALPHA", good[:-BLOCK])],
            [("ALPHA", good + b"\x00" * BLOCK)],
            [("ALPHA", b"")],
            [("", good)],
        ]
        for batch in bad_batches:
            with self.subTest(batch=len(batch)):
                before = list(medium._blocks)
                with self.assertRaises(FitsError):
                    archive.replace(batch)
                self.assertEqual(medium._blocks, before)

    def test_shape_and_extname_mismatches_rejected(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        wrong_shape = replacement_hdu(
            "ALPHA", 1440, 2, 16, self.beta_new)
        renamed = replacement_hdu(
            "OTHER", 1440, 4, 16, self.alpha_new)
        for batch in (
                [("ALPHA", wrong_shape)],
                [("ALPHA", renamed)],
                [("ALPHA", renamed), ("BETA", renamed)]):
            with self.subTest():
                with self.assertRaises(FitsError):
                    archive.replace(batch)
        self.assertEqual(medium.write_count, 0)

    def test_duplicate_name_in_batch_rejected(self):
        good = replacement_hdu("ALPHA", 1440, 4, 16, self.alpha_new)
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        with self.assertRaises(FitsError):
            archive.replace([("ALPHA", good), ("ALPHA", good)])
        self.assertEqual(medium.write_count, 0)

    def test_successful_replace_returns_none_and_updates_both(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        result = archive.replace(self._replacements())
        self.assertIsNone(result)
        with archive.snapshot() as view:
            self.assertEqual(pixels_of(view, "ALPHA"), tuple(self.alpha_new))
            self.assertEqual(pixels_of(view, "BETA"), tuple(self.beta_new))
            self.assertEqual(
                pixels_of(view, "KEEP"), tuple([9, 8, 7, 6] * 4))
            self.assertEqual(names_in(view),
                             [entry["name"] for entry in self.layout])

    def test_reopened_archive_shows_committed_version(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        archive.replace(self._replacements())
        reopen_medium = PausableMedium(medium._blocks)
        reopened = ObservationArchive(reopen_medium,
                                      self.archive_blocks)
        with reopened.snapshot() as view:
            self.assertEqual(pixels_of(view, "ALPHA"), tuple(self.alpha_new))
            self.assertEqual(pixels_of(view, "BETA"), tuple(self.beta_new))
        # Spares are zero again after replay.
        self.assertTrue(
            all(not any(reopen_medium._blocks[i])
                for i in range(self.archive_blocks,
                               self.archive_blocks + SPARE)))

    def test_snapshot_length_and_file_like_interface(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        with archive.snapshot() as view:
            self.assertEqual(view.seek(0, 2), self.archive_blocks * BLOCK)
            self.assertEqual(view.tell(), self.archive_blocks * BLOCK)
            view.seek(0)
            whole = view.read()
            self.assertEqual(len(whole), self.archive_blocks * BLOCK)
            view.seek(-BLOCK, 2)
            self.assertEqual(len(view.read(BLOCK * 3)), BLOCK)
            self.assertTrue(view.readable() and view.seekable())
            self.assertFalse(view.writable())
        with self.assertRaises(ValueError):
            view.read()

    def test_snapshot_works_with_calibrated_cutouts(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        requests = [("KEEP", "KEEP", "KEEP", (0, 0, 2, 1))]
        with archive.snapshot() as view:
            outcomes = list(calibrated_cutouts(view, requests))
        self.assertIsNone(outcomes[0][1])

    def test_paused_writes_keep_snapshots_and_reads_responsive(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        old_pixels_alpha = pixels_of(
            io.BytesIO(b"".join(self.blocks[:self.archive_blocks])), "ALPHA")

        with archive.snapshot() as old_view:
            # Block the medium once the third shadow block has landed, so the
            # writer is parked mid-commit with the journal not yet published.
            medium.block_after = 3
            worker = threading.Thread(
                target=archive.replace, args=(self._replacements(),))
            worker.start()
            medium.wait_until_blocked()
            self.assertTrue(worker.is_alive())

            # A fresh snapshot and every read return within one second even
            # though all writes are blocked indefinitely.
            started = time.monotonic()
            mid_view = archive.snapshot()
            self.assertLess(time.monotonic() - started, 1.0)
            started = time.monotonic()
            chunk = mid_view.read(BLOCK)
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertEqual(len(chunk), BLOCK)
            # Repeated block reads stay responsive while the writer is parked.
            for logical in range(0, self.archive_blocks, 7):
                started = time.monotonic()
                mid_view.seek(logical * BLOCK)
                mid_view.read(BLOCK)
                self.assertLess(time.monotonic() - started, 1.0)

            # The view opened during the commit still shows a complete version.
            alpha_during = pixels_of(mid_view, "ALPHA")
            self.assertIn(alpha_during,
                          (old_pixels_alpha, tuple(self.alpha_new)))
            # The pre-commit view is pinned to the old bytes.
            self.assertEqual(pixels_of(old_view, "ALPHA"), old_pixels_alpha)
            mid_view.close()

            medium.resume_writes()
            worker.join(5)
            self.assertFalse(worker.is_alive())

        # Old view closed after commit still held the pre-batch version.
        with archive.snapshot() as new_view:
            self.assertEqual(pixels_of(new_view, "ALPHA"),
                             tuple(self.alpha_new))
            self.assertEqual(pixels_of(new_view, "BETA"),
                             tuple(self.beta_new))

    def test_old_view_remains_readable_after_commit(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        old_view = archive.snapshot()
        old_beta = pixels_of(old_view, "BETA")
        archive.replace(self._replacements())
        self.assertEqual(pixels_of(old_view, "BETA"), old_beta)
        old_view.close()
        with archive.snapshot() as view:
            self.assertEqual(pixels_of(view, "BETA"), tuple(self.beta_new))

    def test_second_replace_reclaims_spares_and_keeps_versions(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        archive.replace(self._replacements())
        current_view = archive.snapshot()
        self.assertEqual(pixels_of(current_view, "ALPHA"),
                         tuple(self.alpha_new))

        gamma = [(i * 19) % 30000 - 15000 for i in range(5760)]
        second_alpha = replacement_hdu("ALPHA", 1440, 4, 16, gamma)
        archive.replace([("ALPHA", second_alpha)])

        # The view open at commit time stays on the first corrected version.
        self.assertEqual(pixels_of(current_view, "ALPHA"),
                         tuple(self.alpha_new))
        current_view.close()
        with archive.snapshot() as view:
            self.assertEqual(pixels_of(view, "ALPHA"), tuple(gamma))
            self.assertEqual(pixels_of(view, "BETA"), tuple(self.beta_new))
        # Reopen with no journal pending and zeroed spares.
        reopened = ObservationArchive(PausableMedium(medium._blocks),
                                      self.archive_blocks)
        with reopened.snapshot() as view:
            self.assertEqual(pixels_of(view, "ALPHA"), tuple(gamma))
            self.assertEqual(pixels_of(view, "BETA"), tuple(self.beta_new))

    def test_stale_open_view_must_close_before_next_replace(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        stale = archive.snapshot()
        archive.replace(self._replacements())
        second_alpha = replacement_hdu(
            "ALPHA", 1440, 4, 16, self.alpha_new)
        with self.assertRaises(FitsError):
            archive.replace([("ALPHA", second_alpha)])
        stale.close()
        # After closing the stale view the batch goes through.
        archive.replace([("ALPHA", second_alpha)])

    def test_snapshot_coherent_during_reclaim_copyback(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        archive.replace(self._replacements())
        # A current-version view must stay open across the next reclaim.
        held = archive.snapshot()
        self.assertEqual(pixels_of(held, "ALPHA"), tuple(self.alpha_new))

        # First batch used 10 writes (8 shadows + PREPARED + COMMITTED).
        # The next replace reclaims with 8 target copy-backs first; park after
        # the third copy-back, leaving the primary region half overwritten.
        medium.block_after = medium.write_count + 3
        gamma = [(i * 23) % 30000 - 15000 for i in range(5760)]
        second_alpha = replacement_hdu("ALPHA", 1440, 4, 16, gamma)
        worker = threading.Thread(
            target=archive.replace, args=([("ALPHA", second_alpha)],))
        worker.start()
        medium.wait_until_blocked()
        self.assertTrue(worker.is_alive())

        # The journal is still live, so every fresh snapshot resolves the full
        # committed (first-corrected) version despite partial primary writes.
        for _ in range(5):
            with archive.snapshot() as view:
                self.assertEqual(pixels_of(view, "ALPHA"),
                                 tuple(self.alpha_new))
                self.assertEqual(pixels_of(view, "BETA"),
                                 tuple(self.beta_new))
        # The held view also remains on the same coherent version.
        self.assertEqual(pixels_of(held, "BETA"), tuple(self.beta_new))
        held.close()

        medium.resume_writes()
        worker.join(5)
        self.assertFalse(worker.is_alive())
        with archive.snapshot() as view:
            self.assertEqual(pixels_of(view, "ALPHA"), tuple(gamma))
            self.assertEqual(pixels_of(view, "BETA"), tuple(self.beta_new))

    def test_concurrent_readers_while_writer_commits(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        errors = []

        def reader():
            try:
                with archive.snapshot() as view:
                    for _ in range(3):
                        view.seek(0)
                        data = view.read(BLOCK * 4)
                        if len(data) != BLOCK * 4:
                            raise AssertionError("short read")
            except Exception as error:  # pragma: no cover - failure reporting
                errors.append(error)

        threads = [threading.Thread(target=reader) for _ in range(4)]
        for thread in threads:
            thread.start()
        archive.replace(self._replacements())
        for thread in threads:
            thread.join(5)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_crash_at_every_write_leaves_a_reopenable_complete_version(self):
        # First find how many writes a full commit + reopen needs.
        probe, probe_archive = open_archive(
            [b[:] for b in self.blocks], self.archive_blocks)
        probe_archive.replace(self._replacements())
        total_writes = probe.write_count

        for crash_at in range(1, total_writes + 1):
            medium = PausableMedium([b[:] for b in self.blocks])
            medium.crash_at = crash_at
            archive = ObservationArchive(medium, self.archive_blocks)
            try:
                archive.replace(self._replacements())
            except RuntimeError:
                pass
            # Reopen on the same medium: always one complete, readable version.
            reopened = ObservationArchive(
                PausableMedium(medium._blocks), self.archive_blocks)
            with reopened.snapshot() as view:
                alpha = pixels_of(view, "ALPHA")
                beta = pixels_of(view, "BETA")
                self.assertEqual(
                    pixels_of(view, "KEEP"), tuple([9, 8, 7, 6] * 4))
            self.assertIn(alpha, (
                tuple((i * 7) % 30000 - 15000 for i in range(5760)),
                tuple(self.alpha_new)))
            self.assertIn(beta, (
                tuple((i * 13) % 30000 - 15000 for i in range(2880)),
                tuple(self.beta_new)))
            # Both exposures come from the same version: both old or both new.
            self.assertEqual(
                alpha == tuple(self.alpha_new),
                beta == tuple(self.beta_new))
            # A retry after recovery always lands the correction.
            reopened.replace(self._replacements())
            with reopened.snapshot() as view:
                self.assertEqual(pixels_of(view, "ALPHA"),
                                 tuple(self.alpha_new))
                self.assertEqual(pixels_of(view, "BETA"),
                                 tuple(self.beta_new))
                self.assertEqual(
                    pixels_of(view, "KEEP"), tuple([9, 8, 7, 6] * 4))

    def test_rejected_second_batch_writes_nothing_while_journal_live(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        archive.replace(self._replacements())
        writes_after_first = medium.write_count
        held = archive.snapshot()
        # A malformed second batch while the first journal is still published.
        bad_beta = replacement_hdu(
            "BETA", 1440, 2, 16, self.beta_new, bad_datasum=True)
        with self.assertRaises(FitsError):
            archive.replace([("BETA", bad_beta)])
        self.assertEqual(medium.write_count, writes_after_first)
        # The committed first version is untouched and remains fully readable.
        self.assertEqual(pixels_of(held, "ALPHA"), tuple(self.alpha_new))
        self.assertEqual(pixels_of(held, "BETA"), tuple(self.beta_new))
        held.close()

    def test_block_limit_enforced(self):
        medium, archive = open_archive(self.blocks, self.archive_blocks)
        big = replacement_hdu("BIG", 300, 300, 32, [0] * 90000)
        self.assertGreater(len(big) // BLOCK, 16)
        with self.assertRaises(FitsError):
            archive.replace([("BIG", big)])
        self.assertEqual(medium.write_count, 0)


class FileMedium:
    """File-backed block medium for the real subprocess crash test."""

    def __init__(self, path):
        self.path = path

    def read_block(self, index):
        with open(self.path, "rb") as handle:
            handle.seek(index * BLOCK)
            data = handle.read(BLOCK)
        if len(data) != BLOCK:
            raise FitsError("short block read")
        return data

    def write_block(self, index, data):
        with open(self.path, "r+b") as handle:
            handle.seek(index * BLOCK)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())


def _run_worker(path, archive_blocks, mode, timeout):
    project_dir = os.path.dirname(os.path.abspath(__file__))
    return subprocess.run(
        [sys.executable, "-I",
         os.path.join(project_dir, "_crash_worker.py"),
         path, str(archive_blocks), mode],
        cwd=project_dir, capture_output=True, timeout=timeout)


class SubprocessCrashTests(unittest.TestCase):
    def test_forced_exit_then_reopen_and_retry(self):
        blocks, _, _, _, archive_blocks = make_archive()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "medium.bin")
            with open(path, "wb") as handle:
                for block in blocks:
                    handle.write(block)

            crash = _run_worker(path, archive_blocks, "crash", 30)
            self.assertEqual(crash.returncode, 42, crash.stderr.decode())

            archive = ObservationArchive(FileMedium(path), archive_blocks)
            with archive.snapshot() as view:
                alpha = pixels_of(view, "ALPHA")
                beta = pixels_of(view, "BETA")
                self.assertEqual(
                    pixels_of(view, "KEEP"), tuple([9, 8, 7, 6] * 4))
            old_alpha = tuple((i * 7) % 30000 - 15000 for i in range(5760))
            new_alpha = tuple((i * 11 + 3) % 30000 - 15000 for i in range(5760))
            old_beta = tuple((i * 13) % 30000 - 15000 for i in range(2880))
            new_beta = tuple((i * 17 + 5) % 30000 - 15000 for i in range(2880))
            # Both exposures belong to one coherent version.
            self.assertIn((alpha, beta),
                          ((old_alpha, old_beta), (new_alpha, new_beta)))

            retry = _run_worker(path, archive_blocks, "retry", 60)
            self.assertEqual(retry.returncode, 0, retry.stderr.decode())

            archive = ObservationArchive(FileMedium(path), archive_blocks)
            with archive.snapshot() as view:
                self.assertEqual(pixels_of(view, "ALPHA"), new_alpha)
                self.assertEqual(pixels_of(view, "BETA"), new_beta)
                self.assertEqual(
                    pixels_of(view, "KEEP"), tuple([9, 8, 7, 6] * 4))


if __name__ == "__main__":
    unittest.main()
