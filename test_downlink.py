"""Tests for fits.make_downlink and fits.DownlinkReceiver.

Covers the acceptance narrative (one lane absent, priority delivery before
the non-priority group, bad digest isolation and valid resends), the
per-lane half-group payload budget, reconstruction from any two lanes,
foreign slot plans whose only fragments are mixed XOR slots, and the rule
that half a FITS block can never deliver an HDU.
"""

import hashlib
import unittest
from io import BytesIO
from itertools import combinations

from fits import (
    BLOCK,
    HALF_BLOCK,
    DownlinkReceiver,
    FitsError,
    exposures,
    make_downlink,
)
from test_calibrated import HduBuilder, pack_samples

PRIORITY_PHASE = 0
REST_PHASE = 1


def acceptance_archive():
    """Two 3-block priority exposures plus two 1-block non-priority HDUs."""
    builder = HduBuilder()
    builder.add("PRIMARY", 60, 48, 16,
                pack_samples("h", [i % 30000 - 15000 for i in range(2880)]),
                first=True)
    builder.add("EXP_A", 60, 48, 16,
                pack_samples("h", [(i * 7) % 30000 - 15000
                                   for i in range(2880)]))
    builder.add("REST_1", 16, 16, 16, pack_samples("h", list(range(256))))
    builder.add("REST_2", 16, 16, 32, pack_samples("i", list(range(256))))
    data = builder.bytes()
    assert len(data) == 10 * BLOCK
    sizes = (3 * BLOCK, 3 * BLOCK, 2 * BLOCK, 2 * BLOCK)
    assert sum(sizes) == len(data)
    return data, sizes


def hdu_bytes(archive, sizes, index):
    start = sum(sizes[:index])
    return archive[start:start + sizes[index]]


class MakeDownlinkTests(unittest.TestCase):
    def setUp(self):
        self.archive, self.sizes = acceptance_archive()

    def test_manifest_shapes_and_slot_descriptor_rules(self):
        manifest, packets = make_downlink(BytesIO(self.archive), (0, 1))
        sizes, slots = manifest
        self.assertEqual(sizes, self.sizes)
        self.assertEqual(len(slots), 3)
        self.assertEqual(len(packets), 3)
        for lane in range(3):
            self.assertEqual(len(slots[lane]), len(packets[lane]))
            phases = [slot[0] for slot in slots[lane]]
            # Priority phase always precedes the non-priority phase.
            self.assertEqual(phases, sorted(phases))
            for slot, payload in zip(slots[lane], packets[lane]):
                phase, offsets, size, digest = slot
                self.assertIn(phase, (PRIORITY_PHASE, REST_PHASE))
                self.assertIn(size, (HALF_BLOCK, BLOCK))
                self.assertEqual(len(payload), size)
                self.assertEqual(digest,
                                 hashlib.sha256(payload).hexdigest())
                self.assertTrue(1 <= len(offsets) <= 3)
                self.assertEqual(len(set(offsets)), len(offsets))
                self.assertTrue(all(offset % size == 0 for offset in offsets))
                # Payload is exactly the XOR of the described fragments.
                expected = bytearray(size)
                for offset in offsets:
                    fragment = self.archive[offset:offset + size]
                    for pos in range(size):
                        expected[pos] ^= fragment[pos]
                self.assertEqual(bytes(expected), payload)
                # Every fragment stays fully inside one HDU.
                for offset in offsets:
                    spans = [(sum(sizes[:i]), sum(sizes[:i + 1]))
                             for i in range(len(sizes))]
                    self.assertTrue(
                        any(start <= offset and offset + size <= end
                            for start, end in spans))

    def test_each_lane_bills_at_most_half_of_every_group(self):
        manifest, _ = make_downlink(BytesIO(self.archive), (0, 1))
        _, slots = manifest
        priority_budget = sum(self.sizes[:2]) // 2
        rest_budget = sum(self.sizes[2:]) // 2
        for lane in range(3):
            priority_bill = sum(slot[2] for slot in slots[lane]
                                if slot[0] == PRIORITY_PHASE)
            rest_bill = sum(slot[2] for slot in slots[lane]
                            if slot[0] == REST_PHASE)
            self.assertLessEqual(priority_bill, priority_budget)
            self.assertLessEqual(rest_bill, rest_budget)

    def test_any_two_lanes_reconstruct_the_whole_archive(self):
        manifest, packets = make_downlink(BytesIO(self.archive), (0, 1))
        for lanes in combinations(range(3), 2):
            receiver = DownlinkReceiver(manifest)
            for lane in lanes:
                for slot, payload in enumerate(packets[lane]):
                    self.assertEqual(
                        receiver.offer(lane, slot, payload), "accepted")
            rebuilt = b"".join(receiver.hdu(i)
                               for i in range(len(self.sizes)))
            self.assertEqual(rebuilt, self.archive)
            # exposures() keeps reading the reconstructed archive unchanged.
            names = [frame.name
                     for frame in exposures(BytesIO(rebuilt))]
            self.assertEqual(names, ["PRIMARY", "EXP_A", "REST_1", "REST_2"])

    def test_priority_hdus_deliver_with_one_lane_absent(self):
        for absent in range(3):
            manifest, packets = make_downlink(BytesIO(self.archive), (0, 1))
            _, slots = manifest
            receiver = DownlinkReceiver(manifest)
            present = [lane for lane in range(3) if lane != absent]
            priority_budget = sum(self.sizes[:2]) // 2
            for lane in present:
                lane_bill = 0
                for slot, descriptor in enumerate(slots[lane]):
                    if descriptor[0] != PRIORITY_PHASE:
                        continue
                    lane_bill += descriptor[2]
                    self.assertEqual(
                        receiver.offer(lane, slot, packets[lane][slot]),
                        "accepted")
                # Per-lane priority payload cap, checked before delivery.
                self.assertLessEqual(lane_bill, priority_budget)
            for index in (0, 1):
                self.assertEqual(
                    receiver.hdu(index),
                    hdu_bytes(self.archive, self.sizes, index))
            # Non-priority HDUs must still be waiting.
            for index in (2, 3):
                self.assertIsNone(receiver.hdu(index))

    def test_bad_digest_isolates_one_exposure_until_a_valid_resend(self):
        manifest, packets = make_downlink(BytesIO(self.archive), (0, 1))
        _, slots = manifest
        receiver = DownlinkReceiver(manifest)

        # Lane 0 is absent; lanes 1 and 2 carry the priority phase.  Lane 2's
        # first slot XORs the first primary half-block with an EXP_A one.
        corrupt_slot = next(
            slot for slot, descriptor in enumerate(slots[2])
            if descriptor[0] == PRIORITY_PHASE)
        good_payload = packets[2][corrupt_slot]
        damaged = bytes(b ^ 0x5A for b in good_payload)
        self.assertEqual(
            receiver.offer(2, corrupt_slot, damaged), "bad")

        for lane in (1, 2):
            for slot, descriptor in enumerate(slots[lane]):
                if descriptor[0] != PRIORITY_PHASE:
                    continue
                if lane == 2 and slot == corrupt_slot:
                    continue
                self.assertEqual(
                    receiver.offer(lane, slot, packets[lane][slot]),
                    "accepted")

        # EXP_A arrives directly on lane 1; the primary waits on the bad slot.
        self.assertEqual(
            receiver.hdu(1), hdu_bytes(self.archive, self.sizes, 1))
        self.assertIsNone(receiver.hdu(0))
        self.assertIsNone(receiver.hdu(2))

        # The valid resend unlocks the primary exposure exactly.
        self.assertEqual(
            receiver.offer(2, corrupt_slot, good_payload), "accepted")
        self.assertEqual(
            receiver.hdu(0), hdu_bytes(self.archive, self.sizes, 0))
        self.assertEqual(
            receiver.hdu(1), hdu_bytes(self.archive, self.sizes, 1))

        # Finish both remaining phases on the two present lanes.
        for lane in (1, 2):
            for slot, descriptor in enumerate(slots[lane]):
                if descriptor[0] == REST_PHASE:
                    receiver.offer(lane, slot, packets[lane][slot])
        rebuilt = b"".join(receiver.hdu(i)
                           for i in range(len(self.sizes)))
        self.assertEqual(rebuilt, self.archive)
        original = list(exposures(BytesIO(self.archive)))
        recovered = list(exposures(BytesIO(rebuilt)))
        self.assertEqual([f.name for f in recovered],
                         [f.name for f in original])
        self.assertEqual([f.pixels for f in recovered],
                         [f.pixels for f in original])

    def test_offer_status_machine_and_out_of_range_inputs(self):
        manifest, packets = make_downlink(BytesIO(self.archive), (0, 1))
        receiver = DownlinkReceiver(manifest)
        payload = packets[0][0]
        self.assertEqual(receiver.offer(0, 0, payload), "accepted")
        self.assertEqual(receiver.offer(0, 0, payload), "duplicate")
        self.assertEqual(
            receiver.offer(0, 0, bytes(b ^ 1 for b in payload)), "bad")
        self.assertEqual(receiver.offer(-1, 0, payload), "bad")
        self.assertEqual(receiver.offer(3, 0, payload), "bad")
        self.assertEqual(receiver.offer(0, 99, payload), "bad")
        self.assertEqual(receiver.offer(0, 1, payload[:10]), "bad")
        self.assertEqual(receiver.offer(0, 1, bytearray(payload[:10])), "bad")
        # The bad offers changed nothing.
        self.assertEqual(receiver.offer(0, 0, payload), "duplicate")
        self.assertIsNone(receiver.hdu(99))
        self.assertIsNone(receiver.hdu(-1))

    def test_reordered_and_repeated_packets_still_deliver(self):
        manifest, packets = make_downlink(BytesIO(self.archive), (0, 1))
        receiver = DownlinkReceiver(manifest)
        deliveries = []
        for lanes in combinations(range(3), 2):
            receiver = DownlinkReceiver(manifest)
            ordered = [(lane, slot) for lane in lanes
                       for slot in range(len(packets[lane]))]
            ordered.reverse()  # out of order
            for lane, slot in ordered:
                receiver.offer(lane, slot, packets[lane][slot])
            # Replaying every packet must be reported as duplicate and leave
            # the delivered bytes untouched.
            for lane, slot in ordered:
                self.assertEqual(
                    receiver.offer(lane, slot, packets[lane][slot]),
                    "duplicate")
            self.assertEqual(
                b"".join(receiver.hdu(i) for i in range(len(self.sizes))),
                self.archive)
            deliveries.append(receiver)
        self.assertEqual(len(deliveries), 3)


class ForeignManifestTests(unittest.TestCase):
    def _two_hdu_archive(self):
        # Two even-sized HDUs, each four blocks (one header block plus three
        # data blocks), so each HDU holds eight half-block units.
        builder = HduBuilder()
        builder.add("PRIMARY", 60, 72, 16,
                    pack_samples("h", [i % 30000 - 15000
                                       for i in range(4320)]), first=True)
        builder.add("OTHER", 60, 72, 16,
                    pack_samples("h", [(i ^ 0x1FF) % 30000 - 15000
                                       for i in range(4320)]))
        data = builder.bytes()
        assert len(data) == 8 * BLOCK
        return data, (4 * BLOCK, 4 * BLOCK)

    def _slot(self, phase, offsets, archive, size=HALF_BLOCK):
        payload = bytearray(size)
        for offset in offsets:
            fragment = archive[offset:offset + size]
            for pos in range(size):
                payload[pos] ^= fragment[pos]
        payload = bytes(payload)
        return ((phase, tuple(offsets), size,
                 hashlib.sha256(payload).hexdigest()), payload)

    def test_mixed_xor_slots_alone_can_reconstruct(self):
        # Each four-block HDU holds eight half-block units.  Lane 0 carries
        # mixed XOR pairs of adjacent units; lane 1 carries a second set of
        # overlapping mixed pairs; lane 2 supplies one direct anchor unit per
        # HDU.  The mixed XOR equations then resolve every other unit.
        archive, sizes = self._two_hdu_archive()
        hdu_starts = (0, 4 * BLOCK)
        units_per_hdu = 4 * BLOCK // HALF_BLOCK
        slots = [[], [], []]
        packets = [[], [], []]
        anchor_slots = []

        def at(start, unit):
            return start + unit * HALF_BLOCK

        for start in hdu_starts:
            # Lane 0: mixed pairs (0,1),(2,3),(4,5),(6,7).
            for unit in range(0, units_per_hdu, 2):
                slot, payload = self._slot(
                    PRIORITY_PHASE,
                    (at(start, unit), at(start, unit + 1)), archive)
                slots[0].append(slot)
                packets[0].append(payload)
            # Lane 1: overlapping mixed pairs (1,2),(3,4),(5,6).
            for unit in range(1, units_per_hdu - 1, 2):
                slot, payload = self._slot(
                    PRIORITY_PHASE,
                    (at(start, unit), at(start, unit + 1)), archive)
                slots[1].append(slot)
                packets[1].append(payload)
            # Lane 2 anchor: the HDU's first unit, a direct fragment.
            slot, payload = self._slot(
                PRIORITY_PHASE, (at(start, 0),), archive)
            anchor_slots.append((2, len(slots[2])))
            slots[2].append(slot)
            packets[2].append(payload)
        manifest = (sizes, tuple(tuple(lane) for lane in slots))

        # Mixed XORs without anchors leave every HDU underdetermined.
        partial = DownlinkReceiver(manifest)
        for lane in range(3):
            for slot_index, payload in enumerate(packets[lane]):
                if (lane, slot_index) in anchor_slots:
                    continue
                partial.offer(lane, slot_index, payload)
        self.assertIsNone(partial.hdu(0))
        self.assertIsNone(partial.hdu(1))

        # Adding the anchors lets the same mixed fragments finish both HDUs.
        receiver = DownlinkReceiver(manifest)
        for lane in range(3):
            for slot_index, payload in enumerate(packets[lane]):
                self.assertEqual(
                    receiver.offer(lane, slot_index, payload), "accepted")
        self.assertEqual(receiver.hdu(0), archive[:4 * BLOCK])
        self.assertEqual(receiver.hdu(1), archive[4 * BLOCK:])

    def test_half_a_fits_block_never_delivers_an_hdu(self):
        archive, sizes = self._two_hdu_archive()
        slot0, payload0 = self._slot(
            PRIORITY_PHASE, (0,), archive)
        manifest = (sizes, ((slot0,), (), ()))
        receiver = DownlinkReceiver(manifest)
        self.assertEqual(receiver.offer(0, 0, payload0), "accepted")
        # Only the first of the HDU's eight half-blocks is known.
        self.assertIsNone(receiver.hdu(0))
        self.assertIsNone(receiver.hdu(1))

        # Feed the HDU's remaining half-blocks one by one; it only delivers
        # once the very last half-block is in.
        slots, payloads = [slot0], [payload0]
        for unit in range(1, 8):
            slot, payload = self._slot(
                PRIORITY_PHASE, (unit * HALF_BLOCK,), archive)
            slots.append(slot)
            payloads.append(payload)
        manifest = (sizes, (tuple(slots), (), ()))
        receiver = DownlinkReceiver(manifest)
        for unit, payload in enumerate(payloads[:-1]):
            receiver.offer(0, unit, payload)
            self.assertIsNone(receiver.hdu(0))
        receiver.offer(0, 7, payloads[-1])
        self.assertEqual(receiver.hdu(0), archive[:4 * BLOCK])
        self.assertIsNone(receiver.hdu(1))

    def test_manifest_rejects_illegal_descriptors(self):
        archive, sizes = self._two_hdu_archive()
        good, _ = self._slot(PRIORITY_PHASE, (0,), archive)
        cases = [
            (sizes, (good, good)),                       # not three lanes
            (sizes, (good,)),                            # too few lanes
            ((0, 8 * BLOCK), ((), (), ())),             # non-positive size
        ]
        for manifest in cases:
            with self.assertRaises(FitsError):
                DownlinkReceiver(manifest)

        # Zero HDUs are not a valid archive.
        with self.assertRaises(FitsError):
            DownlinkReceiver(((), ((), (), ())))
        # A slot whose fragment starts past the declared total is rejected.
        overrun = (PRIORITY_PHASE, (8 * BLOCK,), HALF_BLOCK, "0" * 64)
        with self.assertRaises(FitsError):
            DownlinkReceiver((sizes, ((overrun,), (), ())))

        bad_phase = ((9, good[1], good[2], good[3]),)
        with self.assertRaises(FitsError):
            DownlinkReceiver((sizes, (bad_phase, (), ())))
        bad_size = ((good[0], good[1], 1000, good[3]),)
        with self.assertRaises(FitsError):
            DownlinkReceiver((sizes, (bad_size, (), ())))
        bad_digest = ((good[0], good[1], good[2], "Z" * 64),)
        with self.assertRaises(FitsError):
            DownlinkReceiver((sizes, (bad_digest, (), ())))
        short_digest = ((good[0], good[1], good[2], "0" * 32),)
        with self.assertRaises(FitsError):
            DownlinkReceiver((sizes, (short_digest, (), ())))
        # A 2880-byte fragment that starts inside HDU 0 and ends inside HDU 1
        # straddles the boundary and is illegal.
        crossing, _ = self._slot(
            PRIORITY_PHASE, (4 * BLOCK - HALF_BLOCK,), archive, size=BLOCK)
        with self.assertRaises(FitsError):
            DownlinkReceiver((sizes, ((crossing,), (), ())))


class InvalidInputTests(unittest.TestCase):
    def setUp(self):
        self.archive, self.sizes = acceptance_archive()

    def test_priority_rules(self):
        stream = BytesIO(self.archive)
        with self.assertRaises(FitsError):
            make_downlink(stream, ())                      # empty priority
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(self.archive), (0, 0))   # duplicates
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(self.archive), (-1, 1))  # out of range
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(self.archive), (4,))     # out of range
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(self.archive), (0, 1, 2, 3))  # no rest group
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(self.archive), 7)         # not iterable
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(self.archive), (0.0, 1))  # non-integer

    def test_archive_structure_rules(self):
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(b""), (0,))
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(b"short"), (0,))
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(self.archive[:-1]), (0, 1))
        # A stream positioned away from zero is not the promised start.
        moved = BytesIO(self.archive)
        moved.seek(BLOCK)
        with self.assertRaises(FitsError):
            make_downlink(moved, (0, 1))

    def test_odd_block_archive_is_rejected(self):
        # An archive spanning an odd number of blocks can never be split into
        # two even-block groups, so it cannot satisfy the pairing budget.
        from sample import hdu
        one_block = hdu([("XTENSION", "'IMAGE   '"), ("BITPIX", 16),
                         ("NAXIS", 0), ("PCOUNT", 0), ("GCOUNT", 1),
                         ("EXTNAME", "'EMPTY'")])
        self.assertEqual(len(one_block), BLOCK)
        builder = HduBuilder()
        builder.add("PRIMARY", 16, 16, 16,
                    pack_samples("h", list(range(256))), first=True)
        odd_archive = builder.bytes() + one_block      # three blocks total
        self.assertEqual(len(odd_archive) // BLOCK, 3)
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(odd_archive), (0,))

        # Adding the second one-block HDU makes both possible groups even.
        even = odd_archive + one_block
        make_downlink(BytesIO(even), (0,))

    def test_archive_over_32_blocks_is_rejected(self):
        builder = HduBuilder()
        builder.add("PRIMARY", 16, 16, 16,
                    pack_samples("h", list(range(256))), first=True)
        # Each HDU is two blocks; 17 of them plus the two-block primary make
        # 34 blocks and cross the 32-block budget with all HDUs even-sized.
        for index in range(16):
            builder.add(f"E{index}", 16, 16, 32,
                        pack_samples("i", [index] * 256))
        data = builder.bytes()
        self.assertGreater(len(data), 32 * BLOCK)
        with self.assertRaises(FitsError):
            make_downlink(BytesIO(data), (0,))


if __name__ == "__main__":
    unittest.main()
