# Integer FITS exposure ingest

`fits.exposures(binary_stream)` yields fully read exposures from a FITS primary HDU and subsequent `IMAGE` extensions. It decodes two-dimensional, big-endian signed 16- and 32-bit images, preserves the image name and dimensions, and produces exact rational physical samples using `BZERO + BSCALE * raw`. `BLANK` is returned as `None` and stays distinct from zero. Empty HDUs are skipped. The reader limits headers to 16 FITS blocks, files to 256 HDUs and exposures to 131,072 pixels. The supported profile excludes tables, random groups and floating-point images.

Use Python 3.11 standard library and a blocking binary input. `sample.py` builds an original synthetic observation, including a named calibration exposure.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo delivers physical samples `['0', None, '1/2']` and `FLAT/RED` values `['10', '-20']`, then rejects a truncated extension while retaining the delivered primary exposure.

## Batch calibrated cutouts

`fits.calibrated_cutouts(source, requests)` is a generator that yields one `(pixels, None)` or `(None, reason)` pair per request, in request order. `source` is the same blocking `read/seek/tell` binary stream at the start of the archive (short non-empty `read` chunks before EOF are handled). Each request is `(science, flat, mask, (x, y, width, height))`; the first three are case-sensitive exposure names of non-empty HDUs (the same names `exposures()` uses), and requests may share exposures.

Validation order is names, shapes, window, integrity. Failure reasons are exactly:

- `missing` — a requested name has no matching non-empty HDU (missing takes precedence over a duplicate in another role);
- `ambiguous` — a requested name matches more than one HDU;
- `shape` — the three resolved HDUs do not share `(NAXIS1, NAXIS2)`;
- `window` — the four coordinates are not integers, width/height are not positive, `width * height > 256`, or the window is not fully inside the image (zero-based `(column, row)`);
- `integrity` — a HDU a successful window depends on lacks/duplicates/malforms its `DATASUM`, fails the standard 32-bit ones'-complement `DATASUM` check over the complete data area plus zero padding, has non-zero padding, or its data region is truncated.

A successful `pixels` is a flat row-major tuple of `width * height` entries. Each input keeps its own signed 16/32-bit decoding, `BLANK` and `BZERO + BSCALE * raw` scaling. A position is `None` when any input is `BLANK`-missing, the mask's physical value is non-zero, or the flat's physical value is zero; otherwise it is the exact `Fraction` `science_physical / flat_physical` (a valid zero stays `Fraction(0, 1)`, distinct from `None`).

The archive header directory is scanned once (all header bytes are read; data regions of HDUs no request needs are skipped with `seek`). Each uniquely referenced HDU is read and `DATASUM`-verified at most once, and its windows for every sharing request are extracted from that single pass. A failed HDU only affects requests depending on it; other requests keep delivering. Structural errors that make subsequent HDU boundaries undeterminable still raise `FitsError`, exactly as in `exposures()`. `exposures()` itself is unchanged and continues to deliver complete exposures under its original rules. `test_calibrated.py` covers the acceptance scenario, reason codes, the read-byte budget and the `tracemalloc` peak bound.

## Crash-safe observation archive

`fits.ObservationArchive(medium, archive_blocks)` batch-corrects exposures on a fixed-capacity block medium. The medium exposes whole-block `read_block(index)` / `write_block(index, data)` over 2880-byte blocks; a returned write is durable, and a forced process exit leaves every block either fully old or fully new. The first `archive_blocks` blocks hold one complete FITS archive (unique non-empty exposure names) followed by exactly 20 zeroed spare blocks. Reopening only needs the same medium and the same `archive_blocks`; the medium is the sole persistent state.

`replace(updates)` takes 1–4 `(name, hdu_bytes)` pairs, at most 16 blocks in total. Each case-sensitive name must resolve to exactly one existing non-empty IMAGE extension, and may appear once per batch. A replacement must be one complete IMAGE extension whose `EXTNAME` matches, whose shape and total block count match the exposure it replaces, and which carries exactly one valid `DATASUM` over the whole data area plus its zero padding. Any violation raises `FitsError`, rejects the whole batch and performs zero media writes. On success it returns `None`; every other HDU keeps its original bytes and order.

The commit is a two-phase journal stored in the last spare block. Replacement blocks are first written to the spare area and a `PREPARED` journal is persisted; a single journal flip to `COMMITTED` publishes the whole batch atomically. Reopening replays a committed journal (copying the shadows back over the primary blocks) or discards a merely prepared one, so a crash at any point leaves one complete, reopenable version — either the archive before the batch or the complete new one — and a subsequent retry still works. Once no view needs the previous version, the next `replace()` reclaims the spare blocks.

`snapshot()` returns an independent blocking binary view (`read/seek/tell/close`) usable directly with `exposures()` and `calibrated_cutouts()`. A view is fixed to one complete version for its whole lifetime: it keeps the original bytes and length even while later batches commit. One writer may run concurrently with multiple readers in a process. Media I/O never runs while the in-memory state lock is held, so when a media read can return immediately, both `snapshot()` and each view `read()` return within one second even if writes are blocked. Views opened during a commit see either the pre-batch archive or the complete new archive; views opened after a successful return, and every reopened archive, see the batch's result. Callers close views older than the current version before the next `replace()` begins; views of the current version may stay open. `test_archive.py` covers validation, version pinning, paused-write responsiveness, crash at every write position and a real forced-exit/reopen/retry subprocess scenario.

## Priority downlink over three lanes

`fits.make_downlink(source, priority)` packs one complete in-range FITS archive (at most 32 whole 2880-byte blocks) into three independent downlink lanes. `source` is a blocking binary stream positioned at zero and supporting `read/seek/tell`; `priority` is an iterable of distinct HDU indices (the primary HDU is index zero). The indexed HDUs form the priority group (phase `0`); every other HDU forms the non-priority group (phase `1`). Both groups must be non-empty and span an even number of FITS blocks. Any structural violation raises `FitsError`.

It returns `(manifest, packets)` with `manifest = (sizes, slots)`. `sizes` lists each HDU's byte length in archive order. `slots` and `packets` each hold three inner lists, one per lane, ordered by send order (the whole priority phase precedes the non-priority phase on every lane). A slot is `(phase, offsets, size, digest)` where `size` is 1440 or 2880, `digest` is the lowercase SHA-256 hex of the payload, and `offsets` lists one to three distinct, `size`-aligned archive positions. The payload is the bitwise XOR of the length-`size` raw fragments at those offsets, each fully inside one HDU of the slot's phase. The coding is a half-block (1440-byte) `[3,2]` XOR scheme: lane 0 carries the even half-blocks directly, lane 1 the odd half-blocks directly and lane 2 the XOR of each consecutive pair, so any two complete lanes reconstruct every byte while each lane bills exactly half of every group's original bytes.

`fits.DownlinkReceiver(manifest)` reconstructs from a station-approved manifest, which may arrange slots differently from the sender's. `offer(lane, slot, payload)` accepts one packet in any order, with replays and absent lanes; it returns `accepted` for the first valid packet of a slot, `duplicate` for the same valid content again and `bad` (without changing any deliverable result) for unknown slots, wrong lengths or digest mismatches. Internally each packet is a GF(2) linear equation over the archive's half-blocks, kept in echelon form, so `hdu(index)` returns an HDU's exact original `bytes` the moment its half-blocks are uniquely determined and `None` otherwise — mixed XOR fragments suffice once they span the HDU, and half a block never triggers a delivery. Other, still-uncertain HDUs and any bad packet never block or retract a deliverable one. After two complete lanes arrive the whole archive reconstructs byte for byte, and `exposures()` reads it unchanged. `test_downlink.py` covers the one-lane-absent acceptance flow, the per-lane half-group budget, bad-digest isolation and valid resends, foreign manifests built only from mixed XOR fragments, and the half-block withholding rule.

