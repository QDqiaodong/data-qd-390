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
