# Integer FITS exposure ingest

`fits.exposures(binary_stream)` yields fully read exposures from a FITS primary HDU and subsequent `IMAGE` extensions. It decodes two-dimensional, big-endian signed 16- and 32-bit images, preserves the image name and dimensions, and produces exact rational physical samples using `BZERO + BSCALE * raw`. `BLANK` is returned as `None` and stays distinct from zero. Empty HDUs are skipped. The reader limits headers to 16 FITS blocks, files to 256 HDUs and exposures to 131,072 pixels. The supported profile excludes tables, random groups and floating-point images.

Use Python 3.11 standard library and a blocking binary input. `sample.py` builds an original synthetic observation, including a named calibration exposure.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo delivers physical samples `['0', None, '1/2']` and `FLAT/RED` values `['10', '-20']`, then rejects a truncated extension while retaining the delivered primary exposure.
