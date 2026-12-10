from fractions import Fraction
from io import BytesIO
import unittest

from fits import FitsError, exposures
from sample import hdu, observation


class FitsTests(unittest.TestCase):
    def test_primary_scaling_and_named_extension(self):
        primary, flat = exposures(BytesIO(observation()))
        self.assertEqual((primary.name, primary.shape, primary.pixels), ('PRIMARY', (3, 1), (0, None, Fraction(1, 2))))
        self.assertEqual((flat.name, flat.shape, flat.pixels), ('FLAT/RED', (2, 1), (10, -20)))

    def test_truncation_keeps_delivered_hdu(self):
        stream = exposures(BytesIO(observation()[:-1]))
        self.assertEqual(next(stream).name, 'PRIMARY')
        with self.assertRaisesRegex(FitsError, 'truncated'):
            next(stream)

    def test_repeated_structural_card_rejected(self):
        data = hdu([('SIMPLE', 'T'), ('BITPIX', 16), ('NAXIS', 0), ('NAXIS', 2)])
        with self.assertRaisesRegex(FitsError, 'repeated NAXIS'):
            list(exposures(BytesIO(data)))

    def test_budget_blocks_large_declared_image(self):
        data = hdu([('SIMPLE', 'T'), ('BITPIX', 16), ('NAXIS', 2), ('NAXIS1', 1 << 30), ('NAXIS2', 8)])
        with self.assertRaisesRegex(FitsError, 'pixel budget'):
            list(exposures(BytesIO(data)))
