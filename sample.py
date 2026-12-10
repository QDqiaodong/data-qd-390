"""Synthetic FITS HDUs using standard 80-byte cards and 2880-byte blocks."""

import struct


def hdu(cards, format_code='', pixels=()):
    fields = [f'{key:<8}= {value:>20}'.ljust(80) for key, value in cards]
    header = (''.join(fields) + 'END'.ljust(80)).encode('ascii')
    raw = struct.pack('>' + format_code, *pixels)
    return header.ljust(((len(header) + 2879) // 2880) * 2880) + raw + bytes(-len(raw) % 2880)


def observation():
    return hdu([('SIMPLE', 'T'), ('BITPIX', 16), ('NAXIS', 2), ('NAXIS1', 3), ('NAXIS2', 1),
                ('EXTEND', 'T'), ('BSCALE', '0.5D0'), ('BZERO', -2), ('BLANK', -32768)],
               '3h', (4, -32768, 5)) + hdu([('XTENSION', "'IMAGE   '"), ('BITPIX', 32), ('NAXIS', 2),
                ('NAXIS1', 2), ('NAXIS2', 1), ('PCOUNT', 0), ('GCOUNT', 1), ('EXTNAME', "'FLAT/RED'")],
               '2i', (10, -20))
