from fractions import Fraction
from io import BytesIO

from fits import FitsError, exposures
from sample import observation


def main():
    primary, flat = exposures(BytesIO(observation()))
    assert primary.pixels == (0, None, Fraction(1, 2)) and flat.pixels == (10, -20)
    for exposure in (primary, flat):
        print(exposure.name, [None if n is None else str(n) for n in exposure.pixels])
    incomplete = exposures(BytesIO(observation()[:-1]))
    assert next(incomplete) == primary
    try:
        next(incomplete)
    except FitsError:
        print('Truncated extension rejected after delivering PRIMARY')
    else:
        raise AssertionError('accepted truncated extension')


if __name__ == '__main__':
    main()
