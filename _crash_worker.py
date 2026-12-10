"""Standalone worker for the forced-exit recovery test (run with python -I)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fits import BLOCK, ObservationArchive  # noqa: E402
from test_archive import (  # noqa: E402
    FileMedium, make_archive, replacement_hdu)


def main():
    path = sys.argv[1]
    archive_blocks = int(sys.argv[2])
    mode = sys.argv[3]

    if not os.path.exists(path):
        blocks, _, _, _, _ = make_archive()
        with open(path, "wb") as handle:
            for block in blocks:
                handle.write(block)

    archive = ObservationArchive(FileMedium(path), archive_blocks)
    alpha_new = [(i * 11 + 3) % 30000 - 15000 for i in range(5760)]
    beta_new = [(i * 17 + 5) % 30000 - 15000 for i in range(2880)]
    alpha_bytes = replacement_hdu("ALPHA", 1440, 4, 16, alpha_new)
    beta_bytes = replacement_hdu("BETA", 1440, 2, 16, beta_new)
    batch = [("ALPHA", alpha_bytes), ("BETA", beta_bytes)]

    if mode == "crash":
        original_write = FileMedium.write_block
        state = {"seen": 0}

        def crashing_write(self, index, data):
            original_write(self, index, data)
            state["seen"] += 1
            # Hard exit in the middle of the shadow writes, before the
            # PREPARED journal block is written.
            if state["seen"] == 7:
                os._exit(42)

        FileMedium.write_block = crashing_write
    archive.replace(batch)


if __name__ == "__main__":
    main()
