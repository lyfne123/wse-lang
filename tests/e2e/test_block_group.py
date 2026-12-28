from pathlib import Path

import numpy as np

from examples import block_group


def test_all_generations(tmp_path: Path):
    expected = [[10 * g + 3, 10 * g + 2, 20 * g + 5, 20 * g + 5] for g in range(1, 9)]
    np.testing.assert_array_equal(block_group.run(tmp_path), expected)
