import json
from pathlib import Path

import pytest
import torch

from examples import vector_dag


@pytest.mark.parametrize("tracing", [False, True])
def test_vector_dag(tmp_path: Path, tracing: bool):
    a, b = torch.randn(2, 128, 128, generator=torch.Generator().manual_seed(123))
    actual = vector_dag.run(
        a, b, tmp_path, enable_dep_gen=tracing, enable_chip_swimlane=2 if tracing else 0
    )
    torch.testing.assert_close(actual, (a + b + 1) * (a + b + 2), rtol=0, atol=0)
    first = (tmp_path / "wse_events.jsonl").read_text().splitlines()[0]
    assert json.loads(first)["expected_tasks"] == 4
    if tracing:
        for name in ("deps.json", "chip_swimlane_records.json"):
            assert json.loads((tmp_path / name).read_text())
