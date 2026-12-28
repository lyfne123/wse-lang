from pathlib import Path

import pytest
import torch

import wse
from examples import qa_norm


@pytest.mark.parametrize("count", [1, 4])
def test_qa_norm(count: int, tmp_path: Path):
    generator = torch.Generator().manual_seed(100 + count)
    qa, gamma = torch.randn(2, count, 1280, generator=generator).bfloat16()
    # Small rows make the scalar epsilon observable even after BF16 rounding.
    qa[0] *= 0.001
    eps = 3.25e-6
    result = qa_norm.run(qa, gamma, eps, output_dir=tmp_path)
    expected = torch.nn.functional.rms_norm(qa.float(), (1280,), eps=eps) * gamma.float()
    assert result.dtype == torch.bfloat16
    torch.testing.assert_close(result.float(), expected, rtol=0.008, atol=1e-6)


def test_same_binary_and_session(tmp_path: Path):
    program = qa_norm.program
    one = program.compile(count=1, dump_dir=tmp_path / "sources")
    four = program.compile(array_lengths={"arenas": 4})
    assert four is program.compile(count=4)
    assert one.orchestration_binary is four.orchestration_binary
    assert one.orchestration_binary.startswith(b"\x7fELF")
    assert one.chip_callable is not four.chip_callable
    for name, source in program.emit_sources().items():
        assert (tmp_path / "sources" / name).read_text() == source
    with wse.DeviceSession() as session:
        arenas = []
        for core in range(2, 6):
            session.alloc_tensor(core, (17,), wse.u8)
            arena = session.alloc_sram(core, qa_norm.QaNormArena)
            session.copy_to(arena["qa"], torch.ones(1280, dtype=torch.bfloat16))
            session.copy_to(arena["gamma"], torch.full((1280,), core, dtype=torch.bfloat16))
            arenas.append(arena)
        with pytest.raises(ValueError, match="num_cores"):
            session.run(program, arenas, 5, 1e-6)
        with pytest.raises(ValueError, match="array lengths"):
            session.run(one, arenas, 4, 1e-6)
        for i, compiled in enumerate((one, four, one)):
            n = compiled.array_lengths[0]
            session.run(compiled, arenas[:n], num_cores=n, eps=1e-6, output_dir=tmp_path / str(i))
            for arena in arenas[:n]:
                out = torch.empty(1280, dtype=torch.bfloat16)
                session.copy_from(out, arena["out"])
                assert (out == arena.core).all()
                partials = torch.empty(4)
                session.copy_from(partials, arena["partials"])
                assert (partials == 320).all()
