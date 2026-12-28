"""One RMSNorm row per Core, split into four cooperating LINX vector streams."""

from pathlib import Path

import torch

import wse


class QaNormArena(wse.SramStruct):
    qa = wse.field(wse.bf16, shape=(1280,))
    gamma = wse.field(wse.bf16, shape=(1280,))
    partials = wse.field(wse.f32, shape=(4,))
    out = wse.field(wse.bf16, shape=(1280,))


@wse.kernel(namespaces=["pto"])
def rms_norm(arena: wse.SramInOut[QaNormArena], eps: wse.Scalar[wse.f32]):
    """
    using BVec = VecTileM16<__bf16, 1, 32>;
    using FVec = VecTileM16<float, 1, 32>;
    using Number = VecTileM16<float, 1, 1>;
    using Chunk = global_tensor<__bf16, RowMajor<1, 32>>;
    using Slot = global_tensor<float, RowMajor<1, 1>>;

    auto block = wse::init_block_group(raw_args);
    const unsigned first = block.rank() * 320;
    Number total;
    TEXPANDS(total, 0.f);
    for (unsigned col = first; col < first + 320; col += 32) {
        Chunk input(arena.qa() + col);
        BVec raw;
        FVec x, square;
        VecTileM16<float, 1, 32, 1, 1> reduced;
        Number sum;
        TLOAD(raw, input);
        TCVT(x, raw);
        TMUL(square, x, x);
        TROWSUM(reduced, square);
        TROWEXPAND(sum, reduced);
        TADD(total, total, sum);
    }
    Slot mine(arena.partials() + block.rank());
    TSTORE(mine, total);
    block.sync();

    Number squares, width, mean, shifted, root, inverse;
    TEXPANDS(squares, 0.f);
    for (unsigned rank = 0; rank < 4; ++rank) {
        Slot slot(arena.partials() + rank);
        Number part;
        TLOAD(part, slot);
        TADD(squares, squares, part);
    }
    TEXPANDS(width, 1280.f);
    TDIV(mean, squares, width);
    TADDS(shifted, mean, eps);
    TSQRT(root, shifted);
    TRECIP(inverse, root);
    for (unsigned col = first; col < first + 320; col += 32) {
        Chunk input(arena.qa() + col), scale(arena.gamma() + col), output(arena.out() + col);
        BVec raw, weight, rounded;
        FVec x, gamma, unit, weighted;
        TLOAD(raw, input);
        TLOAD(weight, scale);
        TCVT(x, raw);
        TCVT(gamma, weight);
        TROWEXPANDMUL(unit, x, inverse);
        TMUL(weighted, unit, gamma);
        TCVT(rounded, weighted);
        TSTORE(output, rounded);
    }
    """


@wse.orchestration
def graph(
    arenas: wse.SramArray[wse.InOut, QaNormArena, 16],
    num_cores: wse.Scalar[wse.u32],
    eps: wse.Scalar[wse.f32],
):
    with wse.spmd(count=num_cores, threads=4) as b:
        rms_norm.block(core=2 + b)(arenas[b], eps)


program = wse.Program(graph)


def run(
    qa: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    output_dir: Path = Path("output/qa_norm"),
) -> torch.Tensor:
    count = len(qa)
    if qa.shape != (count, 1280) or gamma.shape != qa.shape or not 1 <= count <= 16:
        raise ValueError("expected two [1..16, 1280] tensors")
    qa, gamma = qa.bfloat16().contiguous(), gamma.bfloat16().contiguous()
    result = torch.empty_like(qa)
    with wse.DeviceSession() as session:
        arenas = [session.alloc_sram(i + 2, QaNormArena) for i in range(count)]
        for i, arena in enumerate(arenas):
            session.copy_to(arena["qa"], qa[i])
            session.copy_to(arena["gamma"], gamma[i])
        session.run(program, arenas, count, eps, output_dir=output_dir)
        for i, arena in enumerate(arenas):
            session.copy_from(result[i], arena["out"])
    return result


if __name__ == "__main__":
    torch.manual_seed(42)
    for count in (1, 4):
        x = torch.randn(count, 1280, dtype=torch.bfloat16)
        weights = torch.randn_like(x)
        expected = torch.nn.functional.rms_norm(x.float(), (1280,), eps=1e-6) * weights.float()
        actual = run(x, weights, output_dir=Path(f"output/qa_norm/{count}"))
        torch.testing.assert_close(actual.float(), expected, rtol=0.008, atol=1e-5)
        print(f"{count} cores passed")
