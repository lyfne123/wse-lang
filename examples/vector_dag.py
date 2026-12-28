"""Four-task dataflow graph with one producer, two independent adds and a join."""

from pathlib import Path

import torch

import wse

_BINARY = """
using Tile = VecTileM32<float, 32, 512>;
using Matrix = global_tensor<float, RowMajor<32, 512>>;
Tile x, y, z;
Matrix left(a), right(b), dest(out);
TLOAD(x, left);
TLOAD(y, right);
OP(z, x, y);
TSTORE(dest, z);
"""


@wse.kernel(cpp_body=_BINARY.replace("OP(", "TADD("), namespaces=["pto"])
def add(a: wse.In[wse.f32], b: wse.In[wse.f32], out: wse.Out[wse.f32]): ...


@wse.kernel(cpp_body=_BINARY.replace("OP(", "TMUL("), namespaces=["pto"])
def multiply(a: wse.In[wse.f32], b: wse.In[wse.f32], out: wse.Out[wse.f32]): ...


@wse.kernel(namespaces=["pto"])
def shift(src: wse.In[wse.f32], out: wse.Out[wse.f32], amount: wse.Scalar[wse.f32]):
    """
    using Tile = VecTileM32<float, 32, 512>;
    using Matrix = global_tensor<float, RowMajor<32, 512>>;
    Tile x, y;
    Matrix source(src), dest(out);
    TLOAD(x, source);
    TADDS(y, x, amount);
    TSTORE(dest, y);
    """


@wse.orchestration
def graph(
    a: wse.In[wse.f32],
    b: wse.In[wse.f32],
    f: wse.Out[wse.f32],
    c: wse.InOut[wse.f32],
    d: wse.InOut[wse.f32],
    e: wse.InOut[wse.f32],
):
    add.on(core=3)(a, b, c)
    shift.on(core=4)(c, d, 1.0)
    shift.on(core=5)(c, e, 2.0)
    multiply.on(core=2)(d, e, f)


program = wse.Program(graph)


def run(
    a: torch.Tensor,
    b: torch.Tensor,
    output_dir: Path = Path("output/vector_dag"),
    *,
    enable_dep_gen: bool = False,
    enable_chip_swimlane: int = 0,
) -> torch.Tensor:
    if any(t.shape != (128, 128) or t.dtype != torch.float32 for t in (a, b)):
        raise ValueError("expected two 128 x 128 float32 inputs")
    with wse.DeviceSession() as session:
        buffers = [session.alloc_tensor(i, (128, 128), wse.f32) for i in range(6)]
        session.copy_to(buffers[0], a)
        session.copy_to(buffers[1], b)
        session.run(
            program,
            *buffers,
            output_dir=output_dir,
            enable_dep_gen=enable_dep_gen,
            enable_chip_swimlane=enable_chip_swimlane,
        )
        result = torch.empty_like(a)
        session.copy_from(result, buffers[2])
        return result


if __name__ == "__main__":
    a, b = torch.randn(2, 128, 128)
    torch.testing.assert_close(run(a, b), (a + b + 1) * (a + b + 2), rtol=0, atol=0)
    print("Vector DAG passed")
