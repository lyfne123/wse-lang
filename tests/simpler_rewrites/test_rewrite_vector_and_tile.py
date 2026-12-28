import ctypes
import subprocess

import numpy as np

import wse

from .common import IN, IO, OUT, Int, S, events, external, run

add = external("vector_example", "aiv/kernel_add", [IN, IN, OUT])
add_scalar = external("vector_example", "aiv/kernel_add_scalar", [IN, OUT, S[wse.f32]])
mul = external("vector_example", "aiv/kernel_mul", [IN, IN, OUT])


@wse.orchestration
def vector(
    a: IN[wse.f32], b: IN[wse.f32], f: OUT[wse.f32], c: IO[wse.f32], d: IO[wse.f32], e: IO[wse.f32]
):
    add.on(core=3)(a, b, c)
    add_scalar.on(core=4)(c, d, 1.0)
    add_scalar.on(core=5)(c, e, 2.0)
    mul.on(core=2)(d, e, f)


def test_vector(tmp_path):
    a, b, f, c, d, e = np.random.default_rng(42).standard_normal((6, 128, 128), dtype=np.float32)
    expected = (a + b + 1) * (a + b + 2)
    run(vector, tmp_path, [(i, x, wse.f32) for i, x in enumerate([a, b, f, c, d, e])])
    np.testing.assert_allclose(f, expected, rtol=0, atol=0)
    assert events(tmp_path)[0]["expected_tasks"] == 4


probe = external("tile_operations", "probe", [IN, OUT, OUT, S])


@wse.orchestration
def tile(x: IN[wse.f32], y: OUT[wse.f32], log: OUT[wse.f32], tiles: Int, gated: Int):
    threads = 4 if gated else 1
    cores = wse.available_cores()
    pl = wse.placement()
    for i in range(tiles // threads):
        pl.add(i % cores)
    probe.on(placement=pl, threads=threads)(x, y, log, gated)


def test_tiles(tmp_path):
    # The unmodified gated probe requires a process-wide observation hook.
    hook = tmp_path / "hook.so"
    subprocess.run(
        ["c++", "-shared", "-fPIC", "-x", "c++", "-", "-o", hook],
        input="""#include <atomic>
    static std::atomic<int> seen{0};
    extern "C" void wse_independent_probe(int tile) { seen |= 1 << tile; }
    extern "C" int observed() { return seen.load(); }
    """,
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(str(hook), mode=ctypes.RTLD_GLOBAL)
    x = np.array([[-2, 1], [3, -4]], np.float32)
    y = np.full((8, 2, 2), -99, np.float32)
    log = np.full((8, 2), -1, np.float32)
    run(tile, tmp_path, [(i, t, wse.f32) for i, t in enumerate([x, y, log])], 8, 1)
    np.testing.assert_array_equal(y, np.broadcast_to(np.maximum(x @ x, 0), y.shape))
    np.testing.assert_array_equal(log, [(i // 4, i % 4) for i in range(8)])
    assert lib.observed() == 31
