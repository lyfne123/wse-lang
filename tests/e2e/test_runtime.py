from pathlib import Path

import numpy as np
import pytest

import wse


@wse.kernel
def offset(x: wse.In[wse.i32], bias: wse.Scalar[wse.i32], y: wse.Out[wse.i32]):
    """y[0] = x[0] + bias;"""


@wse.orchestration
def pairs(
    n: wse.Scalar[wse.u32],
    xs: wse.TensorArray[wse.In, wse.i32, 4],
    bias: wse.Scalar[wse.i32],
    ys: wse.TensorArray[wse.Out, wse.i32, 4],
):
    for i in range(n - 1, -1, -1):
        if i % 2 == 0:
            offset.on(core=i + 2)(xs[i], bias, ys[i])
        else:
            offset.on(core=i + 2)(xs[i], (-3) // 2, ys[i])


def test_interleaved_arguments_and_distinct_array_lengths(tmp_path: Path):
    with wse.DeviceSession() as s:
        xs = [s.alloc_tensor(2, (1,), wse.i32) for _ in range(3)]
        ys = [s.alloc_tensor(2, (1,), wse.i32) for _ in range(2)]
        for i, buf in enumerate(xs):
            s.copy_to(buf, np.array([100 + i], dtype=np.int32))
        prog = wse.Program(pairs).compile(
            build_dir=tmp_path / "build", array_lengths={"xs": 3, "ys": 2}
        )
        s.run(prog, 2, xs, -7, ys, output_dir=tmp_path / "run")
        for buf, expected in zip(ys, [93, 99]):
            result = np.empty(1, dtype=np.int32)
            s.copy_from(result, buf)
            assert result.item() == expected


def test_bounds_and_ownership():
    with wse.DeviceSession() as session:
        first = session.alloc_tensor(0, (17,), wse.u8)
        second = session.alloc_tensor(0, (32,), wse.u8, align=128)
        assert second.address.base % 128 == 0
        assert second.address.base >= first.address.base + first.nbytes
        session.copy_to(first, bytes(range(17)))
        session.copy_to(second, bytes(32))
        host = bytearray(17)
        session.copy_from(host, first)
        assert host == bytes(range(17))
        with pytest.raises(MemoryError):
            session.alloc_tensor(0, (1 << 40,), wse.u8)
        with pytest.raises(ValueError, match="exactly"):
            session.copy_to(first, bytes(18))
        with pytest.raises(TypeError, match="writable"):
            session.copy_from(bytes(17), first)
        with pytest.raises(TypeError, match="i32"):
            session.run(pairs, 1, [first], 0, [second])
        with pytest.raises(TypeError, match="missing"):
            session.run(pairs, 1)
    with session:
        with pytest.raises(TypeError, match="this session"):
            session.copy_to(first, bytes(17))


@wse.kernel
def grouped(dst: wse.Out[wse.f32], a: wse.Scalar[wse.f16], b: wse.Scalar[wse.bf16]):
    """
    auto group = wse::init_group(raw_args, 0);
    dst[group.rank()] = static_cast<float>(a) + static_cast<float>(b) + get_pe_id();
    group.sync();
    """


@wse.orchestration
def explicit_group(dst: wse.Out[wse.f32], x: wse.Scalar[wse.f16], y: wse.Scalar[wse.bf16]):
    wse.define_group(0, [(2, 0), (0, 2, 1)])
    grouped.on(core=2, threads=2, group_ids=[0])(dst, x + 1.0, y * 2.0)


def test_group_with_half_scalars(tmp_path: Path):
    with wse.DeviceSession() as session:
        dst = session.alloc_tensor(2, (2,), wse.f32)
        session.run(explicit_group, dst, 1.25, -2.5, output_dir=tmp_path)
        result = np.empty(2, dtype=np.float32)
        session.copy_from(result, dst)
        np.testing.assert_array_equal(result, [-2.75, -1.75])
