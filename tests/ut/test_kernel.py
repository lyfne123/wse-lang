from __future__ import annotations

import struct
from pathlib import Path

import pytest
from simpler.task_interface import ArgDirection as D
from simpler.task_interface import DataType

import wse


def test_typed_unpacking_and_wire_order():
    class Local(wse.SramStruct):
        row = wse.field(wse.u32, (8,))

    @wse.kernel(headers=["helper.h", "<array>"], namespaces=["pto"])
    def mixed(
        src: wse.In[wse.f32],
        x: wse.Scalar[wse.f32],
        arena: wse.SramInOut[Local],
        dst: wse.Out[wse.bf16],
        n: wse.Scalar[wse.u32],
    ):
        """auto block = wse::init_block_group(raw_args);"""

    assert mixed.signature == [D.IN, D.INOUT, D.OUT, D.SCALAR, D.SCALAR]
    assert mixed.params["arena"].layout is Local
    cpp = mixed.emit_cpp()
    assert '#include "layout_Local.h"' in cpp
    assert '#include "helper.h"' in cpp
    assert "#include <array>" in cpp
    assert "using namespace pto;" in cpp
    assert 'extern "C" void kernel_entry(int64_t *args)' in cpp
    assert "static inline void mixed_impl(int64_t *raw_args" in cpp
    assert "reinterpret_cast<float *>(src_tensor.buffer.addr) + src_tensor.start_offset" in cpp
    assert "LocalView arena{reinterpret_cast<uint8_t *>" in cpp
    assert "reinterpret_cast<__bf16 *>(dst_tensor.buffer.addr)" in cpp
    assert "static_cast<uint32_t>(args[3])" in cpp
    assert "std::memcpy(&x, &x_bits, sizeof(x))" in cpp
    assert "static_cast<uint32_t>(args[4])" in cpp
    assert "mixed_impl(args, src, arena, dst, x, n);" in cpp


def test_body_sources(tmp_path: Path):
    @wse.kernel
    def returned(x: wse.Out[wse.u8]):
        return "x[0] = 42;"

    filename = tmp_path / "body.cpp"
    filename.write_text(returned.body)

    @wse.kernel(cpp_source=filename, extra_include_dirs=[tmp_path / "include"])
    def external(x: wse.Out[wse.u8]): ...

    @wse.kernel(cpp_body=returned.body)
    def embedded(x: wse.Out[wse.u8]): ...

    assert embedded.body == external.body == "x[0] = 42;"
    assert str(tmp_path / "include") in external.extra_include_dirs


def test_invalid_annotations():
    with pytest.raises(TypeError, match="annotation"):

        @wse.kernel
        def missing(x): ...

    with pytest.raises(TypeError, match="annotation"):

        @wse.kernel
        def plain(x: int): ...

    with pytest.raises(TypeError, match="arrays"):

        @wse.kernel
        def array(x: wse.TensorArray[wse.In, wse.f32, 2]): ...

    with pytest.raises(TypeError, match="SramStruct"):
        wse.SramIn[wse.f32]
    with pytest.raises(TypeError, match="DType"):
        wse.Out[float]
    with pytest.raises(TypeError, match="direction"):
        wse.TensorArray[wse.Scalar, wse.i32, 2]
    with pytest.raises(ValueError, match="max_count"):
        wse.TensorArray[wse.InOut, wse.u8, 0]


def test_dtypes_and_scalar_slots():
    assert [d.nbytes for d in wse.DType] == [4, 2, 2, 4, 4, 8, 8, 1, 1]
    assert wse.bf16.data_type == DataType.BFLOAT16
    for number in (1.25, -0.0, -2.0, 1e-6):
        assert wse.f32.pack(number) == struct.unpack("=I", struct.pack("=f", number))[0]
    assert wse.f16.pack(1.5) == 0x3E00
    assert wse.bf16.pack(1.5) == 0x3FC0
    assert wse.i32.pack(-1) == 0xFFFFFFFF
    assert wse.u64.pack(2**64 - 1) == 2**64 - 1
    with pytest.raises(TypeError):
        wse.i32.pack(1.2)
    for dtype, n in ((wse.u8, -1), (wse.i32, 2**31), (wse.u64, 2**64)):
        with pytest.raises(ValueError):
            dtype.pack(n)
