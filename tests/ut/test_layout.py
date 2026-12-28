import pytest

import wse


class Arena(wse.SramStruct):
    flags = wse.field(wse.u8, (5,))
    x = wse.field(wse.bf16, (2, 5), align=16)
    sums = wse.field(wse.f32, (4,), align=128)


def test_offsets_and_slices():
    assert [f.offset for f in Arena.fields.values()] == [0, 16, 128]
    assert Arena.x.nbytes == 20
    assert Arena.total_bytes == 256
    assert Arena.alignment == 128
    instance = Arena.bind(0x1000, core=3)
    assert instance["sums"] == instance.field("sums")
    assert instance["x"].address == 0x1010
    assert instance["x"].offset == 16
    assert instance["x"].shape == (2, 5)
    assert instance["x"].core == 3
    assert instance["x"].dtype is wse.bf16
    with pytest.raises(KeyError):
        instance["missing"]


def test_header_matches_fields():
    header = Arena.emit_cpp_header()
    assert "namespace Arena_layout {" in header
    assert "struct ArenaView {" in header
    assert "uint64_t TotalBytes = 256;" in header
    for name, f in Arena.fields.items():
        assert f"{name}_offset = {f.offset};" in header
        assert f"{name}_bytes = {f.nbytes};" in header
        assert f"{f.dtype.cpp} *{name}() const" in header
        assert f"base + Arena_layout::{name}_offset" in header
    assert "base + custom::x_offset" in Arena.emit_cpp_header(namespace="custom")
    with pytest.raises(ValueError):
        Arena.emit_cpp_header("bad-name")


def test_struct_alignment_and_independent_fields():
    item = wse.field(wse.i64, (3,))

    class Pair(wse.SramStruct, align=256):
        left = item
        right = item

    assert Pair.right.offset == 64
    assert Pair.left.offset == item.offset == 0
    assert Pair.total_bytes == 256


@pytest.mark.parametrize("align", [0, -8, 12, 2, True])
def test_invalid_alignment(align):
    with pytest.raises(ValueError, match="alignment"):
        wse.field(wse.f32, (4,), align=align)


@pytest.mark.parametrize("shape", [(), (0,), (-1,), (2, 1.5), (False,)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        wse.field(wse.f16, shape)


def test_address_and_layout_bounds():
    for address in (1, -128, 2**64 - 128):
        with pytest.raises(ValueError):
            Arena.bind(address)
    with pytest.raises(OverflowError):
        wse.field(wse.i64, (2**63,))
    with pytest.raises(ValueError, match="at least one"):

        class Empty(wse.SramStruct):
            pass

    with pytest.raises(TypeError):
        wse.field(float, (1,))
