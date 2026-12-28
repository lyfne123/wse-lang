"""Parameter descriptors and the tensors-first simpler calling convention."""

from __future__ import annotations

import inspect
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

from simpler.task_interface import ArgDirection, DataType

if TYPE_CHECKING:
    from .layout import SramStruct


class DType(Enum):
    f32 = ("float", DataType.FLOAT32, 4)
    bf16 = ("__bf16", DataType.BFLOAT16, 2)
    f16 = ("_Float16", DataType.FLOAT16, 2)
    i32 = ("int32_t", DataType.INT32, 4)
    u32 = ("uint32_t", DataType.UINT32, 4)
    i64 = ("int64_t", DataType.INT64, 8)
    u64 = ("uint64_t", DataType.UINT64, 8)
    u8 = ("uint8_t", DataType.UINT8, 1)
    bool = ("bool", DataType.UINT8, 1)

    def __init__(self, cpp: str, data_type: DataType, nbytes: int):
        self.cpp = cpp
        self.data_type = data_type
        self.nbytes = nbytes

    @property
    def floating(self) -> bool:
        return self in (f32, bf16, f16)

    def pack(self, value: Any) -> int:
        """Return the low bits of a native scalar slot, including signed integers."""
        if self.floating:
            if not isinstance(value, Real):
                raise TypeError(f"expected a real number for {self.name}")
            if self is f16:
                return struct.unpack("=H", struct.pack("=e", value))[0]
            bits = struct.unpack("=I", struct.pack("=f", value))[0]
            if self is f32:
                return bits
            if bits & 0x7FFFFFFF > 0x7F800000:
                return 0x7FC0
            return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        if not isinstance(value, Integral):
            raise TypeError(f"expected an integer for {self.name}")
        bits = 1 if self is bool_ else self.nbytes * 8
        limit = 1 << bits
        low = -limit // 2 if self in (i32, i64) else 0
        if not low <= value < limit + low:
            raise ValueError(f"{value} outside {self.name} range")
        return int(value) % limit


f32, bf16, f16, i32, u32, i64, u64, u8, bool_ = DType
any_dtype = object()


@dataclass(frozen=True)
class Param:
    direction: ArgDirection
    dtype: DType | None
    layout: type[SramStruct] | None = None
    max_count: int | None = None
    pattern: tuple[ArgDirection, ...] = ()

    def direction_at(self, index: int) -> ArgDirection:
        """Expand repeating interleaved tensor records in the chip ABI."""
        return self.pattern[index % len(self.pattern)] if self.pattern else self.direction

    @property
    def scalar(self) -> bool:
        return self.direction == ArgDirection.SCALAR


@dataclass(frozen=True)
class _Annotation:
    direction: ArgDirection
    sram: bool = False

    def __getitem__(self, item: Any) -> Param:
        if self.sram:
            from .layout import check_layout

            return Param(self.direction, u8, check_layout(item))
        if item is any_dtype and self.direction != ArgDirection.SCALAR:
            return Param(self.direction, None)
        if item is bool:
            item = bool_
        if not isinstance(item, DType):
            raise TypeError("expected a wse DType")
        return Param(self.direction, item)


In, Out, InOut = (_Annotation(d) for d in (ArgDirection.IN, ArgDirection.OUT, ArgDirection.INOUT))
SramIn, SramOut, SramInOut = (_Annotation(a.direction, True) for a in (In, Out, InOut))
Scalar = _Annotation(ArgDirection.SCALAR)


@dataclass(frozen=True)
class _Array:
    sram: bool

    def __getitem__(self, items: tuple[Any, ...]) -> Param:
        if not isinstance(items, tuple) or len(items) != 3:
            raise TypeError("expected [direction, element, max_count]")
        direction, element, maximum = items
        pattern = ()
        if isinstance(direction, tuple) and direction:
            if not all(d in (In, Out, InOut) for d in direction):
                raise TypeError("invalid tensor direction pattern")
            pattern = tuple(d.direction for d in direction)
            direction = InOut
        if direction not in (In, Out, InOut):
            raise TypeError("array direction must be In, Out or InOut")
        if type(maximum) is not int or maximum < 1:
            raise ValueError("max_count must be a positive integer")
        p = _Annotation(direction.direction, self.sram)[element]
        return Param(p.direction, p.dtype, p.layout, maximum, pattern)


TensorArray = TensorList = VarArgs = _Array(False)
SramArray = _Array(True)


class ScalarArray:
    def __class_getitem__(cls, items):
        dtype, maximum = items
        if type(maximum) is not int or maximum < 1:
            raise ValueError("max_count must be a positive integer")
        return Param(Scalar.direction, Scalar[dtype].dtype, max_count=maximum)


class TensorArg:
    def __class_getitem__(cls, direction):
        if direction not in (In, Out, InOut):
            raise TypeError("expected tensor direction")
        return direction[any_dtype]


AnyTensor = TensorArg[InOut]


_CPP_KEYWORDS = set(
    """
alignas alignof and and_eq asm auto bitand bitor bool break case catch char char16_t char32_t
class compl const constexpr const_cast continue decltype default delete do double dynamic_cast
else enum explicit export extern false float for friend goto if inline int long mutable namespace
new noexcept not not_eq nullptr operator or or_eq private protected public register reinterpret_cast
return short signed sizeof static static_assert static_cast struct switch template this thread_local
throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq
""".split()
)


def identifier(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z_]\w*", name, re.ASCII) or name in _CPP_KEYWORDS:
        raise ValueError(f"invalid C++ identifier {name!r}")
    return name


def parameters(fn: Callable, localns: dict[str, Any], *, kernel: bool) -> dict[str, Param]:
    annotations = inspect.get_annotations(fn, locals=localns, eval_str=True)
    params = {}
    for name, arg in inspect.signature(fn).parameters.items():
        if (
            arg.kind not in (arg.POSITIONAL_ONLY, arg.POSITIONAL_OR_KEYWORD)
            or arg.default is not arg.empty
        ):
            raise TypeError(f"{name}: only positional parameters without defaults are supported")
        p = annotations.get(name)
        if not kernel and hasattr(p, "__wse_config__"):
            continue
        if not isinstance(p, Param):
            raise TypeError(f"{name}: expected a wse parameter annotation")
        if kernel and p.max_count:
            raise TypeError(f"{name}: arrays are only supported in orchestration")
        if kernel and (name in ("args", "raw_args") or name.endswith(("_tensor", "_bits"))):
            raise ValueError(f"{name}: reserved kernel argument name")
        params[identifier(name)] = p
    return params


def wire_order(params: dict[str, Param]) -> list[str]:
    return sorted(params, key=lambda name: params[name].scalar)
