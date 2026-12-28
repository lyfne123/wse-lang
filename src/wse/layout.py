"""A byte-exact SRAM layout shared by host transfers and native kernels."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, ClassVar

from .types import DType, identifier


def aligned(value: int, align: int) -> int:
    if type(align) is not int or align <= 0 or align & (align - 1):
        raise ValueError("alignment must be a positive power of two")
    return (value + align - 1) & -align


@dataclass(frozen=True)
class SramField:
    dtype: DType
    shape: tuple[int, ...]
    align: int = 64
    offset: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, DType):
            raise TypeError("expected a wse DType")
        if not self.shape or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("shape requires positive integer dimensions")
        aligned(0, self.align)
        if self.align < self.dtype.nbytes:
            raise ValueError("alignment must meet the natural alignment of the field type")
        if self.nbytes > 2**64 - 1:
            raise OverflowError("field exceeds uint64 address space")

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.nbytes


def field(dtype: DType, shape: tuple[int, ...], align: int = 64) -> SramField:
    return SramField(dtype, tuple(shape), align)


@dataclass(frozen=True)
class SramBuffer:
    address: Any
    core: int
    shape: tuple[int, ...]
    dtype: DType
    owner: object | None = None

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.nbytes


@dataclass(frozen=True)
class SramSlice(SramBuffer):
    offset: int = 0


@dataclass(frozen=True)
class SramInstance:
    layout: type[SramStruct]
    address: Any
    core: int
    owner: object | None = None

    @property
    def nbytes(self) -> int:
        return self.layout.total_bytes

    def field(self, name: str) -> SramSlice:
        item = self.layout.fields[name]
        return SramSlice(
            self.address + item.offset, self.core, item.shape, item.dtype, self.owner, item.offset
        )

    __getitem__ = field


class SramStruct:
    fields: ClassVar[Mapping[str, SramField]]
    alignment: ClassVar[int]
    total_bytes: ClassVar[int]

    def __init_subclass__(cls, *, align: int = 64) -> None:
        super().__init_subclass__()
        identifier(cls.__name__)
        aligned(0, align)
        parent = super(cls, cls)
        fields = dict(getattr(parent, "fields", {}))
        cursor = getattr(parent, "total_bytes", 0)
        align = max(align, getattr(parent, "alignment", 1))
        for name, item in vars(cls).items():
            if not isinstance(item, SramField):
                continue
            identifier(name)
            if name in fields or name in {
                "fields",
                "alignment",
                "total_bytes",
                "bind",
                "emit_cpp_header",
                "base",
            }:
                raise ValueError(f"reserved or duplicate field {name}")
            align = max(align, item.align)
            offset = aligned(cursor, item.align)
            fields[name] = replace(item, offset=offset)
            setattr(cls, name, fields[name])
            cursor = offset + item.nbytes
        if not fields:
            raise ValueError("an SRAM layout must contain at least one field")
        cls.fields = MappingProxyType(fields)
        cls.alignment = align
        cls.total_bytes = aligned(cursor, align)
        if cls.total_bytes >= 2**64:
            raise OverflowError("layout exceeds uint64 address space")

    @classmethod
    def bind(cls, base_addr: Any, *, core: int = 0, owner: object | None = None) -> SramInstance:
        base = getattr(base_addr, "base", base_addr)
        if not isinstance(base, int) or base < 0 or base % cls.alignment:
            raise ValueError(f"base address must be nonnegative and aligned to {cls.alignment}")
        if (
            base + cls.total_bytes > 2**64
            or getattr(base_addr, "nbytes", cls.total_bytes) < cls.total_bytes
        ):
            raise ValueError("layout exceeds available SRAM bounds")
        return SramInstance(cls, base_addr, core, owner)

    @classmethod
    def emit_cpp_header(cls, namespace: str | None = None) -> str:
        from .codegen.layout_h import emit_layout

        return emit_layout(cls, namespace)


def check_layout(layout: Any) -> type[SramStruct]:
    if not isinstance(layout, type) or not issubclass(layout, SramStruct) or layout is SramStruct:
        raise TypeError("expected an SramStruct subclass")
    return layout
