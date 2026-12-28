"""Structured orchestration IR. Operands can also be static Python values."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .kernel import ExternKernel, KernelSpec

Kernel = ExternKernel | KernelSpec


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple
    type: Any

    def __bool__(self):
        raise TypeError("runtime expression in static Python context")


@dataclass(frozen=True)
class RepeatedSlot:
    """One kernel parameter expanded using a chip argument's runtime length."""

    name: str
    direction: Any
    maximum: int


@dataclass
class Assign:
    target: Expr
    value: Any
    declare: bool = False


@dataclass
class If:
    condition: Any
    body: list
    otherwise: list


@dataclass
class Loop:
    index: Expr
    bounds: tuple
    body: list


@dataclass
class Action:
    op: str
    args: tuple = ()


@dataclass
class Inline:
    body: list
    result: Expr | None
    label: str


@dataclass
class Launch:
    kernel: Kernel | None
    result: Expr
    options: dict
    body: list = field(default_factory=list)
    index: Expr | None = None
    arguments: list | None = None
    retain_views: bool = False


@dataclass
class Block:
    options: dict
    arguments: list


@dataclass
class GraphCall:
    graph: Any
    arguments: list
    config: Any
    flags: Any
    result: Expr | None


@dataclass
class Function:
    spec: Any
    body: list = field(default_factory=list)


@dataclass
class OrchModule:
    entry: Function
    graphs: dict = field(default_factory=dict)
    kernels: dict[Kernel, int] = field(default_factory=dict)
    inferred: dict = field(default_factory=dict)
    signatures: dict = field(default_factory=dict)
    block_counts: set = field(default_factory=set)

    @property
    def source(self):
        from ..codegen import emit_cpp

        return emit_cpp(self)
