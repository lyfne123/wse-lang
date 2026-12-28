"""Typed incore C++ bodies with an automatically generated WSE entry point."""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from simpler.task_interface import ArgDirection

from ..types import Param, identifier, parameters, wire_order


def _body(fn: Callable) -> str:
    if fn.__doc__:
        return inspect.cleandoc(fn.__doc__)
    node = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    if isinstance(node, ast.FunctionDef) and len(node.body) == 1:
        stmt = node.body[0]
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant):
            if isinstance(stmt.value.value, str):
                return textwrap.dedent(stmt.value.value)
    raise TypeError(
        f"{fn.__name__}: expected a C++ docstring, returned literal, cpp_source or cpp_body"
    )


@dataclass(eq=False)
class KernelSpec:
    name: str
    params: dict[str, Param]
    body: str
    headers: tuple[str, ...]
    extra_include_dirs: tuple[str, ...]
    namespaces: tuple[str, ...]

    def on(self, **placement: Any) -> Callable:
        raise RuntimeError("kernel.on is only available inside @wse.orchestration")

    block = on

    @property
    def signature(self) -> list[ArgDirection]:
        return [self.params[n].direction for n in wire_order(self.params)]

    def emit_cpp(self) -> str:
        from ..codegen.kernel_cpp import emit_kernel

        return emit_kernel(self)


def kernel(
    fn: Callable | None = None,
    *,
    cpp_source: str | Path | None = None,
    cpp_body: str | None = None,
    headers: Sequence[str] = (),
    extra_include_dirs: Sequence[str | Path] = (),
    namespaces: Sequence[str] = (),
) -> KernelSpec | Callable[[Callable], KernelSpec]:
    """Capture C++ without ever executing the decorated function."""
    localns = sys._getframe(1).f_locals.copy()

    def decorate(func: Callable) -> KernelSpec:
        params = parameters(func, localns, kernel=True)
        if cpp_source is not None and cpp_body is not None:
            raise ValueError("choose only one of cpp_source and cpp_body")
        dirs = [str(Path(d).resolve()) for d in extra_include_dirs]
        if cpp_source is not None:
            body = Path(cpp_source).read_text()
            dirs.append(str(Path(cpp_source).resolve().parent))
        else:
            body = cpp_body if cpp_body is not None else _body(func)
        if not isinstance(body, str) or not body.strip():
            raise ValueError("kernel requires a nonempty C++ body")
        return KernelSpec(
            identifier(func.__name__), params, body, tuple(headers), tuple(dirs), tuple(namespaces)
        )

    return decorate(fn) if fn is not None else decorate


@dataclass(eq=False)
class ExternKernel:
    source_path: Path
    name: str
    params: dict[str, Param] | None
    kernel_id: int | None
    extra_include_dirs: tuple[str, ...]
    extra_compile_flags: tuple[str, ...]
    core_type: str

    on = block = KernelSpec.on

    @property
    def signature(self):
        if self.params is None:
            raise ValueError("signature must be inferred at a call site")
        return [self.params[n].direction for n in wire_order(self.params)]


def extern_kernel(
    source_path,
    *,
    signature=None,
    name=None,
    kernel_id=None,
    extra_include_dirs=(),
    extra_compile_flags=(),
    core_type="",
):
    """Reference an existing kernel_entry translation unit in place."""
    path = Path(source_path).resolve()
    if kernel_id is not None and (type(kernel_id) is not int or not 0 <= kernel_id < 2**31):
        raise ValueError("kernel_id must be a nonnegative int32")
    params = None
    if signature is not None:
        params = {}
        for i, item in enumerate(signature):
            if not isinstance(item, Param):
                direction = getattr(item, "direction", item)
                if not isinstance(direction, ArgDirection):
                    raise TypeError(f"invalid signature element {item!r}")
                item = Param(direction, None)
            params[f"arg{i}"] = item
    return ExternKernel(
        path,
        name or path.stem,
        params,
        kernel_id,
        tuple(str(Path(d).resolve()) for d in extra_include_dirs),
        tuple(extra_compile_flags),
        core_type,
    )
