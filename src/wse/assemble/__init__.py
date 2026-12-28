"""Assemble typed wrappers and external translation units into native callables."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory

from simpler.task_interface import ArgDirection, ChipCallable, CoreCallable

from ..codegen import emit_cpp
from ..frontend import Orchestration, WseCompileError
from ..frontend.ir import Kernel, OrchModule, RepeatedSlot
from ..frontend.kernel import ExternKernel
from ..types import wire_order

_RUNTIME = "host_build_graph"


@dataclass(eq=False, frozen=True)
class CompiledProgram:
    program: Program
    platform: str
    array_lengths: tuple[int, ...]
    chip_callable: ChipCallable
    orchestration_binary: bytes


@dataclass
class _Native:
    orchestration: bytes
    binaries: dict[Kernel, bytes]


def _compiler(platform, flags=()):
    from simpler_setup.kernel_compiler import KernelCompiler

    if not flags:
        return KernelCompiler(platform)

    class FlagCompiler(KernelCompiler):
        def _sim_incore_compile_flags(self, core_type):
            return [*super()._sim_incore_compile_flags(core_type), *flags]

    return FlagCompiler(platform)


def _signature(slots, sizes):
    result = []
    for slot in slots:
        if isinstance(slot, RepeatedSlot):
            count = sizes[slot.name]
            if count > slot.maximum:
                raise ValueError(f"{slot.name} exceeds the kernel's maximum of {slot.maximum}")
            result.extend([slot.direction] * count)
        else:
            result.append(slot)
    return result


class Program:
    def __init__(self, entry: Orchestration, *, extra_kernels=()):
        if not isinstance(entry, Orchestration) or entry.graph:
            raise TypeError("Program expects an @wse.orchestration function")
        self.entry = entry
        self.extra_kernels = tuple(extra_kernels)
        self._native: dict[tuple, _Native] = {}
        self._compiled: dict[tuple, CompiledProgram] = {}

    @cached_property
    def lowered(self) -> OrchModule:
        return self.entry.lower(self.extra_kernels)

    def emit_sources(self, *, array_lengths=None) -> dict[str, str]:
        sources = {"orchestration.cpp": emit_cpp(self.lowered, array_lengths)}
        layouts = {}
        for spec in (self.entry, *self.lowered.graphs, *self.lowered.kernels):
            for param in (spec.params or {}).values():
                layout = param.layout
                if layout:
                    name = layout.__name__
                    if layouts.setdefault(name, layout) is not layout:
                        raise WseCompileError(f"conflicting layouts named {name}")
                    sources[f"layout_{name}.h"] = layout.emit_cpp_header()
        if layouts:
            sources["layout.h"] = "#pragma once\n" + "".join(
                f'#include "layout_{name}.h"\n' for name in layouts
            )
        for k in self.lowered.kernels:
            if isinstance(k, ExternKernel):
                continue
            filename = f"kernel_{k.name}.cpp"
            if filename in sources:
                raise WseCompileError(f"conflicting kernels named {k.name}")
            sources[filename] = k.emit_cpp()
        return sources

    def _write(self, root: Path, sizes) -> None:
        root.mkdir(exist_ok=True, parents=True)
        for file, source in self.emit_sources(array_lengths=sizes).items():
            (root / file).write_text(source)

    def _build(self, platform, root, sizes, orch_includes):
        from simpler_setup.pto_isa import ensure_pto_isa_root, prepared_pto_isa_root

        self._write(root, sizes)
        compiler = _compiler(platform)
        includes = compiler.get_orchestration_include_dirs(_RUNTIME)
        try:
            isa = prepared_pto_isa_root()
        except OSError:
            isa = ensure_pto_isa_root()
        images = {}
        binaries = {}
        for k in self.lowered.kernels:
            source = root / f"kernel_{k.name}.cpp"
            flags, core = (), ""
            if isinstance(k, ExternKernel):
                source, flags, core = k.source_path, k.extra_compile_flags, k.core_type
            key = source, flags, core, k.extra_include_dirs
            if key not in binaries:
                tool = _compiler(platform, flags) if flags else compiler
                binaries[key] = tool.compile_incore(
                    str(source),
                    core_type=core,
                    extra_include_dirs=[*includes, *k.extra_include_dirs],
                    build_dir=str(root),
                    pto_isa_root=isa,
                )
            images[k] = binaries[key]
        binary = compiler.compile_orchestration(
            _RUNTIME,
            str(root / "orchestration.cpp"),
            extra_include_dirs=list(orch_includes),
            build_dir=str(root),
        )
        return _Native(binary, images)

    def assemble(self, platform="wsesim", **kwargs):
        return self.compile(platform, **kwargs).chip_callable

    def compile(
        self,
        platform: str = "wsesim",
        *,
        build_dir: str | Path | None = None,
        dump_dir: str | Path | None = None,
        array_lengths: Mapping[str, int] | None = None,
        count: int | None = None,
        extra_orch_include_dirs=(),
    ) -> CompiledProgram:
        arrays = self.entry.arrays
        if count is not None:
            if len(arrays) != 1 or array_lengths is not None:
                raise ValueError("count requires exactly one array and no array_lengths")
            array_lengths = {arrays[0]: count}
        sizes = dict(array_lengths or {})
        if set(sizes) != set(arrays):
            raise ValueError(f"expected array_lengths for {arrays}")
        for name, n in sizes.items():
            param = self.entry.params[name]
            maximum = param.max_count
            if type(n) is not int or maximum is None or not 1 <= n <= maximum:
                raise ValueError(f"{name} length must be in [1, {maximum}]")
            if param.pattern and n % len(param.pattern):
                raise ValueError(f"{name} length must contain complete direction records")
        lengths = tuple(sizes[n] for n in arrays)
        includes = tuple(str(Path(d).resolve()) for d in extra_orch_include_dirs)
        native_key = (platform, includes, tuple(sizes[n] for n in self.entry.arrays_of(True)[:-1]))
        key = (native_key, lengths)
        if dump_dir is not None:
            self._write(Path(dump_dir), sizes)
        if key in self._compiled:
            return self._compiled[key]
        signatures = {k: _signature(slots, sizes) for k, slots in self.lowered.signatures.items()}
        if native_key not in self._native:
            if build_dir is None:
                with TemporaryDirectory(prefix="wse-") as directory:
                    self._native[native_key] = self._build(
                        platform, Path(directory), sizes, includes
                    )
            else:
                self._native[native_key] = self._build(
                    platform, Path(build_dir).resolve(), sizes, includes
                )
        native = self._native[native_key]
        signature = []
        for name in wire_order(self.entry.params):
            param = self.entry.params[name]
            signature.extend(param.direction_at(i) for i in range(sizes.get(name, 1)))
        signature.extend([ArgDirection.SCALAR] * len(self.entry.arrays_of(False)[:-1]))
        chip = ChipCallable.build(
            signature=signature,
            func_name="aicpu_orchestration_entry",
            config_name="aicpu_orchestration_config",
            binary=native.orchestration,
            children=[
                (kid, CoreCallable.build(signature=signatures[k], binary=native.binaries[k]))
                for k, kid in self.lowered.kernels.items()
            ],
        )
        result = CompiledProgram(self, platform, lengths, chip, native.orchestration)
        self._compiled[key] = result
        return result
