"""Session-owned SRAM windows, typed host transfers and lazy registration."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING, Any

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, TaskArgs, TensorArgType

from .assemble import CompiledProgram, Program
from .frontend import Orchestration
from .layout import SramBuffer, SramInstance, SramStruct, aligned, check_layout, field
from .types import DType, u8, wire_order

if TYPE_CHECKING:
    from simpler.worker import Worker

_TAGS = {
    D.IN: TensorArgType.INPUT,
    D.INOUT: TensorArgType.INOUT,
    D.OUT: TensorArgType.OUTPUT_EXISTING,
}
_Buffer = SramBuffer | SramInstance


class DeviceSession:
    def __init__(self, device_id: int = 0, platform: str = "wsesim"):
        self.device_id = device_id
        self.platform = platform
        self._worker: Worker | None = None
        self._cursors: dict[int, int] = {}
        self._handles: dict[CompiledProgram, Any] = {}
        self._programs: dict[Orchestration, Program] = {}

    def __enter__(self) -> DeviceSession:
        if self._worker is not None:
            raise RuntimeError("session already open")
        from simpler.worker import Worker

        worker = Worker(
            level=2, platform=self.platform, runtime="host_build_graph", device_id=self.device_id
        )
        worker.init()
        self._worker = worker
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._worker is None:
            return
        worker, self._worker = self._worker, None
        try:
            for handle in self._handles.values():
                worker.unregister(handle)
        finally:
            self._handles.clear()
            self._cursors.clear()
            worker.close()

    @property
    def _active(self) -> Worker:
        if self._worker is None:
            raise RuntimeError("use DeviceSession as a context manager")
        return self._worker

    def _alloc(self, core: int, nbytes: int, align: int) -> Any:
        if type(core) is not int or core < 0:
            raise ValueError("core must be a nonnegative integer")
        local = self._active.device_memory().get_base_addr(memory="local", coreid=core)
        offset = aligned(local.base + self._cursors.get(core, 0), align) - local.base
        if offset + nbytes > local.nbytes:
            raise MemoryError(f"core {core}: allocation exceeds {local.nbytes} bytes of SRAM")
        self._cursors[core] = offset + nbytes
        return local + offset

    def alloc_tensor(
        self, core: int, shape: tuple[int, ...], dtype: DType, align: int = 64
    ) -> SramBuffer:
        item = field(dtype, shape, align)
        address = self._alloc(core, item.nbytes, item.align)
        return SramBuffer(address, core, item.shape, dtype, self._active)

    def alloc_sram(self, core: int, layout: type[SramStruct], align: int = 64) -> SramInstance:
        check_layout(layout)
        aligned(0, align)
        address = self._alloc(core, layout.total_bytes, max(align, layout.alignment))
        return layout.bind(address, core=core, owner=self._active)

    def _check(self, buf: _Buffer) -> None:
        if not isinstance(buf, (SramBuffer, SramInstance)) or buf.owner is not self._active:
            raise TypeError("expected an SRAM allocation from this session")

    def _host(self, buf: _Buffer, value: Any, *, writing: bool) -> Any:
        self._check(buf)
        if hasattr(value, "data_ptr"):
            if value.device.type != "cpu" or not value.is_contiguous():
                raise ValueError("expected a contiguous CPU tensor")
            size = value.numel() * value.element_size()
        else:
            view = memoryview(value)
            if not view.c_contiguous:
                raise ValueError("expected a contiguous buffer")
            size = view.nbytes
            if view.readonly:
                if writing:
                    raise TypeError("copy_from requires a writable target")
                value = bytearray(view)
        if size != buf.nbytes:
            raise ValueError(f"transfer needs exactly {buf.nbytes} bytes, got {size}")
        return value

    def copy_to(self, buf: _Buffer, source: Any) -> None:
        value = self._host(buf, source, writing=False)
        self._active.copy_to(buf.address, value)

    def copy_from(self, target: Any, buf: _Buffer) -> None:
        value = self._host(buf, target, writing=True)
        self._active.copy_from(value, buf.address)

    def _arguments(
        self, program: Program, values: dict[str, Any]
    ) -> tuple[TaskArgs, dict[str, int]]:
        args = TaskArgs()
        sizes = {}
        for name in wire_order(program.entry.params):
            p = program.entry.params[name]
            value = values[name]
            if p.max_count:
                if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= p.max_count:
                    raise ValueError(f"{name} requires 1..{p.max_count} buffers")
                sizes[name] = len(value)
            for i, buf in enumerate(value if p.max_count else (value,)):
                if p.scalar:
                    args.add_scalar(p.dtype.pack(buf))
                    continue
                self._check(buf)
                if p.layout or (p.dtype is None and isinstance(buf, SramInstance)):
                    if p.layout and (
                        not isinstance(buf, SramInstance) or buf.layout is not p.layout
                    ):
                        raise TypeError(f"{name} expects {p.layout.__name__}")
                    shape, dtype = (buf.nbytes,), u8
                else:
                    if not isinstance(buf, SramBuffer) or (
                        p.dtype is not None and buf.dtype is not p.dtype
                    ):
                        raise TypeError(f"{name} expects a {p.dtype.name} tensor")
                    shape, dtype = buf.shape, buf.dtype
                tensor = buf.address.tensor(shapes=shape, dtype=dtype.data_type)
                args.add_tensor(tensor, _TAGS[p.direction_at(i)])
        for array, count in program.lowered.block_counts:
            if not 1 <= values[count] <= sizes[array]:
                raise ValueError(f"{count} exceeds the valid block range for {array}")
        for name in program.entry.arrays_of(False)[:-1]:
            args.add_scalar(sizes[name])
        return args, sizes

    def run(
        self,
        program: Program | CompiledProgram | Orchestration,
        *args: Any,
        output_dir: str | Path | None = None,
        enable_dep_gen: bool = False,
        enable_chip_swimlane: int = 0,
        **kwargs: Any,
    ) -> None:
        worker = self._active
        if isinstance(program, Orchestration):
            program = self._programs.setdefault(program, Program(program))
        source = program.program if isinstance(program, CompiledProgram) else program
        values = inspect.signature(source.entry.fn).bind(*args, **kwargs).arguments
        task, sizes = self._arguments(source, values)
        if isinstance(program, CompiledProgram):
            if program.platform != self.platform or program.array_lengths != tuple(
                sizes[n] for n in source.entry.arrays
            ):
                raise ValueError("compiled platform or array lengths do not match this invocation")
            compiled = program
        else:
            compiled = source.compile(self.platform, array_lengths=sizes)
        if compiled not in self._handles:
            self._handles[compiled] = worker.register(compiled.chip_callable)
        config = CallConfig()
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            config.output_prefix = str(Path(output_dir).resolve())
        config.enable_dep_gen = enable_dep_gen
        config.enable_chip_swimlane = enable_chip_swimlane
        worker.run(self._handles[compiled], task, config)

    launch = run
