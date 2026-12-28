"""Linx SoC hardware model, target specification extensions, and simpler JSON loader."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backend import Backend, BackendCapability
from .registry import BackendRegistry, try_get_backend
from .soc import (
    PE,
    Core,
    Die,
    Mem,
    MemoryScope,
    MemorySpace,
    RegFile,
    SoC,
    UnitAccessRule,
    UnitKind,
    _require_bool,
    _require_int,
    _require_power_of_two,
)

# Binary byte constants aligned with doc/linx-soc-architecture.html and
# simpler's default_simulation.json / hardware_spec.h.
KIB = 1024
MIB = 1024 * KIB
GIB = 1024 * MIB

DEFAULT_DIE_COUNT = 4
DEFAULT_CORES_PER_DIE = 36
DEFAULT_CORE_COUNT = DEFAULT_DIE_COUNT * DEFAULT_CORES_PER_DIE  # 144
DEFAULT_PES_PER_CORE = 4

DEFAULT_CELL_BYTES = 256 * KIB
DEFAULT_SHARED_BYTES = 256 * KIB
DEFAULT_L1_BYTES = 100 * MIB  # 104,857,600 bytes
DEFAULT_L1_RESERVE_BYTES = 256 * KIB  # 262,144 bytes
DEFAULT_GM_BYTES = 64 * GIB  # 68,719,476,736 bytes

DEFAULT_SRAM_ALIGNMENT = 128
DEFAULT_GRAPH_EXCHANGE_POOL_RESERVE_BYTES = 20 * KIB
MAX_NOTIFY_COUNTERS_PER_CORE = 4096  # 12-bit CounterID hardware encoding limit
DEFAULT_KERNEL_SYNC_SRAM_BYTES = 512 * KIB
DEFAULT_CALENDAR_SYNC_SRAM_BYTES = 512 * KIB
DEFAULT_DMA_SLOTS_PER_PE = 2
DEFAULT_MAX_SHARD_PHASES = 64


@dataclass(frozen=True)
class LinxMemorySpec:
    """Memory and DMA parameters for Linx WSE targets."""

    sram_alignment: int = DEFAULT_SRAM_ALIGNMENT
    default_runtime_reserve_bytes: int = DEFAULT_L1_RESERVE_BYTES
    graph_exchange_pool_reserve_bytes: int = DEFAULT_GRAPH_EXCHANGE_POOL_RESERVE_BYTES
    supports_cross_core_l1_dma: bool = True

    def __post_init__(self) -> None:
        _require_power_of_two(self.sram_alignment, "sram_alignment")
        _require_int(
            self.default_runtime_reserve_bytes,
            "default_runtime_reserve_bytes",
            minimum=0,
        )
        _require_int(
            self.graph_exchange_pool_reserve_bytes,
            "graph_exchange_pool_reserve_bytes",
            minimum=0,
        )
        _require_bool(self.supports_cross_core_l1_dma, "supports_cross_core_l1_dma")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sram_alignment": self.sram_alignment,
            "default_runtime_reserve_bytes": self.default_runtime_reserve_bytes,
            "graph_exchange_pool_reserve_bytes": self.graph_exchange_pool_reserve_bytes,
            "supports_cross_core_l1_dma": self.supports_cross_core_l1_dma,
        }


@dataclass(frozen=True)
class LinxSyncSpec:
    """Synchronization, counter, and DMA ticket limits for Linx WSE targets."""

    notify_counters_per_core: int | tuple[int, ...] = MAX_NOTIFY_COUNTERS_PER_CORE
    kernel_sync_sram_bytes: int = DEFAULT_KERNEL_SYNC_SRAM_BYTES
    calendar_sync_sram_bytes: int = DEFAULT_CALENDAR_SYNC_SRAM_BYTES
    dma_slots_per_pe: int = DEFAULT_DMA_SLOTS_PER_PE
    max_shard_phases: int = DEFAULT_MAX_SHARD_PHASES

    def __post_init__(self) -> None:
        counters = self.notify_counters_per_core
        if type(counters) is int:
            if not 0 <= counters <= MAX_NOTIFY_COUNTERS_PER_CORE:
                raise ValueError(
                    f"notify_counters_per_core must be in [0, {MAX_NOTIFY_COUNTERS_PER_CORE}], "
                    f"got {counters}"
                )
        elif isinstance(counters, Sequence) and not isinstance(counters, (str, bytes)):
            normalized: list[int] = []
            for idx, entry in enumerate(counters):
                val = _require_int(entry, f"notify_counters_per_core[{idx}]", minimum=0)
                if val > MAX_NOTIFY_COUNTERS_PER_CORE:
                    raise ValueError(
                        f"notify_counters_per_core[{idx}] must be <= "
                        f"{MAX_NOTIFY_COUNTERS_PER_CORE}, got {val}"
                    )
                normalized.append(val)
            if not normalized:
                raise ValueError("notify_counters_per_core sequence must not be empty")
            object.__setattr__(self, "notify_counters_per_core", tuple(normalized))
        else:
            raise TypeError(
                "notify_counters_per_core must be an int or sequence of ints, "
                f"got {type(counters).__name__}"
            )
        _require_int(self.kernel_sync_sram_bytes, "kernel_sync_sram_bytes", minimum=0)
        _require_int(self.calendar_sync_sram_bytes, "calendar_sync_sram_bytes", minimum=0)
        _require_int(self.dma_slots_per_pe, "dma_slots_per_pe", minimum=1)
        _require_int(self.max_shard_phases, "max_shard_phases", minimum=1)

    def counters_for_core(self, core_id: int) -> int:
        idx = _require_int(core_id, "core_id", minimum=0)
        if type(self.notify_counters_per_core) is int:
            return self.notify_counters_per_core
        if idx >= len(self.notify_counters_per_core):
            raise ValueError(
                f"core_id {idx} out of range for per-core notify_counters_per_core "
                f"(length {len(self.notify_counters_per_core)})"
            )
        return self.notify_counters_per_core[idx]

    def to_dict(self) -> dict[str, Any]:
        counters: int | list[int] = (
            self.notify_counters_per_core
            if type(self.notify_counters_per_core) is int
            else list(self.notify_counters_per_core)
        )
        return {
            "notify_counters_per_core": counters,
            "kernel_sync_sram_bytes": self.kernel_sync_sram_bytes,
            "calendar_sync_sram_bytes": self.calendar_sync_sram_bytes,
            "dma_slots_per_pe": self.dma_slots_per_pe,
            "max_shard_phases": self.max_shard_phases,
        }


@dataclass(frozen=True)
class LinxTargetSpec:
    """Read-only target specification extension for Linx backends."""

    toolchain_arch: str = "linx"
    default_sim_platform: str = "wsesim"
    devices_per_gm_domain: int = 1
    memory: LinxMemorySpec = LinxMemorySpec()
    sync: LinxSyncSpec = LinxSyncSpec()

    def __post_init__(self) -> None:
        if not isinstance(self.toolchain_arch, str) or not self.toolchain_arch.strip():
            raise ValueError("toolchain_arch must be a non-empty string")
        if not isinstance(self.default_sim_platform, str):
            raise TypeError("default_sim_platform must be a string")
        _require_int(self.devices_per_gm_domain, "devices_per_gm_domain", minimum=1)
        if not isinstance(self.memory, LinxMemorySpec):
            raise TypeError("memory must be a LinxMemorySpec")
        if not isinstance(self.sync, LinxSyncSpec):
            raise TypeError("sync must be a LinxSyncSpec")

    def to_dict(self) -> dict[str, Any]:
        return {
            "toolchain_arch": self.toolchain_arch,
            "default_sim_platform": self.default_sim_platform,
            "devices_per_gm_domain": self.devices_per_gm_domain,
            "memory": self.memory.to_dict(),
            "sync": self.sync.to_dict(),
        }


def _default_linx_capabilities(has_gm: bool) -> tuple[BackendCapability, ...]:
    caps = [
        BackendCapability(
            id="linx.per_pe_cell_register",
            summary="Each PE owns a private 256 KiB CELL register file.",
            note="Register-file storage; not byte-addressable or DMA-addressable.",
        ),
        BackendCapability(
            id="linx.shared_register_slots",
            summary="Each Core has a 256 KiB Shared register file shared by its 4 PEs.",
            note="Accessible directly by Cube and via bidirectional Shared <-> CELL moves; "
            "Vec units must stage through CELL.",
        ),
        BackendCapability(
            id="linx.cube_fixpipe_writeback",
            summary="Cube writes results back to CELL through Fixpipe.",
            note="CELL -> Cube input and Cube -> Fixpipe -> CELL writeback are separate paths.",
        ),
        BackendCapability(
            id="linx.l1_cross_core_dma",
            summary="Off-core per-Core L1 Buffer supports cross-Core NoC DMA.",
            note="L1 connects to each PE's CELL register and Core Shared register.",
        ),
        BackendCapability(
            id="linx.write_with_notify",
            summary="Cross-Core L1 DMA supports byte-counted WriteWithNotify arrivals.",
        ),
    ]
    if has_gm:
        caps.append(
            BackendCapability(
                id="linx.global_memory_domain",
                summary="SoC attaches to a shared domain-level GM window via L1.",
            )
        )
    return tuple(caps)


def create_linx_soc(
    *,
    name: str = "linx_soc_144",
    die_count: int | None = None,
    cores_per_die: int | Sequence[int] = DEFAULT_CORES_PER_DIE,
    pes_per_core: int = DEFAULT_PES_PER_CORE,
    cell_bytes: int = DEFAULT_CELL_BYTES,
    shared_bytes: int = DEFAULT_SHARED_BYTES,
    l1_bytes: int = DEFAULT_L1_BYTES,
    l1_reserve_bytes: int = DEFAULT_L1_RESERVE_BYTES,
    l1_alignment: int = DEFAULT_SRAM_ALIGNMENT,
    global_memory_bytes: int = DEFAULT_GM_BYTES,
    gm_alignment: int = DEFAULT_SRAM_ALIGNMENT,
) -> SoC:
    """Create a validated Linx SoC matching doc/linx-soc-architecture.html.

    Per PE: 1 Scalar, 1 Cube, 1 Fixpipe, 3 Vec (v-int, v-fma, v-lnexp),
    and 1 private CELL RegFile (256 KiB).
    Per Core: 4 PEs, 1 Shared RegFile (256 KiB), and 1 off-core L1 Mem (100 MiB).
    SoC: 4 Dies totaling 144 Cores (default 4 x 36) and optional domain GM (64 GiB).
    """
    _require_int(pes_per_core, "pes_per_core", minimum=1)
    _require_int(global_memory_bytes, "global_memory_bytes", minimum=0)

    pe = PE(
        units={
            UnitKind.SCALAR: 1,
            UnitKind.CUBE: 1,
            UnitKind.FIXPIPE: 1,
            UnitKind.V_INT: 1,
            UnitKind.V_FMA: 1,
            UnitKind.V_LNEXP: 1,
        },
        reg_files=(
            RegFile(
                space=MemorySpace.CELL,
                size_bytes=cell_bytes,
                scope=MemoryScope.PE,
                slot_addressed=False,
            ),
        ),
    )
    core = Core.from_pe(
        pe,
        pes_per_core,
        reg_files=(
            RegFile(
                space=MemorySpace.SHARED,
                size_bytes=shared_bytes,
                scope=MemoryScope.CORE,
                slot_addressed=True,
            ),
        ),
        mems=(
            Mem(
                space=MemorySpace.L1,
                size_bytes=l1_bytes,
                alignment=l1_alignment,
                scope=MemoryScope.CORE,
                reserved_bytes=l1_reserve_bytes,
                dma_capable=True,
                cross_core_dma=True,
                host_accessible=True,
            ),
        ),
    )

    if isinstance(cores_per_die, Sequence) and not isinstance(cores_per_die, (str, bytes)):
        if not cores_per_die:
            raise ValueError("cores_per_die sequence must not be empty")
        if die_count is not None:
            expected_dies = _require_int(die_count, "die_count", minimum=1)
            if len(cores_per_die) != expected_dies:
                raise ValueError(
                    f"die_count ({expected_dies}) does not match "
                    f"len(cores_per_die) ({len(cores_per_die)})"
                )
        die_entries = tuple(
            (Die.from_core(core, _require_int(n, f"cores_per_die[{i}]", minimum=1)), 1)
            for i, n in enumerate(cores_per_die)
        )
    else:
        resolved_die_count = (
            DEFAULT_DIE_COUNT
            if die_count is None
            else _require_int(die_count, "die_count", minimum=1)
        )
        per_die = _require_int(cores_per_die, "cores_per_die", minimum=1)
        die_entries = ((Die.from_core(core, per_die), resolved_die_count),)

    soc_mems: tuple[Mem, ...] = ()
    mem_graph: dict[MemorySpace, tuple[MemorySpace, ...]] = {
        MemorySpace.CELL: (MemorySpace.SHARED, MemorySpace.L1),
        MemorySpace.SHARED: (MemorySpace.CELL, MemorySpace.L1),
        MemorySpace.L1: (MemorySpace.CELL, MemorySpace.SHARED),
    }
    if global_memory_bytes > 0:
        soc_mems = (
            Mem(
                space=MemorySpace.GM,
                size_bytes=global_memory_bytes,
                alignment=gm_alignment,
                scope=MemoryScope.SOC,
                reserved_bytes=0,
                dma_capable=True,
                cross_core_dma=False,
                host_accessible=True,
            ),
        )
        mem_graph[MemorySpace.L1] = (MemorySpace.CELL, MemorySpace.SHARED, MemorySpace.GM)
        mem_graph[MemorySpace.GM] = (MemorySpace.L1,)

    unit_rules = (
        UnitAccessRule(
            unit=UnitKind.CUBE,
            read_spaces=(MemorySpace.CELL, MemorySpace.SHARED),
            write_spaces=(MemorySpace.CELL,),
            writeback_via={MemorySpace.CELL: UnitKind.FIXPIPE},
        ),
        UnitAccessRule(
            unit=UnitKind.V_INT,
            read_spaces=(MemorySpace.CELL,),
            write_spaces=(MemorySpace.CELL,),
        ),
        UnitAccessRule(
            unit=UnitKind.V_FMA,
            read_spaces=(MemorySpace.CELL,),
            write_spaces=(MemorySpace.CELL,),
        ),
        UnitAccessRule(
            unit=UnitKind.V_LNEXP,
            read_spaces=(MemorySpace.CELL,),
            write_spaces=(MemorySpace.CELL,),
        ),
    )

    return SoC(
        name=name,
        die_counts=die_entries,
        mems=soc_mems,
        mem_graph=mem_graph,
        unit_rules=unit_rules,
    )


class LinxBackend(Backend):
    """Built-in hardware backend for Linx SoC / simpler wsesim targets."""

    _singleton: LinxBackend | None = None

    def __init__(
        self,
        soc: SoC | None = None,
        *,
        target_spec: LinxTargetSpec | None = None,
        type_name: str = "linx",
    ) -> None:
        if not isinstance(type_name, str) or not type_name.strip():
            raise ValueError("type_name must be a non-empty string")
        resolved_soc = create_linx_soc() if soc is None else soc
        resolved_spec = LinxTargetSpec() if target_spec is None else target_spec
        if not isinstance(resolved_spec, LinxTargetSpec):
            raise TypeError(f"expected LinxTargetSpec, got {type(resolved_spec).__name__}")
        # Cross-check per-core notify counter array length against SoC core count.
        counters = resolved_spec.sync.notify_counters_per_core
        if isinstance(counters, tuple) and len(counters) != resolved_soc.total_core_count():
            raise ValueError(
                f"notify_counters_per_core length ({len(counters)}) must match "
                f"SoC total_core_count ({resolved_soc.total_core_count()})"
            )
        has_gm = resolved_soc.get_mem(MemorySpace.GM) is not None
        super().__init__(resolved_soc, capabilities=_default_linx_capabilities(has_gm))
        self._type_name = type_name
        self._register_extension(resolved_spec)

    @property
    def type_name(self) -> str:
        return self._type_name

    @property
    def arch_family(self) -> str:
        return "linx"

    @property
    def target_name(self) -> str:
        return self._type_name

    @property
    def default_sim_platform(self) -> str:
        return self.require_extension(LinxTargetSpec).default_sim_platform

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["target_spec"] = self.require_extension(LinxTargetSpec).to_dict()
        return payload

    @classmethod
    def instance(cls) -> LinxBackend:
        if cls._singleton is None:
            cls._singleton = cls()
        return cls._singleton

    @classmethod
    def from_simpler_config(
        cls,
        config: str | Path | Mapping[str, Any],
        *,
        die_count: int | None = None,
        cores_per_die: Sequence[int] | None = None,
        name: str | None = None,
        type_name: str = "linx",
    ) -> LinxBackend:
        """Build a LinxBackend from a simpler simulation JSON file or mapping."""
        if isinstance(config, (str, Path)):
            path = Path(config)
            raw = json.loads(path.read_text())
            default_name = path.stem
        elif isinstance(config, Mapping):
            raw = config
            default_name = "linx_custom"
        else:
            raise TypeError(f"expected path or mapping, got {type(config).__name__}")

        if not isinstance(raw, Mapping):
            raise ValueError("simpler simulation config root must be a JSON object")
        hw = raw.get("hardware")
        if not isinstance(hw, Mapping):
            raise ValueError("simpler simulation config missing 'hardware' object")
        rt = raw.get("runtime", {})
        if not isinstance(rt, Mapping):
            raise ValueError("simpler simulation config 'runtime' must be an object")

        core_count = _require_int(hw.get("core_count"), "hardware.core_count", minimum=1)
        pe_per_core = _require_int(
            hw.get("pe_per_core", DEFAULT_PES_PER_CORE),
            "hardware.pe_per_core",
            minimum=1,
        )
        sram_bytes = _require_int(
            hw.get("sram_bytes_per_core", DEFAULT_L1_BYTES),
            "hardware.sram_bytes_per_core",
            minimum=1,
        )
        reserve_bytes = _require_int(
            rt.get("sram_reserve_bytes_per_core", DEFAULT_L1_RESERVE_BYTES),
            "runtime.sram_reserve_bytes_per_core",
            minimum=0,
        )
        gm_bytes = _require_int(
            hw.get("global_memory_bytes", DEFAULT_GM_BYTES),
            "hardware.global_memory_bytes",
            minimum=0,
        )
        devices_per_gm_domain = _require_int(
            hw.get("devices_per_gm_domain", 1),
            "hardware.devices_per_gm_domain",
            minimum=1,
        )
        kernel_sync_bytes = _require_int(
            hw.get("kernel_sync_sram_bytes", DEFAULT_KERNEL_SYNC_SRAM_BYTES),
            "hardware.kernel_sync_sram_bytes",
            minimum=0,
        )
        calendar_sync_bytes = _require_int(
            hw.get("calendar_sync_sram_bytes", DEFAULT_CALENDAR_SYNC_SRAM_BYTES),
            "hardware.calendar_sync_sram_bytes",
            minimum=0,
        )
        notify_counters = hw.get("notify_counters_per_core", MAX_NOTIFY_COUNTERS_PER_CORE)

        if cores_per_die is not None:
            if die_count is not None and len(cores_per_die) != die_count:
                raise ValueError(
                    f"die_count ({die_count}) does not match len(cores_per_die) "
                    f"({len(cores_per_die)})"
                )
            die_split = tuple(
                _require_int(n, f"cores_per_die[{i}]", minimum=1)
                for i, n in enumerate(cores_per_die)
            )
            if sum(die_split) != core_count:
                raise ValueError(
                    f"sum(cores_per_die) ({sum(die_split)}) does not match "
                    f"hardware.core_count ({core_count})"
                )
            soc_die_count = len(die_split)
            soc_cores_per_die: int | Sequence[int] = die_split
        else:
            if die_count is not None:
                soc_die_count = _require_int(die_count, "die_count", minimum=1)
                if core_count % soc_die_count != 0:
                    raise ValueError(
                        f"hardware.core_count ({core_count}) is not divisible by "
                        f"die_count ({soc_die_count}); pass cores_per_die explicitly"
                    )
                soc_cores_per_die = core_count // soc_die_count
            elif core_count % DEFAULT_DIE_COUNT == 0:
                soc_die_count = DEFAULT_DIE_COUNT
                soc_cores_per_die = core_count // DEFAULT_DIE_COUNT
            else:
                soc_die_count = 1
                soc_cores_per_die = core_count

        soc = create_linx_soc(
            name=name or f"{default_name}_{core_count}core",
            die_count=soc_die_count,
            cores_per_die=soc_cores_per_die,
            pes_per_core=pe_per_core,
            l1_bytes=sram_bytes,
            l1_reserve_bytes=reserve_bytes,
            global_memory_bytes=gm_bytes,
        )
        spec = LinxTargetSpec(
            devices_per_gm_domain=devices_per_gm_domain,
            memory=LinxMemorySpec(default_runtime_reserve_bytes=reserve_bytes),
            sync=LinxSyncSpec(
                notify_counters_per_core=notify_counters,
                kernel_sync_sram_bytes=kernel_sync_bytes,
                calendar_sync_sram_bytes=calendar_sync_bytes,
            ),
        )
        return cls(soc, target_spec=spec, type_name=type_name)


def get_linx_target_spec(backend: Backend | None = None) -> LinxTargetSpec | None:
    """Return the LinxTargetSpec extension for the given or configured backend."""
    resolved = try_get_backend() if backend is None else backend
    if resolved is None:
        return None
    if not isinstance(resolved, Backend):
        raise TypeError(f"expected Backend or None, got {type(resolved).__name__}")
    return resolved.get_extension(LinxTargetSpec)


# Register the default built-in Linx SoC backend singleton on module import.
BackendRegistry.instance().register_singleton(
    "linx",
    LinxBackend.instance(),
    aliases=("wsesim",),
)
