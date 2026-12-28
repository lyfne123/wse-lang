"""Immutable SoC hardware topology, storage specs, and data-path contracts."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_power_of_two(value: Any, name: str) -> int:
    n = _require_int(value, name, minimum=1)
    if n & (n - 1):
        raise ValueError(f"{name} must be a positive power of two, got {n}")
    return n


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


class MemorySpace(Enum):
    """Logical/physical storage space categories in the SoC data-path graph."""

    CELL = "cell"
    SHARED = "shared"
    L1 = "l1"
    GM = "gm"


class MemoryScope(Enum):
    """Hardware ownership and sharing boundary for a storage component."""

    PE = "pe"
    CORE = "core"
    DIE = "die"
    SOC = "soc"


class UnitKind(Enum):
    """Execution and data-path units inside a PE."""

    SCALAR = "scalar"
    CUBE = "cube"
    FIXPIPE = "fixpipe"
    V_INT = "v-int"
    V_FMA = "v-fma"
    V_LNEXP = "v-lnexp"

    @property
    def is_vec(self) -> bool:
        return self in (UnitKind.V_INT, UnitKind.V_FMA, UnitKind.V_LNEXP)


_UNIT_ORDER = {unit: idx for idx, unit in enumerate(UnitKind)}


@dataclass(frozen=True)
class RegFile:
    """Register-file storage (e.g. per-PE CELL or core-shared Shared register).

    Register files are not byte-addressable memories and cannot act as DMA or
    host transfer endpoints.
    """

    space: MemorySpace
    size_bytes: int
    scope: MemoryScope
    slot_addressed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.space, MemorySpace):
            raise TypeError(f"space must be a MemorySpace, got {type(self.space).__name__}")
        if not isinstance(self.scope, MemoryScope):
            raise TypeError(f"scope must be a MemoryScope, got {type(self.scope).__name__}")
        _require_int(self.size_bytes, "size_bytes", minimum=1)
        _require_bool(self.slot_addressed, "slot_addressed")

    @property
    def is_register(self) -> bool:
        return True

    @property
    def byte_addressable(self) -> bool:
        return False

    @property
    def dma_capable(self) -> bool:
        return False

    @property
    def host_accessible(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "reg_file",
            "space": self.space.value,
            "size_bytes": self.size_bytes,
            "scope": self.scope.value,
            "slot_addressed": self.slot_addressed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegFile:
        if data.get("kind", "reg_file") != "reg_file":
            raise ValueError(f"expected reg_file storage dict, got kind={data.get('kind')!r}")
        return cls(
            space=MemorySpace(data["space"]),
            size_bytes=data["size_bytes"],
            scope=MemoryScope(data["scope"]),
            slot_addressed=data.get("slot_addressed", False),
        )


@dataclass(frozen=True)
class Mem:
    """Byte-addressable memory component (e.g. off-core L1 Buffer or SoC GM)."""

    space: MemorySpace
    size_bytes: int
    alignment: int
    scope: MemoryScope
    reserved_bytes: int = 0
    dma_capable: bool = False
    cross_core_dma: bool = False
    host_accessible: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.space, MemorySpace):
            raise TypeError(f"space must be a MemorySpace, got {type(self.space).__name__}")
        if not isinstance(self.scope, MemoryScope):
            raise TypeError(f"scope must be a MemoryScope, got {type(self.scope).__name__}")
        _require_int(self.size_bytes, "size_bytes", minimum=1)
        _require_power_of_two(self.alignment, "alignment")
        _require_int(self.reserved_bytes, "reserved_bytes", minimum=0)
        if self.reserved_bytes > self.size_bytes:
            raise ValueError(
                f"{self.space.value}: reserved_bytes ({self.reserved_bytes}) "
                f"exceeds size_bytes ({self.size_bytes})"
            )
        _require_bool(self.dma_capable, "dma_capable")
        _require_bool(self.cross_core_dma, "cross_core_dma")
        _require_bool(self.host_accessible, "host_accessible")
        if self.cross_core_dma and not self.dma_capable:
            raise ValueError(f"{self.space.value}: cross_core_dma=True requires dma_capable=True")

    @property
    def usable_bytes(self) -> int:
        return self.size_bytes - self.reserved_bytes

    @property
    def is_register(self) -> bool:
        return False

    @property
    def byte_addressable(self) -> bool:
        return True

    def validate_span(
        self,
        offset: int,
        nbytes: int,
        *,
        align: int | None = None,
        usable_only: bool = True,
    ) -> None:
        """Validate a byte span [offset, offset + nbytes) against alignment and bounds."""
        _require_int(offset, "offset", minimum=0)
        _require_int(nbytes, "nbytes", minimum=1)
        _require_bool(usable_only, "usable_only")
        if align is not None:
            effective_align = _require_power_of_two(align, "align")
            if effective_align < self.alignment:
                raise ValueError(
                    f"{self.space.value}: requested align ({effective_align}) is weaker than "
                    f"hardware alignment ({self.alignment})"
                )
        else:
            effective_align = self.alignment
        if offset % effective_align != 0:
            raise ValueError(
                f"{self.space.value}: offset {offset} is not aligned to {effective_align} bytes"
            )
        limit = self.usable_bytes if usable_only else self.size_bytes
        end = offset + nbytes
        if end > limit:
            kind = "usable" if usable_only else "physical"
            raise ValueError(
                f"{self.space.value}: span [{offset}, {end}) ({nbytes} bytes) exceeds "
                f"{kind} capacity ({limit} bytes)"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "mem",
            "space": self.space.value,
            "size_bytes": self.size_bytes,
            "alignment": self.alignment,
            "scope": self.scope.value,
            "reserved_bytes": self.reserved_bytes,
            "dma_capable": self.dma_capable,
            "cross_core_dma": self.cross_core_dma,
            "host_accessible": self.host_accessible,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Mem:
        if data.get("kind", "mem") != "mem":
            raise ValueError(f"expected mem storage dict, got kind={data.get('kind')!r}")
        return cls(
            space=MemorySpace(data["space"]),
            size_bytes=data["size_bytes"],
            alignment=data["alignment"],
            scope=MemoryScope(data["scope"]),
            reserved_bytes=data.get("reserved_bytes", 0),
            dma_capable=data.get("dma_capable", False),
            cross_core_dma=data.get("cross_core_dma", False),
            host_accessible=data.get("host_accessible", False),
        )


Storage = RegFile | Mem


def _normalize_storage(
    reg_files: Iterable[RegFile],
    mems: Iterable[Mem],
    expected_scope: MemoryScope,
    owner_name: str,
) -> tuple[tuple[RegFile, ...], tuple[Mem, ...]]:
    regs = tuple(reg_files)
    memories = tuple(mems)
    seen: set[MemorySpace] = set()
    for reg in regs:
        if not isinstance(reg, RegFile):
            raise TypeError(f"{owner_name}: expected RegFile, got {type(reg).__name__}")
        if reg.scope is not expected_scope:
            raise ValueError(
                f"{owner_name}: RegFile {reg.space.value} has scope {reg.scope.value}, "
                f"expected {expected_scope.value}"
            )
        if reg.space in seen:
            raise ValueError(f"{owner_name}: duplicate storage space {reg.space.value}")
        seen.add(reg.space)
    for mem in memories:
        if not isinstance(mem, Mem):
            raise TypeError(f"{owner_name}: expected Mem, got {type(mem).__name__}")
        if mem.scope is not expected_scope:
            raise ValueError(
                f"{owner_name}: Mem {mem.space.value} has scope {mem.scope.value}, "
                f"expected {expected_scope.value}"
            )
        if mem.space in seen:
            raise ValueError(f"{owner_name}: duplicate storage space {mem.space.value}")
        seen.add(mem.space)
    return regs, memories


def _normalize_counted_items(
    items: Mapping[Any, int] | Iterable[tuple[Any, int]],
    expected_type: type[Any],
    name: str,
    *,
    allow_repeated_keys: bool = False,
) -> tuple[tuple[Any, int], ...]:
    pairs = items.items() if isinstance(items, Mapping) else items
    result: list[tuple[Any, int]] = []
    seen: set[Any] = set()
    for entry in pairs:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError(f"{name}: expected (item, count) pairs")
        item, count = entry
        if not isinstance(item, expected_type):
            raise TypeError(
                f"{name}: expected {expected_type.__name__}, got {type(item).__name__}"
            )
        _require_int(count, f"{name} count", minimum=1)
        if not allow_repeated_keys:
            if item in seen:
                raise ValueError(f"{name}: duplicate entry {item!r}")
            seen.add(item)
        result.append((item, count))
    if not result:
        raise ValueError(f"{name} must not be empty")
    return tuple(result)


@dataclass(frozen=True)
class PE:
    """Processing element with execution units and PE-private storage."""

    units: tuple[tuple[UnitKind, int], ...]
    reg_files: tuple[RegFile, ...] = ()
    mems: tuple[Mem, ...] = ()

    def __init__(
        self,
        units: Mapping[UnitKind, int] | Iterable[tuple[UnitKind, int]],
        reg_files: Iterable[RegFile] = (),
        mems: Iterable[Mem] = (),
    ) -> None:
        normalized_units = _normalize_counted_items(units, UnitKind, "PE.units")
        sorted_units = tuple(sorted(normalized_units, key=lambda pair: _UNIT_ORDER[pair[0]]))
        regs, memories = _normalize_storage(reg_files, mems, MemoryScope.PE, "PE")
        object.__setattr__(self, "units", sorted_units)
        object.__setattr__(self, "reg_files", regs)
        object.__setattr__(self, "mems", memories)

    @property
    def unit_counts(self) -> Mapping[UnitKind, int]:
        return MappingProxyType(dict(self.units))

    def unit_count(self, kind: UnitKind) -> int:
        if not isinstance(kind, UnitKind):
            raise TypeError(f"expected UnitKind, got {type(kind).__name__}")
        for u, count in self.units:
            if u is kind:
                return count
        return 0

    def vec_unit_count(self) -> int:
        return sum(count for u, count in self.units if u.is_vec)

    def get_reg_file(self, space: MemorySpace) -> RegFile | None:
        for reg in self.reg_files:
            if reg.space is space:
                return reg
        return None

    def get_mem(self, space: MemorySpace) -> Mem | None:
        for mem in self.mems:
            if mem.space is space:
                return mem
        return None

    def get_storage(self, space: MemorySpace) -> Storage | None:
        return self.get_reg_file(space) or self.get_mem(space)

    def to_dict(self) -> dict[str, Any]:
        return {
            "units": [{"unit": u.value, "count": c} for u, c in self.units],
            "reg_files": [r.to_dict() for r in self.reg_files],
            "mems": [m.to_dict() for m in self.mems],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PE:
        return cls(
            units=[(UnitKind(e["unit"]), e["count"]) for e in data["units"]],
            reg_files=[RegFile.from_dict(r) for r in data.get("reg_files", ())],
            mems=[Mem.from_dict(m) for m in data.get("mems", ())],
        )


@dataclass(frozen=True)
class Core:
    """Processing core containing PEs and core-scoped storage (e.g. Shared, L1)."""

    pe_counts: tuple[tuple[PE, int], ...]
    reg_files: tuple[RegFile, ...] = ()
    mems: tuple[Mem, ...] = ()

    def __init__(
        self,
        pe_counts: Mapping[PE, int] | Iterable[tuple[PE, int]],
        reg_files: Iterable[RegFile] = (),
        mems: Iterable[Mem] = (),
    ) -> None:
        normalized_pes = _normalize_counted_items(
            pe_counts, PE, "Core.pe_counts", allow_repeated_keys=True
        )
        regs, memories = _normalize_storage(reg_files, mems, MemoryScope.CORE, "Core")
        core_spaces = {s.space for s in (*regs, *memories)}
        for pe, _ in normalized_pes:
            pe_spaces = {s.space for s in (*pe.reg_files, *pe.mems)}
            overlap = core_spaces & pe_spaces
            if overlap:
                names = ", ".join(sorted(s.value for s in overlap))
                raise ValueError(f"Core and PE declare conflicting memory space(s): {names}")
        object.__setattr__(self, "pe_counts", normalized_pes)
        object.__setattr__(self, "reg_files", regs)
        object.__setattr__(self, "mems", memories)

    @classmethod
    def from_pe(
        cls,
        pe: PE,
        count: int,
        *,
        reg_files: Iterable[RegFile] = (),
        mems: Iterable[Mem] = (),
    ) -> Core:
        return cls(((pe, count),), reg_files=reg_files, mems=mems)

    def total_pe_count(self) -> int:
        return sum(count for _, count in self.pe_counts)

    def validate_pe_id(self, pe_id: int) -> int:
        idx = _require_int(pe_id, "pe_id", minimum=0)
        total = self.total_pe_count()
        if idx >= total:
            raise ValueError(f"pe_id {idx} out of range [0, {total})")
        return idx

    def pe_spec(self, pe_id: int) -> PE:
        idx = self.validate_pe_id(pe_id)
        cursor = 0
        for pe, count in self.pe_counts:
            if idx < cursor + count:
                return pe
            cursor += count
        raise AssertionError("unreachable")  # pragma: no cover

    def get_reg_file(self, space: MemorySpace) -> RegFile | None:
        for reg in self.reg_files:
            if reg.space is space:
                return reg
        for pe, _ in self.pe_counts:
            found = pe.get_reg_file(space)
            if found is not None:
                return found
        return None

    def get_mem(self, space: MemorySpace) -> Mem | None:
        for mem in self.mems:
            if mem.space is space:
                return mem
        for pe, _ in self.pe_counts:
            found = pe.get_mem(space)
            if found is not None:
                return found
        return None

    def get_storage(self, space: MemorySpace) -> Storage | None:
        return self.get_reg_file(space) or self.get_mem(space)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pes": [{"pe": pe.to_dict(), "count": count} for pe, count in self.pe_counts],
            "reg_files": [r.to_dict() for r in self.reg_files],
            "mems": [m.to_dict() for m in self.mems],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Core:
        return cls(
            pe_counts=[(PE.from_dict(e["pe"]), e["count"]) for e in data["pes"]],
            reg_files=[RegFile.from_dict(r) for r in data.get("reg_files", ())],
            mems=[Mem.from_dict(m) for m in data.get("mems", ())],
        )


@dataclass(frozen=True)
class Die:
    """Die containing cores and optional die-scoped storage."""

    core_counts: tuple[tuple[Core, int], ...]
    reg_files: tuple[RegFile, ...] = ()
    mems: tuple[Mem, ...] = ()

    def __init__(
        self,
        core_counts: Mapping[Core, int] | Iterable[tuple[Core, int]],
        reg_files: Iterable[RegFile] = (),
        mems: Iterable[Mem] = (),
    ) -> None:
        normalized_cores = _normalize_counted_items(
            core_counts, Core, "Die.core_counts", allow_repeated_keys=True
        )
        regs, memories = _normalize_storage(reg_files, mems, MemoryScope.DIE, "Die")
        die_spaces = {s.space for s in (*regs, *memories)}
        for core, _ in normalized_cores:
            sub_spaces = {s.space for s in (*core.reg_files, *core.mems)}
            for pe, _ in core.pe_counts:
                sub_spaces.update(s.space for s in (*pe.reg_files, *pe.mems))
            overlap = die_spaces & sub_spaces
            if overlap:
                names = ", ".join(sorted(s.value for s in overlap))
                raise ValueError(f"Die and Core/PE declare conflicting memory space(s): {names}")
        object.__setattr__(self, "core_counts", normalized_cores)
        object.__setattr__(self, "reg_files", regs)
        object.__setattr__(self, "mems", memories)

    @classmethod
    def from_core(
        cls,
        core: Core,
        count: int,
        *,
        reg_files: Iterable[RegFile] = (),
        mems: Iterable[Mem] = (),
    ) -> Die:
        return cls(((core, count),), reg_files=reg_files, mems=mems)

    def total_core_count(self) -> int:
        return sum(count for _, count in self.core_counts)

    def total_pe_count(self) -> int:
        return sum(core.total_pe_count() * count for core, count in self.core_counts)

    def core_spec(self, local_core_id: int) -> Core:
        idx = _require_int(local_core_id, "local_core_id", minimum=0)
        total = self.total_core_count()
        if idx >= total:
            raise ValueError(f"local_core_id {idx} out of range [0, {total})")
        cursor = 0
        for core, count in self.core_counts:
            if idx < cursor + count:
                return core
            cursor += count
        raise AssertionError("unreachable")  # pragma: no cover

    def get_reg_file(self, space: MemorySpace) -> RegFile | None:
        for reg in self.reg_files:
            if reg.space is space:
                return reg
        for core, _ in self.core_counts:
            found = core.get_reg_file(space)
            if found is not None:
                return found
        return None

    def get_mem(self, space: MemorySpace) -> Mem | None:
        for mem in self.mems:
            if mem.space is space:
                return mem
        for core, _ in self.core_counts:
            found = core.get_mem(space)
            if found is not None:
                return found
        return None

    def get_storage(self, space: MemorySpace) -> Storage | None:
        return self.get_reg_file(space) or self.get_mem(space)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cores": [{"core": core.to_dict(), "count": count} for core, count in self.core_counts],
            "reg_files": [r.to_dict() for r in self.reg_files],
            "mems": [m.to_dict() for m in self.mems],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Die:
        return cls(
            core_counts=[(Core.from_dict(e["core"]), e["count"]) for e in data["cores"]],
            reg_files=[RegFile.from_dict(r) for r in data.get("reg_files", ())],
            mems=[Mem.from_dict(m) for m in data.get("mems", ())],
        )


@dataclass(frozen=True)
class UnitAccessRule:
    """Direct memory/register read and write rules for an execution unit."""

    unit: UnitKind
    read_spaces: tuple[MemorySpace, ...] = ()
    write_spaces: tuple[MemorySpace, ...] = ()
    writeback_via: tuple[tuple[MemorySpace, UnitKind], ...] = ()

    def __init__(
        self,
        unit: UnitKind,
        read_spaces: Iterable[MemorySpace] = (),
        write_spaces: Iterable[MemorySpace] = (),
        writeback_via: Mapping[MemorySpace, UnitKind] | Iterable[tuple[MemorySpace, UnitKind]] = (),
    ) -> None:
        if not isinstance(unit, UnitKind):
            raise TypeError(f"unit must be a UnitKind, got {type(unit).__name__}")
        reads = _normalize_unique_spaces(read_spaces, "read_spaces")
        writes = _normalize_unique_spaces(write_spaces, "write_spaces")
        wb_pairs = writeback_via.items() if isinstance(writeback_via, Mapping) else writeback_via
        wb_list: list[tuple[MemorySpace, UnitKind]] = []
        seen_wb: set[MemorySpace] = set()
        for entry in wb_pairs:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("writeback_via must contain (MemorySpace, UnitKind) pairs")
            space, mediator = entry
            if not isinstance(space, MemorySpace):
                raise TypeError(f"writeback_via space must be MemorySpace, got {space!r}")
            if not isinstance(mediator, UnitKind):
                raise TypeError(f"writeback_via unit must be UnitKind, got {mediator!r}")
            if space not in writes:
                raise ValueError(
                    f"{unit.value}: writeback_via space {space.value} must be in write_spaces"
                )
            if mediator is unit:
                raise ValueError(f"{unit.value}: writeback_via unit cannot be the unit itself")
            if space in seen_wb:
                raise ValueError(f"{unit.value}: duplicate writeback_via space {space.value}")
            seen_wb.add(space)
            wb_list.append((space, mediator))
        object.__setattr__(self, "unit", unit)
        object.__setattr__(self, "read_spaces", reads)
        object.__setattr__(self, "write_spaces", writes)
        object.__setattr__(self, "writeback_via", tuple(wb_list))

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit": self.unit.value,
            "read_spaces": [s.value for s in self.read_spaces],
            "write_spaces": [s.value for s in self.write_spaces],
            "writeback_via": {s.value: u.value for s, u in self.writeback_via},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UnitAccessRule:
        return cls(
            unit=UnitKind(data["unit"]),
            read_spaces=[MemorySpace(s) for s in data.get("read_spaces", ())],
            write_spaces=[MemorySpace(s) for s in data.get("write_spaces", ())],
            writeback_via={
                MemorySpace(k): UnitKind(v) for k, v in data.get("writeback_via", {}).items()
            },
        )


def _normalize_unique_spaces(
    spaces: Iterable[MemorySpace],
    name: str,
) -> tuple[MemorySpace, ...]:
    result: list[MemorySpace] = []
    seen: set[MemorySpace] = set()
    for space in spaces:
        if not isinstance(space, MemorySpace):
            raise TypeError(f"{name}: expected MemorySpace, got {type(space).__name__}")
        if space in seen:
            raise ValueError(f"{name}: duplicate memory space {space.value}")
        seen.add(space)
        result.append(space)
    return tuple(result)


@dataclass(frozen=True)
class SoC:
    """Immutable top-level SoC topology, memory graph, and unit access rules."""

    name: str
    die_counts: tuple[tuple[Die, int], ...]
    reg_files: tuple[RegFile, ...] = ()
    mems: tuple[Mem, ...] = ()
    mem_graph: tuple[tuple[MemorySpace, tuple[MemorySpace, ...]], ...] = ()
    unit_rules: tuple[UnitAccessRule, ...] = ()

    def __init__(
        self,
        name: str,
        die_counts: Mapping[Die, int] | Iterable[tuple[Die, int]],
        *,
        reg_files: Iterable[RegFile] = (),
        mems: Iterable[Mem] = (),
        mem_graph: (
            Mapping[MemorySpace, Iterable[MemorySpace]]
            | Iterable[tuple[MemorySpace, Iterable[MemorySpace]]]
        ) = (),
        unit_rules: Iterable[UnitAccessRule] = (),
    ) -> None:
        _require_nonempty_str(name, "SoC.name")
        normalized_dies = _normalize_counted_items(
            die_counts, Die, "SoC.die_counts", allow_repeated_keys=True
        )
        regs, memories = _normalize_storage(reg_files, mems, MemoryScope.SOC, "SoC")

        # Validate global MemorySpace kind & scope consistency across all hierarchy levels.
        space_meta: dict[MemorySpace, tuple[bool, MemoryScope]] = {}
        present_units: set[UnitKind] = set()

        def record_storage(storage: Storage) -> None:
            meta = (storage.is_register, storage.scope)
            prev = space_meta.get(storage.space)
            if prev is not None and prev != meta:
                raise ValueError(
                    f"SoC {name!r}: inconsistent definition for {storage.space.value} "
                    f"(register={prev[0]}, scope={prev[1].value}) vs "
                    f"(register={meta[0]}, scope={meta[1].value})"
                )
            space_meta[storage.space] = meta

        for s in (*regs, *memories):
            record_storage(s)
        for die, _ in normalized_dies:
            for s in (*die.reg_files, *die.mems):
                record_storage(s)
            for core, _ in die.core_counts:
                for s in (*core.reg_files, *core.mems):
                    record_storage(s)
                for pe, _ in core.pe_counts:
                    for unit, _ in pe.units:
                        present_units.add(unit)
                    for s in (*pe.reg_files, *pe.mems):
                        record_storage(s)

        # Normalize and validate mem_graph.
        graph_pairs = mem_graph.items() if isinstance(mem_graph, Mapping) else mem_graph
        normalized_graph: list[tuple[MemorySpace, tuple[MemorySpace, ...]]] = []
        seen_sources: set[MemorySpace] = set()
        for entry in graph_pairs:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("mem_graph must contain (source, neighbors) pairs")
            src, neighbors = entry
            if not isinstance(src, MemorySpace):
                raise TypeError(f"mem_graph source must be MemorySpace, got {type(src).__name__}")
            if src in seen_sources:
                raise ValueError(f"mem_graph: duplicate source {src.value}")
            if src not in space_meta:
                raise ValueError(f"mem_graph: source {src.value} is not present in SoC {name!r}")
            seen_sources.add(src)
            dsts = _normalize_unique_spaces(neighbors, f"mem_graph[{src.value}]")
            for dst in dsts:
                if dst not in space_meta:
                    raise ValueError(
                        f"mem_graph: destination {dst.value} is not present in SoC {name!r}"
                    )
            normalized_graph.append((src, dsts))

        # Normalize and validate unit_rules.
        rules_list: list[UnitAccessRule] = []
        seen_units: set[UnitKind] = set()
        for rule in unit_rules:
            if not isinstance(rule, UnitAccessRule):
                raise TypeError(f"expected UnitAccessRule, got {type(rule).__name__}")
            if rule.unit in seen_units:
                raise ValueError(f"unit_rules: duplicate rule for {rule.unit.value}")
            if rule.unit not in present_units:
                raise ValueError(
                    f"unit_rules: unit {rule.unit.value} is not present in SoC {name!r}"
                )
            for space in (*rule.read_spaces, *rule.write_spaces):
                if space not in space_meta:
                    raise ValueError(
                        f"unit_rules[{rule.unit.value}]: space {space.value} "
                        f"is not present in SoC {name!r}"
                    )
            for _, mediator in rule.writeback_via:
                if mediator not in present_units:
                    raise ValueError(
                        f"unit_rules[{rule.unit.value}]: writeback unit {mediator.value} "
                        f"is not present in SoC {name!r}"
                    )
            seen_units.add(rule.unit)
            rules_list.append(rule)

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "die_counts", normalized_dies)
        object.__setattr__(self, "reg_files", regs)
        object.__setattr__(self, "mems", memories)
        object.__setattr__(self, "mem_graph", tuple(normalized_graph))
        object.__setattr__(self, "unit_rules", tuple(rules_list))

    @classmethod
    def from_die(
        cls,
        die: Die,
        count: int,
        *,
        name: str,
        reg_files: Iterable[RegFile] = (),
        mems: Iterable[Mem] = (),
        mem_graph: (
            Mapping[MemorySpace, Iterable[MemorySpace]]
            | Iterable[tuple[MemorySpace, Iterable[MemorySpace]]]
        ) = (),
        unit_rules: Iterable[UnitAccessRule] = (),
    ) -> SoC:
        return cls(
            name=name,
            die_counts=((die, count),),
            reg_files=reg_files,
            mems=mems,
            mem_graph=mem_graph,
            unit_rules=unit_rules,
        )

    def _expanded_dies(self) -> tuple[Die, ...]:
        result: list[Die] = []
        for die, count in self.die_counts:
            result.extend([die] * count)
        return tuple(result)

    def total_die_count(self) -> int:
        return sum(count for _, count in self.die_counts)

    def total_core_count(self) -> int:
        return sum(die.total_core_count() * count for die, count in self.die_counts)

    def total_pe_count(self) -> int:
        return sum(die.total_pe_count() * count for die, count in self.die_counts)

    def die_spec(self, die_id: int) -> Die:
        idx = _require_int(die_id, "die_id", minimum=0)
        dies = self._expanded_dies()
        if idx >= len(dies):
            raise ValueError(f"die_id {idx} out of range [0, {len(dies)})")
        return dies[idx]

    def cores_in_die(self, die_id: int) -> range:
        idx = _require_int(die_id, "die_id", minimum=0)
        dies = self._expanded_dies()
        if idx >= len(dies):
            raise ValueError(f"die_id {idx} out of range [0, {len(dies)})")
        start = sum(d.total_core_count() for d in dies[:idx])
        return range(start, start + dies[idx].total_core_count())

    def validate_core_id(self, core_id: int) -> int:
        idx = _require_int(core_id, "core_id", minimum=0)
        total = self.total_core_count()
        if idx >= total:
            raise ValueError(f"core_id {idx} out of range [0, {total})")
        return idx

    def die_of_core(self, core_id: int) -> int:
        idx = self.validate_core_id(core_id)
        cursor = 0
        for die_id, die in enumerate(self._expanded_dies()):
            n = die.total_core_count()
            if idx < cursor + n:
                return die_id
            cursor += n
        raise AssertionError("unreachable")  # pragma: no cover

    def core_spec(self, core_id: int) -> Core:
        idx = self.validate_core_id(core_id)
        cursor = 0
        for die in self._expanded_dies():
            n = die.total_core_count()
            if idx < cursor + n:
                return die.core_spec(idx - cursor)
            cursor += n
        raise AssertionError("unreachable")  # pragma: no cover

    def validate_pe_id(self, pe_id: int, *, core_id: int | None = None) -> int:
        idx = _require_int(pe_id, "pe_id", minimum=0)
        if core_id is not None:
            return self.core_spec(core_id).validate_pe_id(idx)
        min_pes = min(
            core.total_pe_count()
            for die, _ in self.die_counts
            for core, _ in die.core_counts
        )
        if idx >= min_pes:
            raise ValueError(f"pe_id {idx} out of range [0, {min_pes})")
        return idx

    def get_reg_file(
        self,
        space: MemorySpace,
        *,
        core_id: int | None = None,
    ) -> RegFile | None:
        if not isinstance(space, MemorySpace):
            raise TypeError(f"expected MemorySpace, got {type(space).__name__}")
        if core_id is not None:
            core = self.core_spec(core_id)
            found = core.get_reg_file(space)
            if found is not None:
                return found
            die = self.die_spec(self.die_of_core(core_id))
            for reg in die.reg_files:
                if reg.space is space:
                    return reg
            for reg in self.reg_files:
                if reg.space is space:
                    return reg
            return None
        for reg in self.reg_files:
            if reg.space is space:
                return reg
        for die, _ in self.die_counts:
            found = die.get_reg_file(space)
            if found is not None:
                return found
        return None

    def get_mem(
        self,
        space: MemorySpace,
        *,
        core_id: int | None = None,
    ) -> Mem | None:
        if not isinstance(space, MemorySpace):
            raise TypeError(f"expected MemorySpace, got {type(space).__name__}")
        if core_id is not None:
            core = self.core_spec(core_id)
            found = core.get_mem(space)
            if found is not None:
                return found
            die = self.die_spec(self.die_of_core(core_id))
            for mem in die.mems:
                if mem.space is space:
                    return mem
            for mem in self.mems:
                if mem.space is space:
                    return mem
            return None
        for mem in self.mems:
            if mem.space is space:
                return mem
        for die, _ in self.die_counts:
            found = die.get_mem(space)
            if found is not None:
                return found
        return None

    def get_storage(
        self,
        space: MemorySpace,
        *,
        core_id: int | None = None,
    ) -> Storage | None:
        return self.get_reg_file(space, core_id=core_id) or self.get_mem(space, core_id=core_id)

    def validate_mem_span(
        self,
        space: MemorySpace,
        offset: int,
        nbytes: int,
        *,
        core_id: int | None = None,
        align: int | None = None,
        usable_only: bool = True,
    ) -> None:
        """Validate a byte span against a byte-addressable memory space.

        Rejects register-file spaces (CELL, SHARED) explicitly because they are
        not byte-addressable memories.
        """
        storage = self.get_storage(space, core_id=core_id)
        if storage is None:
            loc = f"Core {core_id}" if core_id is not None else f"SoC {self.name!r}"
            raise ValueError(f"memory space {space.value!r} is not present on {loc}")
        if isinstance(storage, RegFile):
            raise ValueError(
                f"{space.value!r} is a register file (not byte-addressable memory); "
                "byte-span addressing is invalid"
            )
        storage.validate_span(offset, nbytes, align=align, usable_only=usable_only)

    def total_storage_bytes(
        self,
        space: MemorySpace,
        *,
        usable_only: bool = False,
    ) -> int:
        """Aggregate total bytes for a storage space across the whole SoC, respecting scope."""
        if not isinstance(space, MemorySpace):
            raise TypeError(f"expected MemorySpace, got {type(space).__name__}")
        _require_bool(usable_only, "usable_only")

        def bytes_of(storage: Storage) -> int:
            if isinstance(storage, Mem) and usable_only:
                return storage.usable_bytes
            return storage.size_bytes

        total = 0
        for s in (*self.reg_files, *self.mems):
            if s.space is space:
                total += bytes_of(s)
        for die, die_count in self.die_counts:
            for s in (*die.reg_files, *die.mems):
                if s.space is space:
                    total += bytes_of(s) * die_count
            for core, core_count in die.core_counts:
                total_cores = die_count * core_count
                for s in (*core.reg_files, *core.mems):
                    if s.space is space:
                        total += bytes_of(s) * total_cores
                for pe, pe_count in core.pe_counts:
                    total_pes = total_cores * pe_count
                    for s in (*pe.reg_files, *pe.mems):
                        if s.space is space:
                            total += bytes_of(s) * total_pes
        return total

    @property
    def memory_graph(self) -> Mapping[MemorySpace, tuple[MemorySpace, ...]]:
        return MappingProxyType(dict(self.mem_graph))

    def has_direct_mem_path(self, src: MemorySpace, dst: MemorySpace) -> bool:
        if not isinstance(src, MemorySpace) or not isinstance(dst, MemorySpace):
            raise TypeError("src and dst must be MemorySpace")
        for node, neighbors in self.mem_graph:
            if node is src:
                return dst in neighbors
        return False

    def find_mem_path(self, src: MemorySpace, dst: MemorySpace) -> tuple[MemorySpace, ...]:
        """Find shortest path between two storage spaces via BFS, or () if unreachable."""
        if not isinstance(src, MemorySpace) or not isinstance(dst, MemorySpace):
            raise TypeError("src and dst must be MemorySpace")
        if self.get_storage(src) is None or self.get_storage(dst) is None:
            return ()
        if src is dst:
            return (src,)
        adjacency = dict(self.mem_graph)
        visited: set[MemorySpace] = {src}
        queue: deque[tuple[MemorySpace, ...]] = deque([(src,)])
        while queue:
            path = queue.popleft()
            for nxt in adjacency.get(path[-1], ()):
                if nxt is dst:
                    return (*path, nxt)
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((*path, nxt))
        return ()

    def _unit_rule(self, unit: UnitKind) -> UnitAccessRule | None:
        if not isinstance(unit, UnitKind):
            raise TypeError(f"expected UnitKind, got {type(unit).__name__}")
        for rule in self.unit_rules:
            if rule.unit is unit:
                return rule
        return None

    def can_unit_read(self, unit: UnitKind, space: MemorySpace) -> bool:
        if not isinstance(space, MemorySpace):
            raise TypeError(f"expected MemorySpace, got {type(space).__name__}")
        rule = self._unit_rule(unit)
        return rule is not None and space in rule.read_spaces

    def can_unit_write(self, unit: UnitKind, space: MemorySpace) -> bool:
        if not isinstance(space, MemorySpace):
            raise TypeError(f"expected MemorySpace, got {type(space).__name__}")
        rule = self._unit_rule(unit)
        return rule is not None and space in rule.write_spaces

    def writeback_via(self, unit: UnitKind, space: MemorySpace) -> UnitKind | None:
        if not isinstance(space, MemorySpace):
            raise TypeError(f"expected MemorySpace, got {type(space).__name__}")
        rule = self._unit_rule(unit)
        if rule is None:
            return None
        for target_space, mediator in rule.writeback_via:
            if target_space is space:
                return mediator
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dies": [{"die": die.to_dict(), "count": count} for die, count in self.die_counts],
            "reg_files": [r.to_dict() for r in self.reg_files],
            "mems": [m.to_dict() for m in self.mems],
            "mem_graph": [
                {"from": src.value, "to": [dst.value for dst in dsts]}
                for src, dsts in self.mem_graph
            ],
            "unit_rules": [rule.to_dict() for rule in self.unit_rules],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SoC:
        return cls(
            name=data["name"],
            die_counts=[(Die.from_dict(e["die"]), e["count"]) for e in data["dies"]],
            reg_files=[RegFile.from_dict(r) for r in data.get("reg_files", ())],
            mems=[Mem.from_dict(m) for m in data.get("mems", ())],
            mem_graph=[
                (MemorySpace(e["from"]), tuple(MemorySpace(d) for d in e["to"]))
                for e in data.get("mem_graph", ())
            ],
            unit_rules=[UnitAccessRule.from_dict(r) for r in data.get("unit_rules", ())],
        )
