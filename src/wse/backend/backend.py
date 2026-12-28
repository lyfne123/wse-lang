"""PyPTO-inspired abstract Backend base class, capabilities, and typed extensions."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from .soc import Mem, MemorySpace, RegFile, SoC, Storage, UnitKind

T = TypeVar("T")


@dataclass(frozen=True)
class BackendCapability:
    """Read-only capability descriptor published by a backend."""

    id: str
    summary: str
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("BackendCapability.id must be a non-empty string")
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise ValueError("BackendCapability.summary must be a non-empty string")
        if not isinstance(self.note, str):
            raise TypeError("BackendCapability.note must be a string")

    def to_dict(self) -> dict[str, str]:
        return {"id": self.id, "summary": self.summary, "note": self.note}


class Backend(ABC):
    """Abstract hardware backend holding an immutable SoC and typed extensions."""

    def __init__(
        self,
        soc: SoC,
        *,
        capabilities: Iterable[BackendCapability] = (),
    ) -> None:
        if not isinstance(soc, SoC):
            raise TypeError(f"expected SoC, got {type(soc).__name__}")
        caps: list[BackendCapability] = []
        seen_ids: set[str] = set()
        for cap in capabilities:
            if not isinstance(cap, BackendCapability):
                raise TypeError(f"expected BackendCapability, got {type(cap).__name__}")
            if cap.id in seen_ids:
                raise ValueError(f"duplicate capability id {cap.id!r}")
            seen_ids.add(cap.id)
            caps.append(cap)
        self._soc = soc
        self._capabilities = tuple(caps)
        self._capability_ids = frozenset(seen_ids)
        self._extensions: dict[type[Any], Any] = {}

    @property
    def soc(self) -> SoC:
        return self._soc

    @property
    @abstractmethod
    def type_name(self) -> str:
        """Stable serialization identifier for this backend."""

    @property
    @abstractmethod
    def arch_family(self) -> str:
        """Architecture family shared by related backends (e.g. 'linx')."""

    @property
    def target_name(self) -> str:
        return self.type_name

    @property
    def default_sim_platform(self) -> str:
        return ""

    def _register_extension(self, ext: Any) -> None:
        if ext is None:
            raise ValueError("cannot register a None backend extension")
        key = type(ext)
        if key in self._extensions:
            raise ValueError(f"backend extension {key.__name__} is already registered")
        self._extensions[key] = ext

    def get_extension(self, ext_type: type[T]) -> T | None:
        if not isinstance(ext_type, type):
            raise TypeError(f"ext_type must be a class, got {type(ext_type).__name__}")
        return self._extensions.get(ext_type)

    def require_extension(self, ext_type: type[T]) -> T:
        ext = self.get_extension(ext_type)
        if ext is None:
            raise ValueError(
                f"Backend {self.type_name!r} (arch_family={self.arch_family!r}) "
                f"requires extension {ext_type.__name__}"
            )
        return ext

    def get_capabilities(self) -> tuple[BackendCapability, ...]:
        return self._capabilities

    def has_capability(self, capability_id: str) -> bool:
        return capability_id in self._capability_ids

    # ---- Hardware topology & memory queries (delegated to immutable SoC) ----

    def total_die_count(self) -> int:
        return self._soc.total_die_count()

    def total_core_count(self) -> int:
        return self._soc.total_core_count()

    def total_pe_count(self) -> int:
        return self._soc.total_pe_count()

    def find_mem_path(self, src: MemorySpace, dst: MemorySpace) -> tuple[MemorySpace, ...]:
        return self._soc.find_mem_path(src, dst)

    def has_direct_mem_path(self, src: MemorySpace, dst: MemorySpace) -> bool:
        return self._soc.has_direct_mem_path(src, dst)

    def get_storage(
        self,
        space: MemorySpace,
        *,
        core_id: int | None = None,
    ) -> Storage | None:
        return self._soc.get_storage(space, core_id=core_id)

    def get_reg_file(
        self,
        space: MemorySpace,
        *,
        core_id: int | None = None,
    ) -> RegFile | None:
        return self._soc.get_reg_file(space, core_id=core_id)

    def get_mem(
        self,
        space: MemorySpace,
        *,
        core_id: int | None = None,
    ) -> Mem | None:
        return self._soc.get_mem(space, core_id=core_id)

    def get_mem_size(self, space: MemorySpace, *, core_id: int | None = None) -> int:
        """Return single-component byte capacity for a space, or 0 if absent."""
        storage = self._soc.get_storage(space, core_id=core_id)
        return 0 if storage is None else storage.size_bytes

    def get_usable_mem_size(self, space: MemorySpace, *, core_id: int | None = None) -> int:
        """Return single-component usable byte capacity, or 0 if absent."""
        storage = self._soc.get_storage(space, core_id=core_id)
        if storage is None:
            return 0
        if isinstance(storage, Mem):
            return storage.usable_bytes
        return storage.size_bytes

    def get_mem_alignment(self, space: MemorySpace, *, core_id: int | None = None) -> int:
        """Return alignment in bytes for byte-addressable memory, or 0 for absent/register."""
        mem = self._soc.get_mem(space, core_id=core_id)
        return 0 if mem is None else mem.alignment

    def can_unit_read(self, unit: UnitKind, space: MemorySpace) -> bool:
        return self._soc.can_unit_read(unit, space)

    def can_unit_write(self, unit: UnitKind, space: MemorySpace) -> bool:
        return self._soc.can_unit_write(unit, space)

    def writeback_via(self, unit: UnitKind, space: MemorySpace) -> UnitKind | None:
        return self._soc.writeback_via(unit, space)

    def validate_core_id(self, core_id: int) -> int:
        return self._soc.validate_core_id(core_id)

    def validate_pe_id(self, pe_id: int, *, core_id: int | None = None) -> int:
        return self._soc.validate_pe_id(pe_id, core_id=core_id)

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
        self._soc.validate_mem_span(
            space,
            offset,
            nbytes,
            core_id=core_id,
            align=align,
            usable_only=usable_only,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type_name": self.type_name,
            "arch_family": self.arch_family,
            "target_name": self.target_name,
            "default_sim_platform": self.default_sim_platform,
            "soc": self._soc.to_dict(),
            "capabilities": [cap.to_dict() for cap in self._capabilities],
        }

    def export_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
