"""Unit tests for wse.backend SoC hardware modeling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from wse import backend
from wse.backend import (
    DEFAULT_CALENDAR_SYNC_SRAM_BYTES,
    DEFAULT_CELL_BYTES,
    DEFAULT_CORE_COUNT,
    DEFAULT_DIE_COUNT,
    DEFAULT_GM_BYTES,
    DEFAULT_KERNEL_SYNC_SRAM_BYTES,
    DEFAULT_L1_BYTES,
    DEFAULT_L1_RESERVE_BYTES,
    DEFAULT_PES_PER_CORE,
    DEFAULT_SHARED_BYTES,
    DEFAULT_SRAM_ALIGNMENT,
    MAX_NOTIFY_COUNTERS_PER_CORE,
    PE,
    Backend,
    BackendCapability,
    BackendRegistry,
    Core,
    Die,
    LinxBackend,
    LinxMemorySpec,
    LinxSyncSpec,
    LinxTargetSpec,
    Mem,
    MemoryScope,
    MemorySpace,
    RegFile,
    SoC,
    UnitAccessRule,
    UnitKind,
    create_linx_soc,
    get_backend,
    get_backend_instance,
    get_built_in_backends,
    get_linx_target_spec,
    is_backend_configured,
    reset_backend_for_testing,
    set_backend,
    try_get_backend,
)


def test_default_linx_soc_topology_and_capacities() -> None:
    soc = create_linx_soc()
    assert soc.name == "linx_soc_144"
    assert soc.total_die_count() == DEFAULT_DIE_COUNT == 4
    assert soc.total_core_count() == DEFAULT_CORE_COUNT == 144
    assert soc.total_pe_count() == 144 * 4 == 576

    # Per-PE execution units match doc/linx-soc-architecture.html.
    pe = soc.core_spec(0).pe_spec(0)
    assert pe.unit_count(UnitKind.SCALAR) == 1
    assert pe.unit_count(UnitKind.CUBE) == 1
    assert pe.unit_count(UnitKind.FIXPIPE) == 1
    assert pe.unit_count(UnitKind.V_INT) == 1
    assert pe.unit_count(UnitKind.V_FMA) == 1
    assert pe.unit_count(UnitKind.V_LNEXP) == 1
    assert pe.vec_unit_count() == 3

    # Storage components and strict register-vs-memory separation.
    cell = soc.get_reg_file(MemorySpace.CELL)
    shared = soc.get_reg_file(MemorySpace.SHARED)
    l1 = soc.get_mem(MemorySpace.L1)
    gm = soc.get_mem(MemorySpace.GM)

    assert cell is not None and cell.size_bytes == DEFAULT_CELL_BYTES == 256 * 1024
    assert cell.scope is MemoryScope.PE
    assert cell.is_register and not cell.byte_addressable and not cell.slot_addressed

    assert shared is not None and shared.size_bytes == DEFAULT_SHARED_BYTES == 256 * 1024
    assert shared.scope is MemoryScope.CORE
    assert shared.is_register and not shared.byte_addressable and shared.slot_addressed

    assert l1 is not None and l1.size_bytes == DEFAULT_L1_BYTES == 100 * 1024 * 1024
    assert l1.reserved_bytes == DEFAULT_L1_RESERVE_BYTES == 256 * 1024
    assert l1.usable_bytes == 100 * 1024 * 1024 - 256 * 1024
    assert l1.alignment == DEFAULT_SRAM_ALIGNMENT == 128
    assert l1.scope is MemoryScope.CORE
    assert l1.dma_capable and l1.cross_core_dma and l1.host_accessible

    assert gm is not None and gm.size_bytes == DEFAULT_GM_BYTES == 64 * 1024 * 1024 * 1024
    assert gm.scope is MemoryScope.SOC
    assert gm.dma_capable and not gm.cross_core_dma and gm.host_accessible

    # Register files are NOT returned by get_mem; memories are NOT returned by get_reg_file.
    assert soc.get_mem(MemorySpace.CELL) is None
    assert soc.get_mem(MemorySpace.SHARED) is None
    assert soc.get_reg_file(MemorySpace.L1) is None
    assert soc.get_reg_file(MemorySpace.GM) is None

    # Scope-aware aggregate byte totals do not mis-multiply card totals.
    assert soc.total_storage_bytes(MemorySpace.CELL) == 576 * DEFAULT_CELL_BYTES
    assert soc.total_storage_bytes(MemorySpace.SHARED) == 144 * DEFAULT_SHARED_BYTES
    assert soc.total_storage_bytes(MemorySpace.L1) == 144 * DEFAULT_L1_BYTES
    assert soc.total_storage_bytes(MemorySpace.L1, usable_only=True) == 144 * (
        DEFAULT_L1_BYTES - DEFAULT_L1_RESERVE_BYTES
    )
    assert soc.total_storage_bytes(MemorySpace.GM) == DEFAULT_GM_BYTES


def test_memory_paths_and_unit_access_rules() -> None:
    soc = create_linx_soc()

    # Memory-to-memory direct paths match doc/linx-soc-architecture.html.
    assert soc.has_direct_mem_path(MemorySpace.L1, MemorySpace.CELL)
    assert soc.has_direct_mem_path(MemorySpace.L1, MemorySpace.SHARED)
    assert soc.has_direct_mem_path(MemorySpace.SHARED, MemorySpace.CELL)
    assert soc.has_direct_mem_path(MemorySpace.CELL, MemorySpace.SHARED)
    assert soc.has_direct_mem_path(MemorySpace.GM, MemorySpace.L1)
    assert not soc.has_direct_mem_path(MemorySpace.GM, MemorySpace.CELL)
    assert not soc.has_direct_mem_path(MemorySpace.GM, MemorySpace.SHARED)

    # Shortest paths via BFS.
    assert soc.find_mem_path(MemorySpace.L1, MemorySpace.L1) == (MemorySpace.L1,)
    assert soc.find_mem_path(MemorySpace.GM, MemorySpace.CELL) == (
        MemorySpace.GM,
        MemorySpace.L1,
        MemorySpace.CELL,
    )
    assert soc.find_mem_path(MemorySpace.GM, MemorySpace.SHARED) == (
        MemorySpace.GM,
        MemorySpace.L1,
        MemorySpace.SHARED,
    )
    assert soc.find_mem_path(MemorySpace.CELL, MemorySpace.GM) == (
        MemorySpace.CELL,
        MemorySpace.L1,
        MemorySpace.GM,
    )

    # Cube: reads CELL and SHARED, writes CELL via FIXPIPE, never directly touches L1.
    assert soc.can_unit_read(UnitKind.CUBE, MemorySpace.CELL)
    assert soc.can_unit_read(UnitKind.CUBE, MemorySpace.SHARED)
    assert not soc.can_unit_read(UnitKind.CUBE, MemorySpace.L1)
    assert soc.can_unit_write(UnitKind.CUBE, MemorySpace.CELL)
    assert not soc.can_unit_write(UnitKind.CUBE, MemorySpace.SHARED)
    assert not soc.can_unit_write(UnitKind.CUBE, MemorySpace.L1)
    assert soc.writeback_via(UnitKind.CUBE, MemorySpace.CELL) is UnitKind.FIXPIPE
    assert soc.writeback_via(UnitKind.CUBE, MemorySpace.SHARED) is None

    # All three Vec units only read/write CELL (must stage Shared/L1 through CELL).
    for vec in (UnitKind.V_INT, UnitKind.V_FMA, UnitKind.V_LNEXP):
        assert vec.is_vec
        assert soc.can_unit_read(vec, MemorySpace.CELL)
        assert soc.can_unit_write(vec, MemorySpace.CELL)
        assert not soc.can_unit_read(vec, MemorySpace.SHARED)
        assert not soc.can_unit_write(vec, MemorySpace.SHARED)
        assert not soc.can_unit_read(vec, MemorySpace.L1)
        assert not soc.can_unit_write(vec, MemorySpace.L1)
        assert soc.writeback_via(vec, MemorySpace.CELL) is None


def test_regfile_vs_mem_span_validation() -> None:
    soc = create_linx_soc()
    usable_l1 = DEFAULT_L1_BYTES - DEFAULT_L1_RESERVE_BYTES

    # Legal L1 spans.
    soc.validate_mem_span(MemorySpace.L1, 0, 4096, core_id=0)
    soc.validate_mem_span(MemorySpace.L1, 128, usable_l1 - 128, core_id=143)
    soc.validate_mem_span(MemorySpace.L1, 256, 512, align=256)
    soc.validate_mem_span(MemorySpace.L1, usable_l1, DEFAULT_L1_RESERVE_BYTES, usable_only=False)

    # Register files reject byte-span addressing explicitly.
    for reg_space in (MemorySpace.CELL, MemorySpace.SHARED):
        with pytest.raises(ValueError, match="register file"):
            soc.validate_mem_span(reg_space, 0, 64, core_id=0)

    # Alignment, bounds, and invalid arg checks on L1.
    with pytest.raises(ValueError, match="not aligned"):
        soc.validate_mem_span(MemorySpace.L1, 64, 128)
    with pytest.raises(ValueError, match="weaker than hardware alignment"):
        soc.validate_mem_span(MemorySpace.L1, 0, 128, align=64)
    with pytest.raises(ValueError, match="exceeds usable capacity"):
        soc.validate_mem_span(MemorySpace.L1, usable_l1, 128, usable_only=True)
    with pytest.raises(ValueError, match="exceeds physical capacity"):
        soc.validate_mem_span(MemorySpace.L1, DEFAULT_L1_BYTES, 128, usable_only=False)
    with pytest.raises(ValueError, match="out of range"):
        soc.validate_mem_span(MemorySpace.L1, 0, 128, core_id=144)


def test_die_core_mapping_including_uneven_dies() -> None:
    soc = create_linx_soc(cores_per_die=(30, 36, 36, 30))
    assert soc.total_die_count() == 4
    assert soc.total_core_count() == 132
    assert soc.cores_in_die(0) == range(0, 30)
    assert soc.cores_in_die(1) == range(30, 66)
    assert soc.cores_in_die(2) == range(66, 102)
    assert soc.cores_in_die(3) == range(102, 132)
    assert soc.die_of_core(0) == 0
    assert soc.die_of_core(29) == 0
    assert soc.die_of_core(30) == 1
    assert soc.die_of_core(131) == 3

    assert soc.validate_core_id(131) == 131
    assert soc.validate_pe_id(3, core_id=0) == 3
    assert soc.validate_pe_id(3) == 3
    with pytest.raises(ValueError, match="out of range"):
        soc.validate_core_id(132)
    with pytest.raises(ValueError, match="out of range"):
        soc.validate_pe_id(4, core_id=0)
    with pytest.raises(ValueError, match="out of range"):
        soc.cores_in_die(4)
    with pytest.raises(ValueError, match="does not match"):
        create_linx_soc(die_count=2, cores_per_die=(30, 30, 30, 30))


def test_strict_validation_errors() -> None:
    cell = RegFile(MemorySpace.CELL, DEFAULT_CELL_BYTES, MemoryScope.PE)
    shared = RegFile(MemorySpace.SHARED, DEFAULT_SHARED_BYTES, MemoryScope.CORE, True)
    l1 = Mem(MemorySpace.L1, DEFAULT_L1_BYTES, 128, MemoryScope.CORE, dma_capable=True)
    pe = PE({UnitKind.SCALAR: 1}, reg_files=(cell,))

    # Bool rejected where int expected.
    with pytest.raises(TypeError):
        RegFile(MemorySpace.CELL, True, MemoryScope.PE)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Mem(MemorySpace.L1, 1024, True, MemoryScope.CORE)  # type: ignore[arg-type]

    # Non-power-of-two alignment, reserve > size, cross_core_dma without dma_capable.
    with pytest.raises(ValueError, match="power of two"):
        Mem(MemorySpace.L1, 1024, 96, MemoryScope.CORE)
    with pytest.raises(ValueError, match="exceeds size_bytes"):
        Mem(MemorySpace.L1, 1024, 128, MemoryScope.CORE, reserved_bytes=2048)
    with pytest.raises(ValueError, match="cross_core_dma"):
        Mem(MemorySpace.L1, 1024, 128, MemoryScope.CORE, dma_capable=False, cross_core_dma=True)

    # Scope mismatch at PE and Core levels.
    with pytest.raises(ValueError, match="scope"):
        PE({UnitKind.SCALAR: 1}, reg_files=(shared,))
    with pytest.raises(ValueError, match="scope"):
        PE({UnitKind.SCALAR: 1}, mems=(l1,))
    with pytest.raises(ValueError, match="scope"):
        Core.from_pe(pe, 4, reg_files=(cell,))

    # Duplicate or conflicting memory spaces.
    with pytest.raises(ValueError, match="duplicate storage space"):
        PE({UnitKind.SCALAR: 1}, reg_files=(cell, cell))
    bad_core_cell = RegFile(MemorySpace.CELL, 1024, MemoryScope.CORE)
    with pytest.raises(ValueError, match="conflicting memory space"):
        Core.from_pe(pe, 4, reg_files=(bad_core_cell,))

    # Dangling memory space in mem_graph or missing unit in unit_rules.
    core = Core.from_pe(pe, 4, reg_files=(shared,), mems=(l1,))
    die = Die.from_core(core, 1)
    with pytest.raises(ValueError, match="not present"):
        SoC.from_die(
            die,
            1,
            name="bad_graph",
            mem_graph={MemorySpace.GM: (MemorySpace.L1,)},
        )
    with pytest.raises(ValueError, match="not present"):
        SoC.from_die(
            die,
            1,
            name="bad_unit",
            unit_rules=(UnitAccessRule(UnitKind.CUBE, read_spaces=(MemorySpace.CELL,)),),
        )


def test_immutability_hashability_and_json_round_trip() -> None:
    soc = create_linx_soc()
    # All hardware value objects are hashable and usable as dict keys.
    pe = soc.core_spec(0).pe_spec(0)
    core = soc.core_spec(0)
    die = soc.die_spec(0)
    table = {pe: "pe", core: "core", die: "die", soc: "soc"}
    assert table[soc] == "soc"

    # Round-trip through JSON dict.
    encoded = json.dumps(soc.to_dict())
    decoded = SoC.from_dict(json.loads(encoded))
    assert decoded == soc
    assert hash(decoded) == hash(soc)

    # Backend export_json writes valid JSON including target_spec.
    linx = LinxBackend.instance()
    with TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "linx_backend.json"
        linx.export_json(out_path)
        payload = json.loads(out_path.read_text())
        assert payload["type_name"] == "linx"
        assert payload["arch_family"] == "linx"
        assert SoC.from_dict(payload["soc"]) == linx.soc
        assert payload["target_spec"]["sync"]["notify_counters_per_core"] == 4096


def test_backend_extensions_capabilities_and_registry() -> None:
    reset_backend_for_testing()
    try:
        assert not is_backend_configured()
        assert try_get_backend() is None
        with pytest.raises(ValueError, match="not been configured"):
            get_backend()

        linx = get_backend_instance("linx")
        assert linx is LinxBackend.instance()
        assert get_backend_instance("wsesim") is linx
        assert linx in get_built_in_backends()
        # Aliases do not duplicate entries in get_built_in_backends().
        assert sum(1 for b in get_built_in_backends() if b is linx) == 1

        # Typed extensions and capabilities.
        spec = linx.get_extension(LinxTargetSpec)
        assert spec is not None
        assert linx.require_extension(LinxTargetSpec) is spec
        assert get_linx_target_spec(linx) is spec
        assert spec.default_sim_platform == "wsesim"
        assert spec.memory.sram_alignment == 128
        assert spec.sync.notify_counters_per_core == MAX_NOTIFY_COUNTERS_PER_CORE
        assert spec.sync.counters_for_core(0) == 4096
        assert linx.has_capability("linx.l1_cross_core_dma")
        assert linx.has_capability("linx.cube_fixpipe_writeback")
        assert not linx.has_capability("linx.nonexistent")

        @dataclass(frozen=True)
        class MissingExt:
            flag: bool = True

        assert linx.get_extension(MissingExt) is None
        with pytest.raises(ValueError, match="MissingExt"):
            linx.require_extension(MissingExt)

        # Single-component mem queries (PyPTO semantics).
        assert linx.get_mem_size(MemorySpace.CELL) == DEFAULT_CELL_BYTES
        assert linx.get_mem_size(MemorySpace.L1) == DEFAULT_L1_BYTES
        assert linx.get_usable_mem_size(MemorySpace.L1) == (
            DEFAULT_L1_BYTES - DEFAULT_L1_RESERVE_BYTES
        )
        assert linx.get_mem_alignment(MemorySpace.L1) == 128
        assert linx.get_mem_alignment(MemorySpace.CELL) == 0

        # BackendConfig idempotency and conflict rejection.
        set_backend("linx")
        assert is_backend_configured()
        assert get_backend() is linx
        assert get_linx_target_spec() is spec
        set_backend("wsesim")  # Same singleton via alias is idempotent.
        set_backend(linx)

        other = LinxBackend(create_linx_soc(name="other_linx"), type_name="other_linx")
        with pytest.raises(ValueError, match="already configured"):
            set_backend(other)

        # Registry rejects conflicting alias without partial mutation.
        reg = BackendRegistry.instance()
        with pytest.raises(ValueError, match="already registered"):
            reg.register_singleton("custom_new_name", other, aliases=("wsesim",))
        assert not reg.is_registered("custom_new_name")

        with pytest.raises(KeyError, match="unknown backend"):
            get_backend_instance("does_not_exist")
    finally:
        reset_backend_for_testing()


def test_from_simpler_config_variants_and_errors() -> None:
    default_cfg = {
        "hardware": {
            "core_count": 144,
            "pe_per_core": 4,
            "notify_counters_per_core": 4096,
            "sram_bytes_per_core": 104857600,
            "devices_per_gm_domain": 1,
            "global_memory_bytes": 68719476736,
            "kernel_sync_sram_bytes": 524288,
            "calendar_sync_sram_bytes": 524288,
        },
        "runtime": {"sram_reserve_bytes_per_core": 262144},
    }
    b_default = LinxBackend.from_simpler_config(default_cfg)
    assert b_default.total_die_count() == 4
    assert b_default.total_core_count() == 144
    assert b_default.total_pe_count() == 576
    assert b_default.get_mem_size(MemorySpace.L1) == 104857600
    assert b_default.get_usable_mem_size(MemorySpace.L1) == 104857600 - 262144
    spec = b_default.require_extension(LinxTargetSpec)
    assert spec.sync.kernel_sync_sram_bytes == DEFAULT_KERNEL_SYNC_SRAM_BYTES
    assert spec.sync.calendar_sync_sram_bytes == DEFAULT_CALENDAR_SYNC_SRAM_BYTES

    # Custom DSv4.1-style 120-core, 160 MiB L1, 2 MiB reserve, per-core counters, no GM.
    per_core_counters = [1024 if i < 60 else 2048 for i in range(120)]
    custom_cfg = {
        "hardware": {
            "core_count": 120,
            "pe_per_core": 4,
            "notify_counters_per_core": per_core_counters,
            "sram_bytes_per_core": 160 * 1024 * 1024,
            "devices_per_gm_domain": 1,
            "global_memory_bytes": 0,
        },
        "runtime": {"sram_reserve_bytes_per_core": 0},
    }
    with TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "custom_sim.json"
        cfg_path.write_text(json.dumps(custom_cfg))
        b_custom = LinxBackend.from_simpler_config(cfg_path, cores_per_die=(30, 30, 30, 30))

    assert b_custom.total_core_count() == 120
    assert b_custom.get_mem(MemorySpace.GM) is None
    assert not b_custom.has_capability("linx.global_memory_domain")
    assert b_custom.find_mem_path(MemorySpace.GM, MemorySpace.L1) == ()
    assert b_custom.get_usable_mem_size(MemorySpace.L1) == 160 * 1024 * 1024
    custom_spec = b_custom.require_extension(LinxTargetSpec)
    assert custom_spec.sync.counters_for_core(0) == 1024
    assert custom_spec.sync.counters_for_core(119) == 2048

    # Invalid configs are rejected cleanly.
    bad_counter_len = {
        "hardware": {"core_count": 4, "notify_counters_per_core": [10, 20]},
    }
    with pytest.raises(ValueError, match="must match SoC total_core_count"):
        LinxBackend.from_simpler_config(bad_counter_len)

    bad_counter_val = {
        "hardware": {"core_count": 4, "notify_counters_per_core": 4097},
    }
    with pytest.raises(ValueError, match="4096"):
        LinxBackend.from_simpler_config(bad_counter_val)

    bad_reserve = {
        "hardware": {"core_count": 4, "sram_bytes_per_core": 1024},
        "runtime": {"sram_reserve_bytes_per_core": 2048},
    }
    with pytest.raises(ValueError, match="exceeds size_bytes"):
        LinxBackend.from_simpler_config(bad_reserve)

    with pytest.raises(ValueError, match="does not match"):
        LinxBackend.from_simpler_config(default_cfg, cores_per_die=(30, 30, 30, 30))

    # Non-multiple of 4 cores falls back to 1 die cleanly unless die_count conflicts.
    odd_cfg = {"hardware": {"core_count": 6}}
    b_odd = LinxBackend.from_simpler_config(odd_cfg)
    assert b_odd.total_die_count() == 1
    assert b_odd.total_core_count() == 6
    with pytest.raises(ValueError, match="not divisible"):
        LinxBackend.from_simpler_config(odd_cfg, die_count=4)


def test_package_export_and_custom_backend_subclass() -> None:
    assert backend.LinxBackend is LinxBackend
    assert backend.DEFAULT_PES_PER_CORE == DEFAULT_PES_PER_CORE

    class MinimalBackend(Backend):
        @property
        def type_name(self) -> str:
            return "minimal"

        @property
        def arch_family(self) -> str:
            return "custom"

    b = MinimalBackend(
        create_linx_soc(name="mini", die_count=1, cores_per_die=2, global_memory_bytes=0),
        capabilities=(BackendCapability("custom.cap", "Minimal test capability"),),
    )
    assert b.target_name == "minimal"
    assert b.default_sim_platform == ""
    assert b.has_capability("custom.cap")
    assert get_linx_target_spec(b) is None
    assert LinxMemorySpec().sram_alignment == 128
    assert LinxSyncSpec().max_shard_phases == 64

    import wse

    with pytest.raises(AttributeError):
        _ = wse.definitely_missing_attr_xyz
