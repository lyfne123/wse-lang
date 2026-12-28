"""Native WSE graph programming with simpler."""

from . import backend

_SIMPLER_IMPORT_ERROR: ModuleNotFoundError | None = None

try:
    from .assemble import CompiledProgram, Program
    from .frontend import (
        Orchestration,
        WseCompileError,
        array,
        as_inout,
        as_input,
        as_output,
        available_cores,
        define_group,
        device_id,
        dummy_task,
        global_tensor,
        graph_config,
        group_members,
        helper,
        kernel_sync_addr,
        last_task,
        launch,
        manual_dep,
        no_dep,
        orchestration,
        placement,
        predicate,
        report_fatal,
        spmd,
        subgraph,
        submit_graph,
        task_array,
        task_list,
    )
    from .frontend.kernel import ExternKernel, KernelSpec, extern_kernel, kernel
    from .layout import SramBuffer, SramField, SramInstance, SramSlice, SramStruct, field
    from .session import DeviceSession
    from .types import (
        AnyTensor,
        DType,
        In,
        InOut,
        Out,
        Param,
        Scalar,
        ScalarArray,
        SramArray,
        SramIn,
        SramInOut,
        SramOut,
        TensorArg,
        TensorArray,
        TensorList,
        VarArgs,
        any_dtype,
        bf16,
        f16,
        f32,
        i32,
        i64,
        u8,
        u32,
        u64,
    )
    from .types import (
        bool_ as bool,
    )
except ModuleNotFoundError as exc:
    if exc.name != "simpler" and not (exc.name or "").startswith("simpler."):
        raise
    _SIMPLER_IMPORT_ERROR = exc

__all__ = [
    "backend",
    "subgraph",
    "graph_config",
    "helper",
    "launch",
    "last_task",
    "define_group",
    "group_members",
    "no_dep",
    "manual_dep",
    "as_input",
    "as_output",
    "as_inout",
    "task_list",
    "task_array",
    "array",
    "placement",
    "predicate",
    "dummy_task",
    "device_id",
    "available_cores",
    "global_tensor",
    "kernel_sync_addr",
    "report_fatal",
    "submit_graph",
    "AnyTensor",
    "TensorArg",
    "ScalarArray",
    "Param",
    "any_dtype",
    "bool",
    "extern_kernel",
    "ExternKernel",
    "CompiledProgram",
    "Program",
    "KernelSpec",
    "kernel",
    "SramBuffer",
    "SramField",
    "SramInstance",
    "SramSlice",
    "SramStruct",
    "field",
    "Orchestration",
    "WseCompileError",
    "orchestration",
    "spmd",
    "DeviceSession",
    "DType",
    "In",
    "Out",
    "InOut",
    "Scalar",
    "SramIn",
    "SramOut",
    "SramInOut",
    "SramArray",
    "TensorArray",
    "TensorList",
    "VarArgs",
    "f32",
    "bf16",
    "f16",
    "u8",
    "i32",
    "i64",
    "u32",
    "u64",
]


def __getattr__(name: str):
    if _SIMPLER_IMPORT_ERROR is not None and name in __all__:
        raise ModuleNotFoundError(
            f"wse.{name} requires the 'simpler' package to be installed"
        ) from _SIMPLER_IMPORT_ERROR
    raise AttributeError(f"module 'wse' has no attribute {name!r}")
