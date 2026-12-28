"""Capture Python source and describe operations evaluated by the interpreter."""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass

from ..types import DType, bool_, f32, i64, identifier, parameters


class WseCompileError(ValueError):
    """Source-located orchestration diagnostic."""


def parse(fn):
    lines, start = inspect.getsourcelines(fn)
    node = ast.parse(textwrap.dedent("".join(lines))).body[0]
    if not isinstance(node, ast.FunctionDef):
        raise WseCompileError(f"line {start}: expected a synchronous function")
    return node, start


@dataclass(eq=False)
class Orchestration:
    fn: Callable
    params: dict
    tree: ast.FunctionDef
    start: int
    graph: bool
    config: tuple | None

    @property
    def arrays(self):
        return [n for n, p in self.params.items() if p.max_count]

    def arrays_of(self, scalar):
        return [n for n in self.arrays if self.params[n].scalar == scalar]

    def lower(self, extra_kernels=()):
        from .interpreter import lower

        return lower(self, extra_kernels)

    def emit_cpp(self):
        return self.lower().source


def _capture(fn, localns, graph):
    tree, start = parse(fn)
    params = parameters(fn, localns, kernel=False)
    annotations = inspect.get_annotations(fn, locals=localns, eval_str=True)
    configs = [(n, annotations[n]) for n in inspect.signature(fn).parameters if n not in params]
    if configs and (not graph or len(configs) != 1 or configs[0][0] != tree.args.args[-1].arg):
        raise TypeError("only a subgraph's final parameter can be a graph_config")
    if graph:
        identifier(fn.__name__)
    return Orchestration(fn, params, tree, start, graph, configs[0] if configs else None)


def orchestration(fn):
    return _capture(fn, sys._getframe(1).f_locals, False)


def subgraph(fn):
    return _capture(fn, sys._getframe(1).f_locals, True)


def graph_config(cls):
    identifier(cls.__name__)
    fields = {}
    for name, typ in inspect.get_annotations(
        cls, locals=sys._getframe(1).f_locals, eval_str=True
    ).items():
        dtype = {bool: bool_, int: i64, float: f32}.get(typ, typ)
        if not isinstance(dtype, DType):
            raise TypeError("graph_config fields must be scalar types")
        fields[identifier(name)] = dtype
    cls.__wse_config__ = fields
    return dataclass(cls)


def helper(fn):
    fn.__wse_helper__ = True
    return fn


@dataclass(frozen=True)
class Intrinsic:
    name: str

    def __call__(self, *args, **kwargs):
        raise RuntimeError(f"{self.name} requires an orchestration context")


spmd = Intrinsic("spmd")
launch = Intrinsic("launch")
last_task = Intrinsic("last_task")
define_group = Intrinsic("define_group")
group_members = Intrinsic("group_members")
no_dep = Intrinsic("no_dep")
manual_dep = Intrinsic("manual_dep")
as_input = Intrinsic("as_input")
as_inout = Intrinsic("as_inout")
as_output = Intrinsic("as_output")
task_list = Intrinsic("task_list")
task_array = Intrinsic("task_array")
array = Intrinsic("array")
placement = Intrinsic("placement")
predicate = Intrinsic("predicate")
dummy_task = Intrinsic("dummy_task")
device_id = Intrinsic("device_id")
available_cores = Intrinsic("available_cores")
global_tensor = Intrinsic("global_tensor")
kernel_sync_addr = Intrinsic("kernel_sync_addr")
report_fatal = Intrinsic("report_fatal")
submit_graph = Intrinsic("submit_graph")
