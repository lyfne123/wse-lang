"""Direct C++17 rendering of a frontend OrchModule."""

import json
import math
from contextlib import contextmanager

from simpler.task_interface import ArgDirection as D

from ..frontend import WseCompileError, ir
from ..frontend.arguments import kind
from ..types import DType, Param, bf16, f16, u64
from .prelude import _BFLOAT, _COMPARE, _DIVISION, _HALF, _PREAMBLE

METHOD = {D.IN: "add_input", D.OUT: "add_output", D.INOUT: "add_inout", "no_dep": "add_no_dep"}
PRED = {"==": "EQ", "!=": "NE", ">": "GT", "<": "LT", ">=": "GE", "<=": "LE"}


def cpp(t):
    if isinstance(t, DType):
        return "float" if t is bf16 else "wse_half" if t is f16 else t.cpp
    if isinstance(t, Param):
        return "simpler::hbg::Tensor"
    if isinstance(t, type):
        return t.__name__
    return {
        "member": "wse::GroupMember",
        "placement": "WseBlockPlacement",
        "task": "TaskId",
        "result": "GraphSubmitResult",
        "predicate": "CoreTaskPredicate",
    }[t]


def scalar_read(dtype, offset):
    if dtype is bf16:
        return f"wse_from_bf16(wse_args.scalar<uint16_t>({offset}))"
    return f"wse_args.scalar<{cpp(dtype)}>({offset})"


def emit_cpp(module, lengths=None):
    emitter = Emitter(module, lengths or {})
    return emitter.render()


class Emitter:
    def __init__(self, module, lengths):
        self.module = module
        self.lengths = lengths
        self.lines = []
        self.prelude = {}
        self.depth = 0
        self.index = None
        self.offsets = {}
        self.exits = set()

    def line(self, s):
        self.lines.append("    " * self.depth + s)

    @contextmanager
    def scope(self, header=""):
        self.line(header + "{")
        self.depth += 1
        yield
        self.depth -= 1
        self.line("}")

    def fatal(self, message):
        self.line(f'rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "%s", {json.dumps(message)});')
        self.line("return;")

    def guard(self, invalid, message):
        with self.scope(f"if ({invalid}) "):
            self.fatal(message)

    def config(self, cls):
        name = cls.__name__
        fields = cls.__wse_config__
        with self.scope(f"struct {name} : simpler::hbg::ConfigBase "):
            for n, t in fields.items():
                self.require_type(t)
                self.line(f"{cpp(t)} {n};")
            params = ", ".join(f"{cpp(t)} wse_{n}" for n, t in fields.items())
            init = ", ".join(f"{n}(wse_{n})" for n in fields)
            if init:
                self.line(f"{name}({params}) : {init} {{}}")
            h = f"simpler::hbg::config_hash({', '.join(fields)})" if fields else "0"
            self.line(f"uint64_t hash() const {{ return {h}; }}")
            eq = " && ".join(f"{n} == other.{n}" for n in fields) or "true"
            self.line(f"bool operator==(const {name} &other) const {{ return {eq}; }}")
        self.lines[-1] += ";"

    def render(self):
        graphs = list(self.module.graphs.values())
        for cls in dict.fromkeys(g.spec.config[1] for g in graphs if g.spec.config):
            self.config(cls)
        for g in reversed(graphs):
            self.function(g)
        entry = self.module.entry
        spec = entry.spec
        expected = []
        for scalar in (False, True):
            fixed = sum(p.scalar == scalar for p in spec.params.values())
            if spec.arrays_of(scalar):
                expected.append("wse_args.scalar_count()" if scalar else "wse_args.tensor_count()")
            elif fixed:
                expected.append(str(fixed))
        if not spec.arrays:
            expected = [str(len(spec.params))]
        elif not spec.arrays_of(True) and len(spec.arrays_of(False)) > 1:
            expected.append(str(len(spec.arrays_of(False)) - 1))
        args = "const ChipTaskArgs &" + ("wse_args" if spec.arrays else "")
        with self.scope(f'extern "C" OrchestrationConfig aicpu_orchestration_config({args}) '):
            self.line("OrchestrationConfig config{};")
            self.line(f"config.expected_arg_count = {' + '.join(expected) or '0'};")
            self.line("return config;")
        self.function(entry)
        return "\n".join([_PREAMBLE, *self.prelude, *self.lines]) + "\n"

    def function(self, fn):
        spec = fn.spec
        header = 'extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &wse_args'
        if spec.graph:
            header = f"static void {spec.fn.__name__}(const GraphTaskArgs &wse_args"
            if spec.config:
                name, cls = spec.config
                header += f", const {cls.__name__} &{name}"
        with self.scope(header + ") "):
            self.line("(void)wse_args;")
            for scalar in (False, True):
                arrays = spec.arrays_of(scalar)
                fixed = sum(p.scalar == scalar and not p.max_count for p in spec.params.values())
                count = "wse_args.scalar_count()" if scalar else "wse_args.tensor_count()"
                for name in arrays:
                    maximum = spec.params[name].max_count
                    if name == arrays[-1]:
                        size = f"{count} - {fixed}" + "".join(
                            f" - wse_len_{n}" for n in arrays[:-1]
                        )
                    elif scalar:
                        size = self.lengths.get(name, maximum)
                    else:
                        tail = len(spec.arrays_of(False)) - 1 - arrays.index(name)
                        size = f"wse_args.scalar<uint32_t>(wse_args.scalar_count() - {tail})"
                    if scalar and name == arrays[-1] and len(spec.arrays_of(False)) > 1:
                        size += f" - {max(0, len(spec.arrays_of(False)) - 1)}"
                    self.line(f"const uint32_t wse_len_{name} = {size};")
                    self.guard(
                        f"!wse_len_{name} || wse_len_{name} > {maximum}",
                        f"invalid length of {name}",
                    )
                offset, extra = 0, ""
                for name, p in spec.params.items():
                    if p.scalar != scalar:
                        continue
                    self.require_type(p.dtype)
                    pos = f"{offset}{extra}"
                    self.offsets[name] = pos
                    if p.max_count:
                        extra += f" + wse_len_{name}"
                        continue
                    offset += 1
                    if not scalar:
                        self.line(
                            f"[[maybe_unused]] const auto &{name} = wse_args.tensor({pos}).ref();"
                        )
                    elif not spec.graph:
                        typ = "int64_t" if not p.dtype.floating and p.dtype.nbytes < 8 else "auto"
                        self.line(f"[[maybe_unused]] {typ} {name} = {scalar_read(p.dtype, pos)};")
            self.statements(fn.body)

    def require_type(self, dtype):
        if dtype is f16:
            self.prelude[_HALF] = None
        elif dtype is bf16:
            self.prelude[_BFLOAT] = None

    def value(self, x):
        if isinstance(x, bool):
            return str(x).lower()
        if isinstance(x, int):
            if not -(2**63) <= x < 2**64:
                raise WseCompileError("integer outside native scalar range")
            if x == -(2**63):
                return "INT64_MIN"
            return str(x) + ("ULL" if x >= 2**63 else "")
        if isinstance(x, float) and math.isfinite(x):
            return f"{x!r}f"
        if not isinstance(x, ir.Expr):
            raise WseCompileError(f"expected native expression, got {x!r}")
        op, a = x.op, x.args
        v = self.value
        if op == "var":
            return a[0]
        if op == "inherited":
            return f"wse_args.scalar({self.offsets[a[0]]})"
        if op == "field":
            return f"{v(a[0])}.{a[1]}"
        if op == "cast":
            self.require_type(x.type)
            return f"static_cast<{cpp(x.type)}>({v(a[0])})"
        if op == "config":
            return f"{cpp(x.type)}({', '.join(map(v, a))})"
        if op == "table":
            return f"std::array<{cpp(x.type[1])}, {len(a)}>{{{', '.join(map(v, a))}}}"
        if op == "length":
            if a[0].op == "parameter":
                return f"wse_len_{a[0].args[0]}"
            return f"static_cast<int64_t>({v(a[0])}.size())"
        if op == "index":
            base, idx = a
            if base.op == "parameter":
                offset = f"{self.offsets[base.args[0]]} + {v(idx)}"
                return (
                    scalar_read(x.type, offset)
                    if base.type.scalar
                    else f"wse_args.tensor({offset}).ref()"
                )
            return f"{v(base)}[{v(idx)}]"
        if op == "device_id":
            return "rt_wse_device_id()"
        if op == "available_cores":
            return "rt_available_core_count()"
        if op == "kernel_sync_addr":
            return f"rt_wse_kernel_sync_address({', '.join(map(v, a))})"
        if op == "manual_dep":
            return v(a[0])
        if op == "slice":
            return f"{v(a[0])}.slice({', '.join(map(v, a[1:]))})"
        if op == "view":
            params = [
                f"std::array<uint32_t, {len(seq)}>{self.vector(seq)}.data()" for seq in a[1:3]
            ]
            params.extend(map(v, a[3:]))
            return f"{v(a[0])}.view({', '.join(params)})"
        if op == "global_tensor":
            domain, offset, shape, ref, dims = a
            ptr = (
                f"{v(ref)}.shapes"
                if ref is not None
                else f"std::array<uint32_t, {dims}>{self.vector(shape)}.data()"
            )
            return f"rt_global_tensor({v(domain)}, {v(offset)}, {ptr}, {dims}, DataType::{x.type.dtype.data_type.name})"
        if op == "select":
            return f"({v(a[0])} ? {v(a[1])} : {v(a[2])})"
        if op in ("//", "%"):
            if x.type is u64:
                return f"({v(a[0])} {'/' if op == '//' else '%'} {v(a[1])})"
            self.prelude[_DIVISION] = None
            return f"wse_divmod({v(a[0])}, {v(a[1])}, {v(op == '%')})"
        if op == "<<":
            return f"(static_cast<uint64_t>({v(a[0])}) << {v(a[1])})"
        if op == "/":
            return f"(static_cast<float>({v(a[0])}) / {v(a[1])})"
        if op in ("<", ">", "<=", ">=", "==", "!="):
            left, right = map(kind, a)
            if (
                u64 in (left, right)
                and left != right
                and all(isinstance(t, DType) and not t.floating for t in (left, right))
            ):
                self.prelude[_COMPARE] = None
                if right is u64:
                    return f"(wse_compare({v(a[0])}, {v(a[1])}) {op} 0)"
                return f"(0 {op} wse_compare({v(a[1])}, {v(a[0])}))"
        if len(a) == 1:
            if op in ("&&", "||"):
                return v(a[0])
            return f"({op}{v(a[0])})"
        return "(" + f" {op} ".join(map(v, a)) + ")"

    def vector(self, values):
        if isinstance(values, ir.Expr):
            return self.value(values)
        return "{" + ", ".join(f"static_cast<uint32_t>({self.value(x)})" for x in values) + "}"

    def member(self, coords):
        if isinstance(coords, ir.Expr):
            return self.value(coords)
        if len(coords) == 2:
            coords = [ir.Expr("device_id", (), None), *coords]
        if len(coords) != 3:
            raise WseCompileError("expected (core, pe) or (device, core, pe)")
        return self.vector(coords)

    def assign(self, s):
        v = self.value
        name, x = v(s.target), s.value
        if not s.declare:
            self.line(f"{name} = {v(x)};")
            return
        if x is None:
            self.line(f"[[maybe_unused]] {cpp(s.target.type)} {name}{{}};")
        elif isinstance(x, ir.Expr) and x.op == "container":
            size, init = x.args
            form, element, _ = x.type
            self.require_type(element)
            if form == "array":
                self.line(f"std::array<{cpp(element)}, {size}> {name}{{}};")
                if init != 0:
                    self.line(f"{name}.fill({v(init)});")
            else:
                args = ""
                if size is not None:
                    args = f"({v(size)})" if element == "task" else f"({v(size)}, {v(init)})"
                self.line(f"std::vector<{cpp(element)}> {name}{args};")
        elif isinstance(x, ir.Expr) and x.op == "retain":
            view = x.args[0]
            self.line(f"auto &{name} = wse_views.emplace_back({v(view)});")
            if view.op == "manual_dep":
                self.line(f"{name}.manual_dep = true;")
        elif isinstance(x, ir.Expr) and x.op == "manual_dep":
            self.line(f"auto {name} = {v(x.args[0])};")
            self.line(f"{name}.manual_dep = true;")
        elif isinstance(x, ir.Expr) and x.op == "predicate":
            tensor, op, target, indices, dims = x.args
            self.line(f"CoreTaskPredicate {name}{{}};")
            self.line(f"{name}.operand.tensor = &{v(tensor)};")
            self.line(f"{name}.operand.ndims = {dims};")
            for i, index in enumerate(indices):
                self.line(f"{name}.operand.indices[{i}] = {v(index)};")
            self.line(f"{name}.op = PredicateOp::{PRED[op]};")
            self.line(f"{name}.target = {v(target)};")
        else:
            typ = "int64_t" if type(x) is int and x < 2**63 else "auto"
            self.line(f"[[maybe_unused]] {typ} {name} = {v(x)};")

    def statements(self, body):
        v = self.value
        for s in body:
            if isinstance(s, ir.Assign):
                self.assign(s)
            elif isinstance(s, ir.If):
                with self.scope(f"if ({v(s.condition)}) "):
                    self.statements(s.body)
                if s.otherwise:
                    with self.scope("else "):
                        self.statements(s.otherwise)
            elif isinstance(s, ir.Loop):
                start, stop, step = map(v, s.bounds)
                i = v(s.index)
                with self.scope():
                    self.line(
                        f"const int64_t wse_start = {start}, wse_stop = {stop}, wse_step = {step};"
                    )
                    self.guard("!wse_step", "zero range step")
                    cond = f"wse_step > 0 ? {i} < wse_stop : {i} > wse_stop"
                    with self.scope(f"for (int64_t {i} = wse_start; {cond}; {i} += wse_step) "):
                        self.statements(s.body)
            elif isinstance(s, ir.Inline):
                if s.result is not None:
                    self.assign(ir.Assign(s.result, None, True))
                with self.scope():
                    self.statements(s.body)
                if s.label in self.exits:
                    self.line(f"{s.label}: ;")
            elif isinstance(s, ir.Action):
                self.action(s.op, s.args)
            elif isinstance(s, ir.Launch):
                self.launch(s)
            elif isinstance(s, ir.Block):
                self.block(s)
            elif isinstance(s, ir.GraphCall):
                self.graph(s)
            else:
                raise TypeError(s)

    def action(self, op, a):
        v = self.value
        if op in ("break", "continue", "return"):
            self.line(op + ";")
        elif op == "exit":
            label, result, value = a
            if value is not None:
                self.line(f"{v(result)} = {v(value)};")
            self.exits.add(label)
            self.line(f"goto {label};")
        elif op == "rank":
            self.guard(f"{v(a[0])}.ndims != {a[1]}", "tensor view rank mismatch")
        elif op == "bounds":
            name = a[0].args[0]
            self.guard(
                f"static_cast<uint64_t>({v(a[1])}) >= wse_len_{name}", f"{name} index out of bounds"
            )
        elif op == "report_fatal":
            self.fatal(a[0])
        elif op == "define_group":
            members = a[1]
            items = (
                v(members)
                if isinstance(members, ir.Expr)
                else "{" + ", ".join(map(self.member, members)) + "}"
            )
            self.line(f"rt_define_wse_group({v(a[0])}, {items});")
        elif op == "dummy_task":
            self.assign(ir.Assign(a[0], None, True))
            with self.scope():
                self.line("CoreTaskArgs wse_task;")
                self.dependencies(a[1], "wse_task")
                self.line(f"{v(a[0])} = rt_submit_dummy_task(wse_task).task_id();")
        elif op == "set_threads":
            self.line(f"wse_launch.thread_num = {v(a[1])};")
        elif op == "set_sync_start":
            self.line(f"wse_inv.launch_spec.set_require_sync_start({v(a[1])});")
        elif op == "add_group_id":
            self.line(f"wse_launch.group_ids.push_back({v(a[1])});")
        else:
            obj = v(a[0])
            if op == "add":
                self.place(obj, a[1], a[2])
            elif op == "append":
                arg = self.member(a[1]) if a[0].type[1] == "member" else v(a[1])
                self.line(f"{obj}.push_back({arg});")
            elif op == "set":
                self.line(f"{obj}[{v(a[1])}] = {self.member(a[2])};")
            elif op == "swap":
                self.line(f"std::swap({obj}[{v(a[1])}], {obj}[{v(a[2])}]);")
            elif op == "duplicate_last":
                self.line(f"{obj}.push_back({obj}.back());")
            elif op == "clear":
                self.line(f"{obj}.clear();")
            else:
                raise ValueError(op)

    def arguments(self, obj, slots):
        for direction, x, dtype in slots:
            if isinstance(x, ir.Expr) and x.op == "parameter":
                name = x.args[0]
                with self.scope(f"for (uint32_t wse_i = 0; wse_i < wse_len_{name}; ++wse_i) "):
                    index = ir.Expr("var", ("wse_i",), None)
                    item = ir.Expr("index", (x, index), x.type.dtype)
                    self.arguments(obj, [(direction, item, dtype)])
                continue
            value = self.value(x)
            if direction == D.SCALAR:
                self.require_type(dtype)
                if not isinstance(x, ir.Expr) or x.op != "inherited":
                    if dtype is bf16:
                        value = f"wse_to_bf16({value})"
                    else:
                        value = f"static_cast<{cpp(dtype)}>({value})"
                        if dtype.floating:
                            value = f"wse_pack({value})"
                self.line(f"{obj}.add_scalar({value});")
            elif isinstance(direction, tuple):
                cond, left, right = direction
                with self.scope(f"if ({self.value(cond)}) "):
                    self.line(f"{obj}.{METHOD[left]}({value});")
                with self.scope("else "):
                    self.line(f"{obj}.{METHOD[right]}({value});")
            else:
                self.line(f"{obj}.{METHOD[direction]}({value});")

    def graph(self, s):
        v = self.value
        if s.result is not None:
            self.assign(ir.Assign(s.result, None, True))
        with self.scope():
            self.line("GraphTaskArgs wse_graph;")
            self.arguments("wse_graph", s.arguments)
            name = s.graph.fn.__name__
            args = "wse_graph" + (f", {v(s.config)}" if s.config is not None else "")
            if s.result is None:
                self.line(f"{name}({args});")
            else:
                opts = f"simpler::hbg::GraphSubmitOptions{{static_cast<uint64_t>({v(s.flags)})}}"
                self.line(f"{v(s.result)} = rt_submit_graph(&{name}, {args}, {opts});")

    def dependencies(self, deps, task):
        if deps is None:
            return
        if isinstance(deps, ir.Expr):
            name = self.value(deps)
        elif deps:
            name = "wse_deps"
            self.line(
                f"const std::array<TaskId, {len(deps)}> {name}{{{', '.join(map(self.value, deps))}}};"
            )
        else:
            return
        with self.scope(f"if (!{name}.empty()) "):
            self.line(f"{task}.set_dependencies({name}.data(), {name}.size());")

    def place(self, obj, core, pes=None):
        args = self.value(core)
        if pes is not None:
            if isinstance(pes, ir.Expr):
                ids = self.value(pes)
                args += f", std::vector<uint32_t>({ids}.begin(), {ids}.end())"
            else:
                args += ", std::vector<uint32_t>" + self.vector(pes)
        self.line(f"{obj}.emplace_back({args});")

    def block(self, s):
        with self.scope():
            self.place("wse_launch.placement", **s.options)
            if self.index is None:
                self.line("auto &wse_task = wse_blocks.emplace_back();")
                ptr = "&wse_task"
            else:
                ptr = f"&wse_blocks[{self.index}]"
                self.line(f"auto &wse_task = wse_blocks[{self.index}];")
            self.arguments("wse_task", s.arguments)
            self.line(f"wse_launch.block_args.push_back({ptr});")

    def launch(self, s):
        v = self.value
        opts = s.options
        task = "wse_task" if s.arguments is not None else "wse_inv"
        self.assign(ir.Assign(s.result, None, True))
        with self.scope():
            self.line(f"CoreTaskArgs {task};")
            self.line("WseLaunchSpec wse_launch;")
            if s.retain_views:
                self.line("std::deque<simpler::hbg::Tensor> wse_views;")
            threads = opts.get("threads")
            placement = opts.get("placement")
            if threads is None:
                pes = opts.get("pes")
                if (
                    isinstance(placement, (list, tuple))
                    and placement
                    and isinstance(placement[0], tuple)
                ):
                    pes = placement[0][1]
                if pes is not None:
                    threads = (
                        ir.Expr("length", (pes,), None) if isinstance(pes, ir.Expr) else len(pes)
                    )
            if threads is not None:
                self.line(f"wse_launch.thread_num = {v(threads)};")
            groups = opts.get("group_ids")
            if isinstance(groups, ir.Expr) and groups.op == "range":
                if len(groups.args) != 1:
                    raise WseCompileError("expected range(count) for group_ids")
                with self.scope(
                    f"for (int64_t wse_id = 0; wse_id < {v(groups.args[0])}; ++wse_id) "
                ):
                    self.line("wse_launch.group_ids.push_back(wse_id);")
            elif isinstance(groups, ir.Expr):
                ids = v(groups)
                self.line(f"wse_launch.group_ids.assign({ids}.begin(), {ids}.end());")
            elif groups is not None:
                self.line(f"wse_launch.group_ids = {self.vector(groups)};")
            if "sync_start" in opts:
                self.line(f"{task}.launch_spec.set_require_sync_start({v(opts['sync_start'])});")
            count = "wse_launch.placement.size()"
            if s.arguments is not None:
                if placement is None:
                    self.place("wse_launch.placement", opts["core"], opts.get("pes"))
                elif isinstance(placement, ir.Expr):
                    self.line(f"wse_launch.placement = {v(placement)};")
                else:
                    for item in placement:
                        self.place(
                            "wse_launch.placement", *(item if isinstance(item, tuple) else (item,))
                        )
                self.arguments(task, s.arguments)
            elif s.index is not None:
                self.index = v(s.index)
                count = "wse_count"
                self.line(f"const auto wse_count = {v(opts['count'])};")
                self.guard("wse_count <= 0 || wse_count > INT16_MAX", "invalid SPMD block count")
                self.line("std::vector<CoreTaskArgs> wse_blocks(wse_count);")
                with self.scope(
                    f"for (uint32_t {self.index} = 0; {self.index} < wse_count; ++{self.index}) "
                ):
                    self.statements(s.body)
                self.index = None
            else:
                self.line("std::deque<CoreTaskArgs> wse_blocks;")
                self.statements(s.body)
            if count != "wse_count":
                self.guard(f"!{count} || {count} > INT16_MAX", "invalid block count")
            self.line(f"{task}.launch_spec.set_block_num({count});")
            self.dependencies(opts.get("deps"), task)
            if opts.get("predicate") is not None:
                self.line(f"{task}.set_predicate({v(opts['predicate'])});")
            kid = opts.get("kernel_id", self.module.kernels[s.kernel])
            self.line(
                f"{v(s.result)} = rt_submit_wse_task({v(kid)}, {task}, wse_launch).task_id();"
            )
