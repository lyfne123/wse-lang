"""Evaluate ordinary Python values eagerly and build IR at runtime boundaries."""

from __future__ import annotations

import ast
import builtins
import inspect
import operator
from dataclasses import replace

from simpler.task_interface import ArgDirection as D

from ..types import DType, Param, bool_, f32, i32, i64, identifier, u32, u64
from . import Intrinsic, Orchestration, WseCompileError, ir, parse
from .arguments import arguments, kind
from .ir import Expr
from .kernel import ExternKernel, KernelSpec

OPS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
    ast.FloorDiv: ("//", operator.floordiv),
    ast.Mod: ("%", operator.mod),
    ast.BitOr: ("|", operator.or_),
    ast.BitAnd: ("&", operator.and_),
    ast.BitXor: ("^", operator.xor),
    ast.LShift: ("<<", operator.lshift),
    ast.RShift: (">>", operator.rshift),
    ast.Lt: ("<", operator.lt),
    ast.Gt: (">", operator.gt),
    ast.Eq: ("==", operator.eq),
    ast.NotEq: ("!=", operator.ne),
    ast.LtE: ("<=", operator.le),
    ast.GtE: (">=", operator.ge),
    ast.USub: ("-", operator.neg),
    ast.UAdd: ("+", operator.pos),
    ast.Invert: ("~", operator.invert),
    ast.Not: ("!", operator.not_),
    ast.Pow: ("**", operator.pow),
    ast.Is: ("is", operator.is_),
    ast.IsNot: ("is not", operator.is_not),
    ast.In: ("in", lambda a, b: a in b),
    ast.NotIn: ("not in", lambda a, b: a not in b),
}


def dynamic(x):
    if isinstance(x, (tuple, list)):
        return any(map(dynamic, x))
    if isinstance(x, dict):
        return dynamic(list(x.values()))
    return isinstance(x, (Expr, ir.Launch))


def operation(op, *args):
    symbol, fn = OPS[type(op)]
    if not dynamic(args):
        return fn(*args)
    if isinstance(op, (ast.In, ast.NotIn)):
        test = (
            Expr("||", tuple(operation(ast.Eq(), args[0], v) for v in args[1]), bool_)
            if args[1]
            else False
        )
        return operation(ast.Not(), test) if isinstance(op, ast.NotIn) else test
    if isinstance(op, (ast.Is, ast.IsNot)):
        raise TypeError("identity comparison requires static values")
    types = list(map(kind, args))
    if isinstance(op, (ast.cmpop, ast.Not)):
        dtype = bool_
    elif not all(isinstance(t, DType) for t in types) or symbol == "**":
        raise TypeError(f"unsupported runtime operation {symbol}")
    elif symbol == "/" or any(t.floating for t in types):
        if symbol not in ("+", "-", "*", "/"):
            raise TypeError("operator requires integers")
        dtype = f32
    else:
        dtype = u64 if u64 in types else i64
    return Expr(symbol, args, dtype)


def variable(name, dtype):
    return Expr("var", (name,), dtype)


def bindings(fn):
    closed = inspect.getclosurevars(fn)
    return {**vars(builtins), **fn.__globals__, **closed.nonlocals}


def lower(spec, extra):
    module = ir.OrchModule(ir.Function(spec))
    Interpreter(module, module.entry).run()
    # Explicit ids are reserved before assigning ids to typed and anonymous kernels.
    for k in extra:
        module.kernels.setdefault(k, None)
    used = set()
    for k in module.kernels:
        kid = getattr(k, "kernel_id", None)
        if kid is not None:
            if kid in used:
                raise WseCompileError(f"duplicate kernel_id {kid}")
            used.add(kid)
            module.kernels[k] = kid
        if k not in module.signatures:
            if k.params is None or any(p.max_count for p in k.params.values()):
                raise WseCompileError(f"{k.name} requires an explicit signature")
            module.signatures[k] = k.signature
    free = (n for n in range(2**31) if n not in used)
    for k, kid in module.kernels.items():
        if kid is None:
            module.kernels[k] = next(free)
    return module


class Interpreter:
    def __init__(self, module, function):
        self.module = module
        self.function = function
        self.fn = function.spec.fn
        self.start = function.spec.start
        self.globals = bindings(self.fn)
        self.env = {}
        self.body = function.body
        self.used = set()
        self.launch = self.last = self.inline = None
        self.loops = []

    def fresh(self, name, dtype):
        base = name
        i = 1
        while name in self.used:
            i += 1
            name = f"{base}_{i}"
        self.used.add(name)
        return variable(name, dtype)

    def temp(self, dtype):
        return self.fresh("wse_tmp", dtype)

    def run(self):
        spec = self.function.spec
        for name, p in spec.params.items():
            if name.startswith("wse_"):
                raise WseCompileError(f"line {self.start}: wse_ prefix is reserved")
            value = self.fresh(name, p.dtype if p.scalar else p)
            if p.max_count:
                value = Expr("parameter", (name,), p)
            elif spec.graph and p.scalar:
                value = Expr("inherited", (name,), p.dtype)
            self.env[name] = value
        if spec.config:
            name, cls = spec.config
            self.env[name] = self.fresh(name, cls)
        self.statements(spec.tree.body)

    def statements(self, body):
        for stmt in body:
            try:
                control = self.statement(stmt)
                if control:
                    return control
            except WseCompileError:
                raise
            except Exception as exc:
                raise WseCompileError(
                    f"{self.fn.__name__} line {self.start + stmt.lineno - 1}: {exc}"
                ) from exc

    def statement(self, s):
        if isinstance(s, (ast.Assign, ast.AnnAssign)):
            value = self.expr(s.value)
            for target in s.targets if isinstance(s, ast.Assign) else [s.target]:
                self.store(target, value)
        elif isinstance(s, ast.AugAssign):
            self.store(s.target, operation(s.op, self.expr(s.target), self.expr(s.value)))
        elif isinstance(s, ast.Expr):
            self.expr(s.value)
        elif isinstance(s, ast.If):
            test = self.expr(s.test)
            if not dynamic(test):
                return self.statements(s.body if test else s.orelse)
            self.promote(s.body + s.orelse)
            yes, left = self.region(s.body)
            no, right = self.region(s.orelse)
            # Names introduced on both paths need storage in the enclosing scope.
            for name in sorted((left.keys() & right.keys()) - self.env.keys()):
                if kind(left[name]) != kind(right[name]):
                    continue
                a, b = left[name], right[name]
                if (
                    isinstance(a, Expr)
                    and isinstance(b, Expr)
                    and a.op == b.op == "direction"
                    and a.args[1] == b.args[1]
                ):
                    self.env[name] = Expr(
                        "direction", ((test, a.args[0], b.args[0]), a.args[1]), a.type
                    )
                    continue
                typ = kind(left[name])
                if (
                    isinstance(typ, DType)
                    or typ in ("task", "result")
                    or (isinstance(typ, Param) and not typ.max_count)
                ):
                    dst = self.fresh(identifier(name), typ)
                    self.body.append(ir.Assign(dst, None, True))
                    yes.append(ir.Assign(dst, left[name]))
                    no.append(ir.Assign(dst, right[name]))
                    self.env[name] = dst
            self.body.append(ir.If(test, yes, no))
        elif isinstance(s, ast.For):
            return self.loop(s)
        elif isinstance(s, ast.With):
            self.with_launch(s)
        elif isinstance(s, ast.Return):
            value = self.expr(s.value) if s.value else None
            if self.inline is None:
                if value is not None:
                    raise TypeError("orchestrations return void")
                self.body.append(ir.Action("return"))
            else:
                if value is not None and self.inline.result is None:
                    self.inline.result = self.temp(kind(value))
                if self.body is self.inline.body:
                    if value is not None:
                        self.body.append(ir.Assign(self.inline.result, value))
                else:
                    self.body.append(
                        ir.Action("exit", (self.inline.label, self.inline.result, value))
                    )
            return "return"
        elif isinstance(s, (ast.Break, ast.Continue)):
            control = "break" if isinstance(s, ast.Break) else "continue"
            if self.loops[-1]:
                self.body.append(ir.Action(control))
            return control
        elif not isinstance(s, ast.Pass):
            raise TypeError(f"unsupported statement {type(s).__name__}")

    def promote(self, body):
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    value = self.env.get(node.id)
                    if type(value) in (int, float, bool):
                        var = self.fresh(identifier(node.id), kind(value))
                        self.body.append(ir.Assign(var, value, True))
                        self.env[node.id] = var

    def region(self, body, local=None):
        parent, outer, last = self.body, self.env, self.last
        self.body, self.env = [], {**outer, **(local or {})}
        self.statements(body)
        result = self.body, self.env
        self.body, self.env, self.last = parent, outer, last
        return result

    def store(self, target, value):
        if isinstance(target, (ast.Tuple, ast.List)):
            for item, x in zip(target.elts, value, strict=True):
                self.store(item, x)
        elif isinstance(target, ast.Subscript):
            base, index = self.expr(target.value), self.expr(target.slice)
            if isinstance(base, Expr):
                if base.op == "parameter":
                    raise TypeError("input arrays cannot be reassigned")
                self.body.append(ir.Assign(self.index(base, index), value))
            else:
                base[index] = value
        elif isinstance(target, ast.Name):
            name = target.id
            old = self.env.get(name)
            if name.startswith("wse_"):
                raise ValueError("wse_ prefix is reserved")
            if (
                isinstance(old, Expr)
                and old.op == "var"
                and (isinstance(old.type, DType) or old.type in ("task", "result"))
            ):
                self.body.append(ir.Assign(old, value))
            elif (
                isinstance(value, Expr)
                and value.op not in ("parameter", "direction", "inherited")
                and not isinstance(value.type, Param)
            ):
                var = self.fresh(identifier(name), value.type)
                self.body.append(ir.Assign(var, value, True))
                self.env[name] = var
            else:
                self.env[name] = value
        else:
            raise TypeError("invalid assignment target")

    def loop(self, s):
        if s.orelse:
            raise TypeError("for ... else is unsupported")
        values = self.expr(s.iter)
        if isinstance(values, range):
            runtime = False
            for stmt in s.body:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                        obj = self.env.get(node.id, self.globals.get(node.id))
                        if (
                            dynamic(obj)
                            or isinstance(obj, (KernelSpec, ExternKernel, Orchestration, Intrinsic))
                            or getattr(obj, "__wse_helper__", False)
                        ):
                            runtime = True
                    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                        owner = self.globals.get(node.value.id)
                        if isinstance(getattr(owner, node.attr, None), Intrinsic):
                            runtime = True
                    if isinstance(node, ast.Attribute) and node.attr in (
                        "on",
                        "block",
                        "add_block",
                        "device_id",
                        "available_cores",
                        "define_group",
                        "submit_graph",
                        "dummy_task",
                        "report_fatal",
                    ):
                        runtime = True
            if runtime:
                values = Expr("range", (values.start, values.stop, values.step), "range")
        self.loops.append(dynamic(values) and isinstance(values, Expr))
        if self.loops[-1]:
            if values.op != "range":
                raise TypeError("expected range or static iterable")
            bounds = list(values.args)
            if len(bounds) == 1:
                bounds.insert(0, 0)
            if len(bounds) == 2:
                bounds.append(1)
            if len(bounds) != 3 or bounds[-1] == 0:
                raise ValueError("invalid range")
            self.promote(s.body)
            index = self.fresh(identifier(s.target.id), i64)
            body, _ = self.region(s.body, {s.target.id: index})
            self.body.append(ir.Loop(index, tuple(bounds), body))
        else:
            for item in values:
                self.store(s.target, item)
                control = self.statements(s.body)
                if control in ("break", "return"):
                    self.loops.pop()
                    return "return" if control == "return" else None
        self.loops.pop()

    def expr(self, n):
        if isinstance(n, ast.Name):
            return self.env[n.id] if n.id in self.env else self.globals[n.id]
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, (ast.List, ast.Tuple)):
            values = self.items(n.elts)
            return values if isinstance(n, ast.List) else tuple(values)
        if isinstance(n, ast.Dict):
            return {self.expr(k): self.expr(v) for k, v in zip(n.keys, n.values)}
        if isinstance(n, ast.Attribute):
            value = self.expr(n.value)
            if isinstance(value, ir.Launch) and n.attr == "task_id":
                return value.result
            if isinstance(value, Expr):
                if isinstance(value.type, Param) and not value.type.max_count:
                    if n.attr == "shape":
                        return Expr("field", (value, "shapes"), ("array", u32, 5))
                    if n.attr == "ndims":
                        return Expr("field", (value, "ndims"), u32)
                fields = getattr(value.type, "__wse_config__", {})
                if value.type == "result":
                    fields = {"task_id": "task", "recording": bool_, "has_error": bool_}
                return Expr("field", (value, n.attr), fields[n.attr])
            return getattr(value, n.attr)
        if isinstance(n, ast.Subscript):
            return self.index(self.expr(n.value), self.expr(n.slice))
        if isinstance(n, ast.BinOp):
            return operation(n.op, self.expr(n.left), self.expr(n.right))
        if isinstance(n, ast.UnaryOp):
            return operation(n.op, self.expr(n.operand))
        if isinstance(n, ast.Compare):
            x = self.expr(n.left)
            parts = []
            for op, node in zip(n.ops, n.comparators):
                if parts and not dynamic(parts[-1]) and not parts[-1]:
                    break
                y = self.expr(node)
                parts.append(operation(op, x, y))
                x = y
            return self.logical(parts, True)
        if isinstance(n, ast.BoolOp):
            return self.boolean(n.values, isinstance(n.op, ast.And))
        if isinstance(n, ast.IfExp):
            test = self.expr(n.test)
            if not dynamic(test):
                return self.expr(n.body if test else n.orelse)
            parent = self.body
            self.body = yes = []
            a = self.expr(n.body)
            self.body = no = []
            b = self.expr(n.orelse)
            self.body = parent
            if (
                isinstance(a, Expr)
                and a.op == "direction"
                and isinstance(b, Expr)
                and b.op == "direction"
                and a.args[1] == b.args[1]
            ):
                return Expr("direction", ((test, a.args[0], b.args[0]), a.args[1]), a.type)
            dtype = kind(a)
            if yes or no:
                result = self.temp(dtype)
                self.body.append(ir.Assign(result, None, True))
                yes.append(ir.Assign(result, a))
                no.append(ir.Assign(result, b))
                self.body.append(ir.If(test, yes, no))
                return result
            return Expr("select", (test, a, b), dtype)
        if isinstance(n, ast.Call):
            return self.call(n)
        # Python comprehensions, slices and other purely static expressions.
        return eval(
            compile(ast.Expression(n), self.fn.__code__.co_filename, "eval"),
            {**self.globals, **self.env},
        )

    def boolean(self, nodes, conjunction):
        # Keep bounds checks and effectful calls in the short-circuited arm.
        first = self.expr(nodes[0])
        if len(nodes) == 1:
            return first
        if not dynamic(first):
            return self.boolean(nodes[1:], conjunction) if bool(first) == conjunction else first
        parent, self.body = self.body, []
        rest = self.boolean(nodes[1:], conjunction)
        branch, self.body = self.body, parent
        if not branch:
            return self.logical([first, rest], conjunction)
        result = self.temp(bool_)
        self.body.append(ir.Assign(result, Expr("cast", (first,), bool_), True))
        branch.append(ir.Assign(result, rest))
        self.body.append(ir.If(result if conjunction else operation(ast.Not(), result), branch, []))
        return result

    def logical(self, items, conjunction):
        parts = []
        for value in items:
            if not dynamic(value) and bool(value) != conjunction:
                if not parts:
                    return value
                parts.append(value)
                break
            parts.append(value)
        if len(parts) == 1 or not dynamic(parts):
            return parts[-1]
        return Expr("&&" if conjunction else "||", tuple(parts), bool_)

    def index(self, base, index):
        if not dynamic(index) and not isinstance(base, Expr):
            return base[index]
        if not isinstance(kind(index), DType) or kind(index).floating:
            raise TypeError("expected integer index")
        if not isinstance(base, Expr):
            base = Expr("table", tuple(base), ("array", kind(base[0]), len(base)))
        if base.op == "parameter":
            name = base.args[0]
            if self.launch and index == self.launch.index:
                count = self.launch.options.get("count")
                if (
                    isinstance(count, Expr)
                    and count.op == "var"
                    and count.args[0] in self.function.spec.params
                ):
                    self.module.block_counts.add((name, count.args[0]))
            self.body.append(ir.Action("bounds", (base, index)))
            dtype = base.type.dtype if base.type.scalar else replace(base.type, max_count=None)
        else:
            dtype = base.type[1]
        return Expr("index", (base, index), dtype)

    def items(self, nodes):
        items = []
        for n in nodes:
            if isinstance(n, ast.Starred):
                value = self.expr(n.value)
                if isinstance(value, Expr) and value.op == "parameter":
                    items.append(value)
                else:
                    items.extend(value)
            else:
                items.append(self.expr(n))
        return items

    def options(self, call):
        opts = {}
        for k in call.keywords:
            value = self.expr(k.value)
            if k.arg is None:
                opts.update(value)
            else:
                opts[k.arg] = value
        return opts

    def call(self, n):
        if (
            isinstance(n.func, ast.Call)
            and isinstance(n.func.func, ast.Attribute)
            and n.func.func.attr in ("on", "add_block", "block")
        ):
            site = n.func
            if site.args or n.keywords:
                raise TypeError("use named launch options and positional arguments")
            target = self.expr(site.func.value)
            opts = self.options(site)
            args = self.items(n.args)
            if site.func.attr == "on":
                if not isinstance(target, (KernelSpec, ExternKernel)):
                    raise TypeError("launch requires a kernel")
                self.module.kernels.setdefault(target, None)
                slots = arguments(self.module, target, args)
                result = self.temp("task")
                self.settings(opts, shared=True)
                self.body.append(ir.Launch(target, result, opts, arguments=slots))
                self.last = result
                return result
            launch = self.launch
            if launch is None or "core" not in opts or opts.keys() - {"core", "pes"}:
                raise TypeError("expected a block with core= inside launch or spmd")
            if site.func.attr == "block" and launch.index is not None:
                launch.kernel = target
            elif launch is not target or launch.index is not None:
                raise TypeError("incorrect launch builder")
            if launch.index is not None and "threads" not in launch.options and "pes" in opts:
                launch.options["threads"] = len(opts["pes"])
            self.module.kernels.setdefault(launch.kernel, None)
            self.body.append(ir.Block(opts, arguments(self.module, launch.kernel, args)))
            return None
        if isinstance(n.func, ast.Attribute):
            owner = self.expr(n.func.value)
            name = n.func.attr
            if isinstance(owner, (Expr, ir.Launch)):
                args = self.items(n.args)
                opts = self.options(n)
                if (
                    isinstance(owner, Expr)
                    and isinstance(owner.type, Param)
                    and name in ("view", "slice")
                ):
                    if name == "view":
                        if len(args) < 2 or not 1 <= len(args[0]) == len(args[1]) <= 5:
                            raise ValueError("expected matching view shape and offsets")
                        self.body.append(ir.Action("rank", (owner, len(args[0]))))
                    if "manual_dep" in opts:
                        if name == "slice" and len(args) == 3:
                            args.append(1)
                        args.append(opts.pop("manual_dep"))
                    if opts:
                        raise TypeError("unexpected view options")
                    return self.materialize(Expr(name, (owner, *args), owner.type))
                if name == "add":
                    args = [opts.pop("core")] if "core" in opts else args
                    if len(args) == 1:
                        args.append(opts.pop("pes", None))
                if opts or name not in (
                    "add",
                    "append",
                    "clear",
                    "set",
                    "swap",
                    "duplicate_last",
                    "set_threads",
                    "set_sync_start",
                    "add_group_id",
                ):
                    raise TypeError(f"invalid builder method {name}")
                if isinstance(owner, ir.Launch):
                    if (
                        owner is not self.launch
                        or name not in ("set_threads", "set_sync_start", "add_group_id")
                        or len(args) != 1
                    ):
                        raise TypeError("expected an active launch builder")
                    self.body.append(ir.Action(name, (None, *args)))
                else:
                    self.body.append(ir.Action(name, (owner, *args)))
                return None
            fn = getattr(owner, name)
        else:
            fn = self.expr(n.func)
        args, opts = self.items(n.args), self.options(n)
        if isinstance(fn, Intrinsic):
            return self.intrinsic(fn.name, args, opts)
        if isinstance(fn, Orchestration):
            return self.graph_call(fn, args, opts, False)
        if hasattr(fn, "__wse_config__"):
            return Expr("config", tuple(vars(fn(*args, **opts)).values()), fn)
        if fn is len and isinstance(args[0], Expr):
            return Expr("length", tuple(args), i64)
        if fn is range and dynamic(args):
            return Expr("range", tuple(args), "range")
        if isinstance(fn, DType) or fn in (bool, int, float):
            dtype = fn if isinstance(fn, DType) else {bool: bool_, int: i64, float: f32}[fn]
            if isinstance(fn, DType) or dynamic(args):
                return Expr("cast", tuple(args), dtype)
        if getattr(fn, "__wse_helper__", False) or (
            inspect.isfunction(fn) and (dynamic(args) or dynamic(opts))
        ):
            return self.helper_call(fn, args, opts)
        return fn(*args, **opts)

    def helper_call(self, fn, args, opts):
        bound = inspect.signature(fn).bind(*args, **opts)
        bound.apply_defaults()
        # Share only the module and the C++ name allocator. A helper's scalar
        # assignments must never update the caller's parameter bindings.
        child = Interpreter(self.module, self.function)
        tree, child.start = parse(fn)
        child.fn, child.globals = fn, bindings(fn)
        child.used = self.used
        child.launch = self.launch
        child.env = dict(bound.arguments)
        child.inline = ir.Inline([], None, self.fresh("wse_end_" + fn.__name__, "label").args[0])
        child.body = child.inline.body
        assigned = {
            n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        for name in sorted(assigned & child.env.keys()):
            value = child.env[name]
            if isinstance(value, Expr) and isinstance(value.type, DType):
                child.env[name] = child.materialize(value)
        child.statements(tree.body)
        self.body.append(child.inline)
        return child.inline.result

    def graph_call(self, fn, args, opts, submit):
        if not fn.graph:
            raise TypeError("expected a @wse.subgraph")
        config = opts.pop("config", None)
        flags = opts.pop("flags", 0)
        if (
            opts
            or (fn.config and kind(config) is not fn.config[1])
            or (not fn.config and config is not None)
        ):
            raise TypeError("incompatible graph configuration")
        if fn not in self.module.graphs:
            function = ir.Function(fn)
            self.module.graphs[fn] = function
            Interpreter(self.module, function).run()
        result = self.temp("result") if submit else None
        slots = arguments(self.module, fn, args)
        self.body.append(ir.GraphCall(fn, slots, config, flags, result))
        return result

    def intrinsic(self, name, args, opts):
        required = {
            "global_tensor": ("domain_id", "byte_offset"),
            "kernel_sync_addr": ("device", "byte_offset"),
            "report_fatal": ("message",),
            "define_group": ("gid", "members"),
        }.get(name, ())
        for key in required[len(args) :]:
            args.append(opts.pop(key))
        if name in ("device_id", "available_cores"):
            return Expr(name, (), u32 if name == "device_id" else i32)
        if name == "last_task":
            if self.last is None:
                raise ValueError("no preceding task")
            return self.last
        if name == "submit_graph":
            return self.graph_call(args[0], args[1:], opts, True)
        if name == "dummy_task":
            self.last = self.temp("task")
            self.body.append(
                ir.Action(name, (self.last, opts.get("deps", args[0] if args else [])))
            )
            return self.last
        if name in ("define_group", "report_fatal"):
            self.body.append(ir.Action(name, tuple(args)))
            return None
        directions = {"no_dep": "no_dep", "as_input": D.IN, "as_inout": D.INOUT, "as_output": D.OUT}
        if name in directions:
            return Expr("direction", (directions[name], args[0]), kind(args[0]))
        if name == "manual_dep":
            return self.materialize(Expr(name, tuple(args), kind(args[0])))
        if name == "kernel_sync_addr":
            return Expr(
                name,
                tuple(args[:2]) + (opts.get("word_bytes", args[2] if len(args) > 2 else 4),),
                u64,
            )
        if name == "global_tensor":
            shape = opts.get("shape", args[2] if len(args) > 2 else None)
            dtype = opts.get("dtype", args[3] if len(args) > 3 else None)
            ref = opts.get("shape_of")
            if (shape is None) == (ref is None) or not isinstance(dtype, DType):
                raise ValueError("expected dtype and either shape or shape_of")
            dims = opts.get("ndims", len(shape) if shape is not None else 1)
            if not 1 <= dims <= 5 or (shape is not None and dims != len(shape)):
                raise ValueError("invalid global tensor rank")
            return self.materialize(
                Expr(name, (*args[:2], shape, ref, dims), Param(D.INOUT, dtype))
            )
        if name == "predicate":
            indices = opts.get("indices", (0,))
            dims = opts.get("ndims", len(indices))
            op = opts.get("op", ">")
            if op not in ("==", "!=", ">", "<", ">=", "<=") or not 1 <= len(indices) <= dims <= 5:
                raise ValueError("invalid predicate operator or dimensions")
            tensor = args[0] if args else opts["tensor"]
            if not isinstance(kind(tensor), Param):
                raise TypeError("predicate requires a tensor")
            return self.materialize(
                Expr(name, (tensor, op, opts.get("target", 0), indices, dims), "predicate")
            )
        if name in ("placement", "group_members", "task_list", "task_array", "array"):
            element = {
                "placement": "placement",
                "group_members": "member",
                "task_list": "task",
                "task_array": "task",
            }.get(name)
            if name == "array":
                element = args.pop(0) if args else opts.pop("dtype")
                if element is bool:
                    element = bool_
                if not isinstance(element, DType):
                    raise TypeError("array requires a scalar dtype")
            size = opts.get("size", args[0] if args else None)
            if name in ("array", "task_array") and (
                size is None or isinstance(size, int) and size <= 0
            ):
                raise ValueError("array requires a positive size")
            init = opts.get("init", args[1] if len(args) > 1 else 0)
            return Expr(
                "container",
                (size, init),
                ("array" if type(size) is int else "vector", element, size),
            )
        raise TypeError(f"unexpected {name}")

    def materialize(self, value):
        result = self.temp(value.type)
        if self.launch is not None and isinstance(value.type, Param):
            self.launch.retain_views = True
            value = Expr("retain", (value,), value.type)
        self.body.append(ir.Assign(result, value, True))
        return result

    def settings(self, opts, shared=False):
        allowed = {"threads", "sync_start", "deps", "predicate", "group_ids", "kernel_id"}
        if shared:
            allowed.update(("core", "pes", "placement"))
            if ("core" in opts) == ("placement" in opts):
                raise ValueError("expected core or placement")
        if opts.keys() - allowed:
            raise TypeError(f"invalid launch options {opts.keys() - allowed}")

    def with_launch(self, s):
        (item,) = s.items
        call = item.context_expr
        fn = self.expr(call.func)
        opts = self.options(call)
        target = item.optional_vars
        index = kernel = None
        if fn == Intrinsic("spmd"):
            if isinstance(target, ast.Tuple):
                target, handle = target.elts
            else:
                handle = None
            index = self.fresh(identifier(target.id), u32)
            if len(s.body) != 1 or "count" not in opts:
                raise ValueError("expected one block and a count")
            self.settings({k: v for k, v in opts.items() if k != "count"})
        elif fn == Intrinsic("launch"):
            handle = target
            (kernel,) = self.items(call.args)
            self.module.kernels.setdefault(kernel, None)
            self.settings(opts)
        else:
            raise ValueError("expected spmd or launch")
        launch = ir.Launch(kernel, self.temp("task"), opts, index=index)
        if handle:
            self.env[handle.id] = launch
        outer, self.launch = self.launch, launch
        launch.body, _ = self.region(s.body, {target.id: index} if index is not None else {})
        if launch.kernel is None:
            raise TypeError("missing spmd kernel.block")
        self.launch, self.last = outer, launch.result
        self.body.append(launch)
