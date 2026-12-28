"""Validate the Python call convention before ordering native slots."""

from dataclasses import replace

from simpler.task_interface import ArgDirection as D

from ..types import DType, Param, bool_, f32, i64, u64
from .ir import Expr, RepeatedSlot
from .kernel import ExternKernel


def kind(x):
    if isinstance(x, Expr):
        return x.type
    if isinstance(x, bool):
        return bool_
    if isinstance(x, int):
        return u64 if x >= 2**63 else i64
    if isinstance(x, float):
        return f32
    return type(x)


def argument(value, param):
    actual = kind(value)
    if param.scalar:
        if not isinstance(actual, DType):
            raise TypeError("expected a scalar")
        dtype = param.dtype or actual
        if actual.floating and not dtype.floating:
            raise TypeError("expected integer scalar")
        if not isinstance(value, Expr):
            dtype.pack(value)
        return D.SCALAR, value, dtype
    if not isinstance(actual, Param) or actual.max_count:
        raise TypeError("expected a tensor or indexed array")
    if (
        param.dtype
        and actual.dtype
        and (actual.dtype != param.dtype or actual.layout is not param.layout)
    ):
        raise TypeError("incompatible tensor type")
    direction = param.direction
    if value.op == "direction":
        direction, value = value.args
    elif actual.direction not in (D.INOUT, direction):
        raise TypeError(f"incompatible direction {actual.direction.name} for {direction.name}")
    return direction, value, None


def arguments(module, target, values):
    """Keep Python call order for validation and tensor-first order on the wire."""
    params = target.params
    if params is None:
        if target not in module.inferred:
            module.inferred[target] = [
                Param(kind(x).direction if isinstance(kind(x), Param) else D.SCALAR, None)
                for x in values
            ]
        params = module.inferred[target]
    else:
        params = list(params.values())
    name = target.name if hasattr(target, "name") else target.fn.__name__
    if len(params) != len(values):
        raise ValueError(f"{name} expects {len(params)} positional arguments")
    slots = []
    signature = []
    for param, value in sorted(zip(params, values), key=lambda pair: pair[0].scalar):
        if not param.max_count:
            slots.append(argument(value, param))
            signature.append(param.direction)
        elif (
            isinstance(value, Expr) and value.op == "parameter" and isinstance(target, ExternKernel)
        ):
            source = value.args[0]
            actual = value.type
            element = actual.dtype if actual.scalar else replace(actual, max_count=None)
            # Use the same type checks for indexed and forwarded parameters.
            argument(Expr("element", (), element), param)
            slots.append((param.direction, value, param.dtype))
            signature.append(RepeatedSlot(source, param.direction, param.max_count))
        elif isinstance(value, (list, tuple)) and 1 <= len(value) <= param.max_count:
            slots.extend(argument(v, param) for v in value)
            signature.extend([param.direction] * len(value))
        else:
            raise TypeError(f"{name} expects 1..{param.max_count} array elements")
    if isinstance(target, ExternKernel):
        if module.signatures.setdefault(target, signature) != signature:
            raise ValueError(f"{name}: inconsistent kernel signature")
    return slots
