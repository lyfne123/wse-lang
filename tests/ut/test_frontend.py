import pytest
from simpler.task_interface import ArgDirection as D

import wse
from wse.frontend.ir import Launch, OrchModule


def test_static_tables_and_runtime_loop():
    calls = []

    def placement(i):
        calls.append(i)
        return (2 * i, [0, 2])

    k = wse.extern_kernel("existing.cpp", signature=[D.IN, wse.Scalar[wse.f32]], kernel_id=5)

    @wse.orchestration
    def entry(x: wse.TensorArg[wse.In], n: wse.Scalar[wse.i32]):
        table = [placement(i) for i in range(3)]
        indices = {}
        for i in range(len(table)):
            indices[i] = i + 1
        if len(table) == 3:
            for phase in (0, 2):
                k.on(placement=table)(x, indices[phase])
        else:
            wse.report_fatal("unreachable")
        for i in range(n):
            k.on(core=i)(x, i)

    ir = entry.lower()
    assert isinstance(ir, OrchModule)
    assert sum(isinstance(s, Launch) for s in ir.entry.body) == 2
    assert calls == [0, 1, 2]
    assert "unreachable" not in ir.source
    assert ir.source.count("for (int64_t") == 1
    assert ir.source.count("rt_submit_wse_task(5,") == 3


def test_validation_and_reserved_ids():
    inferred = wse.extern_kernel("existing.cpp")
    fixed = wse.extern_kernel("existing.cpp", signature=[wse.In], kernel_id=0)

    @wse.orchestration
    def entry(x: wse.AnyTensor):
        inferred.on(core=1)(x, 42)
        fixed.on(core=0)(x)

    module = entry.lower()
    assert module.kernels == {inferred: 1, fixed: 0}
    assert module.signatures[inferred] == [D.INOUT, D.SCALAR]
    with pytest.raises(wse.WseCompileError, match="duplicate"):
        entry.lower([wse.extern_kernel("other.cpp", signature=[], kernel_id=0)])

    @wse.orchestration
    def mismatch(x: wse.In[wse.u8]):
        fixed.on(core=2)(42)

    with pytest.raises(wse.WseCompileError, match="line .*tensor"):
        mismatch.lower()


def test_predicates_and_overrides():
    k = wse.extern_kernel("raw.cpp", signature=[wse.In])

    @wse.orchestration
    def graph(x: wse.AnyTensor, n: wse.Scalar[wse.i32]):
        if n:
            arg = wse.as_output(x)
        else:
            arg = wse.as_input(x)
        for op in ("==", "!=", ">", "<", ">=", "<="):
            pred = wse.predicate(x, op=op, target=n, indices=(n, 1))
            k.on(core=0, predicate=pred)(arg)
        with wse.spmd(count=1, predicate=pred) as b:
            k.block(core=b)(x)
        tid = wse.last_task()
        wse.dummy_task(deps=[tid])

    src = graph.emit_cpp()
    for op in ("EQ", "NE", "GT", "LT", "GE", "LE"):
        assert f"PredicateOp::{op};" in src
    assert "wse_task.add_output(x)" in src
    assert "wse_inv.set_predicate" in src
    assert "wse_task.set_dependencies" in src


def test_variadic_raw_signature():
    k = wse.extern_kernel("raw.cpp", signature=[wse.TensorArray[wse.In, wse.any_dtype, 4], wse.Out])

    @wse.orchestration
    def entry(xs: wse.TensorArray[wse.In, wse.any_dtype, 8], y: wse.Out[wse.any_dtype]):
        k.on(core=0)(*xs, y)

    source = entry.emit_cpp()
    assert "wse_i < wse_len_xs" in source
    assert "add_input(wse_args.tensor(0 + wse_i).ref())" in source
    with pytest.raises(ValueError, match="maximum"):
        wse.Program(entry).compile(count=5)


def test_tensor_shape_ndims_and_conditional_tensor_merge():
    k = wse.extern_kernel("raw.cpp", signature=[wse.InOut, wse.Scalar])

    @wse.orchestration
    def entry(a: wse.AnyTensor, b: wse.AnyTensor, pick: wse.Scalar[wse.i32]):
        if pick:
            chosen = a
        else:
            chosen = b
        pl = wse.placement()
        for blk in range(chosen.shape[0]):
            pl.add(blk % wse.available_cores())
        k.on(placement=pl)(chosen, chosen.ndims)

    src = entry.emit_cpp()
    assert "simpler::hbg::Tensor chosen{};" in src
    assert "chosen.shapes[0]" in src
    assert "chosen.ndims" in src
