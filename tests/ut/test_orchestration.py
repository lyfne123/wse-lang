from __future__ import annotations

import pytest

import wse


@wse.kernel
def write(x: wse.Out[wse.f32], v: wse.Scalar[wse.f32]):
    """x[0] = v;"""


@wse.kernel
def increment(x: wse.InOut[wse.f32]):
    """x[0] += 1;"""


def test_single_and_multi_pe_launch():
    @wse.orchestration
    def graph(x: wse.InOut[wse.f32]):
        write.on(core=3)(x, 1.5)
        increment.on(core=2, pes=[3, 2])(x)
        write.on(core=4)(x, 2.0)

    program = wse.Program(graph)
    sources = program.emit_sources()
    assert set(sources) == {"kernel_write.cpp", "kernel_increment.cpp", "orchestration.cpp"}
    src = sources["orchestration.cpp"]
    assert "expected_arg_count = 1" in src
    assert "aicpu_orchestration_entry" in src
    assert src.count("rt_submit_wse_task(0,") == 2
    assert src.count("rt_submit_wse_task(1,") == 1
    assert "launch.thread_num = 2;" in src
    assert "launch.placement.emplace_back(2, std::vector<uint32_t>" in src
    assert "task.add_output(x)" in src and "task.add_inout(x)" in src
    assert "task.add_scalar(wse_pack(static_cast<float>(1.5f)))" in src
    assert "std::memcpy" in src
    assert sources == program.emit_sources()


def test_runtime_control_flow_and_group():
    @wse.orchestration
    def graph(x: wse.InOut[wse.f32], n: wse.Scalar[wse.u32], step: wse.Scalar[wse.i32]):
        wse.define_group(0, [(2, 0), (0, 2, 1)])
        for i in range(1, n, step):
            owner = (i * 2 >> 1) + 2
            if i % 2 == 1 and not (n < 3 or i >= n):
                write.on(core=owner)(x, -1.25)
            elif (i << 1 & 7 | 1) != 5:
                increment.on(core=2, threads=2, group_ids=[0])(x)
            else:
                write.on(core=3)(x, i // 2)
        for j in range(n):
            increment.on(core=j)(x)
        for k in range(1, 3):
            increment.on(core=k)(x)

    src = graph.emit_cpp()
    assert "expected_arg_count = 3" in src
    assert "wse_args.scalar<uint32_t>(0)" in src
    assert "wse_args.scalar<int32_t>(1)" in src
    assert "rt_define_wse_group(0," in src
    assert src.count("rt_wse_device_id()") == 1
    assert "launch.group_ids =" in src
    assert "wse_stop = n, wse_step = step" in src
    assert "auto owner =" in src
    assert "&&" in src and "||" in src and src.count("else {") == 2
    assert src.count("for (int64_t") == 3
    assert "wse_divmod(i, 2, false)" in src


def test_nested_spmd():
    class Arena(wse.SramStruct):
        value = wse.field(wse.f32, (4,))

    @wse.kernel
    def scale(a: wse.SramInOut[Arena], rank: wse.Scalar[wse.u32], eps: wse.Scalar[wse.f32]):
        """a.value()[get_pe_id()] *= rank + eps;"""

    @wse.orchestration
    def graph(
        arenas: wse.SramArray[wse.InOut, Arena, 16],
        count: wse.Scalar[wse.u32],
        eps: wse.Scalar[wse.f32],
    ):
        with wse.spmd(count=count, threads=4, sync_start=True) as b:
            scale.block(core=2 + b)(arenas[b], b, eps)

    program = wse.Program(graph)
    sources = program.emit_sources()
    assert sources["layout_Arena.h"] == Arena.emit_cpp_header()
    cpp = sources["orchestration.cpp"]
    assert "expected_arg_count = wse_args.tensor_count() + 2" in cpp
    assert "const auto wse_count = count;" in cpp
    assert "std::vector<CoreTaskArgs> wse_blocks(wse_count)" in cpp
    assert "for (uint32_t b = 0; b < wse_count; ++b)" in cpp
    assert "task.add_inout(wse_args.tensor(0 + b).ref())" in cpp
    assert "wse_args.scalar<float>(1)" in cpp
    assert "launch.block_args.push_back(&wse_blocks[b]);" in cpp
    assert "inv.launch_spec.set_block_num(wse_count)" in cpp
    assert "set_require_sync_start(true)" in cpp
    assert cpp.count("rt_submit_wse_task(") == 1
    for size in (0, 17):
        with pytest.raises(ValueError, match="length"):
            program.compile(count=size)


def test_direction_and_type_validation():
    @wse.orchestration
    def readonly(x: wse.In[wse.f32]):
        write.on(core=2)(x, 1)

    @wse.orchestration
    def wrong_dtype(x: wse.Out[wse.i32]):
        write.on(core=2)(x, 1)

    @wse.orchestration
    def arity(x: wse.Out[wse.f32]):
        write.on(core=2)(x)

    @wse.orchestration
    def wrong_scalar(x: wse.Out[wse.f32]):
        write.on(core=2)(x, x)

    for graph, reason in (
        (readonly, "direction"),
        (wrong_dtype, "tensor type"),
        (arity, "expects 2"),
        (wrong_scalar, "scalar"),
    ):
        with pytest.raises(wse.WseCompileError, match=rf"line \d+: .*{reason}"):
            graph.emit_cpp()


def test_unsupported_syntax():
    @wse.orchestration
    def bad_loop(x: wse.InOut[wse.f32]):
        while True:
            increment.on(core=2)(x)

    @wse.orchestration
    def bad_range(x: wse.InOut[wse.f32]):
        for i in range(0, 3, 0):
            increment.on(core=i)(x)

    @wse.orchestration
    def bad_index(xs: wse.TensorArray[wse.InOut, wse.f32, 4]):
        increment.on(core=2)(xs[1.5])

    @wse.orchestration
    def bad_expr(x: wse.InOut[wse.f32]):
        increment.on(core=len(1))(x)

    for graph in (bad_loop, bad_range, bad_index, bad_expr):
        with pytest.raises(wse.WseCompileError, match=r"line \d+:"):
            wse.Program(graph).emit_sources()


def test_captured_constants_and_task_names():
    num_tasks = 3

    @wse.orchestration
    def graph(task: wse.InOut[wse.f32]):
        for launch in range(num_tasks):
            increment.on(core=launch)(task)

    cpp = graph.emit_cpp()
    assert "wse_stop = 3" in cpp
    assert "wse_task.add_inout(task)" in cpp
    assert "wse_launch.placement.emplace_back(launch)" in cpp
