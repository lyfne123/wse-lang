import numpy as np

import wse

from .common import IN, IO, OUT, Int, Raw, S, events, external, run

write = external("direct_launch", "predicate_value", [IO, S, S])
copy = external("direct_launch", "predicate_value", [IO, IN, S])


@wse.orchestration
def predicate(x: Raw, y: Raw, gate: Raw, case_id: S[wse.u64]):
    if case_id != 1 and case_id != 2:
        wse.report_fatal("unsupported predicate case")
    ready = write.on(core=2)(gate, case_id - 1, False)
    write.on(core=0)(x, 42, False)
    pred = wse.predicate(gate, op=">", indices=(0,), target=0)
    write.on(core=0, deps=[ready], predicate=pred)(x, 999, False)
    copy.on(core=1)(y, x, True)


def test_predicate(tmp_path):
    program = wse.Program(predicate)
    for case in (1, 2):
        x, y = np.full((2, 16), -1, np.float32)
        gate = np.full(16, -1, np.int32)
        path = tmp_path / str(case)
        run(program, path, [(0, x, wse.f32), (1, y, wse.f32), (2, gate, wse.i32)], case)
        assert x[0] == y[0] == (42 if case == 1 else 999)
        assert gate[0] == case - 1
        assert sum(row["kind"] == 11 for row in events(path)[1:]) == 2 - case


stamp = external("direct_launch", "stamp", [IO])


@wse.subgraph
def all_cores(x: Raw):
    pl = wse.placement()
    for core in range(wse.available_cores()):
        pl.add(core)
    stamp.on(placement=pl)(x)


@wse.subgraph
def single(x: Raw):
    stamp.on(core=0)(x)


@wse.orchestration
def replay(xs: wse.TensorArray[IO, wse.f32, 3], distinct: Int):
    for i in range(3):
        if i == 2 and distinct:
            result = wse.submit_graph(single, xs[i])
        else:
            result = wse.submit_graph(all_cores, xs[i])
        if result.has_error or result.recording != (i == 0 or (i == 2 and distinct)):
            wse.report_fatal("unexpected Graph template selection")


def test_graph(tmp_path):
    program = wse.Program(replay)
    with wse.DeviceSession() as session:
        values = np.full((36, 3, 16), -7, np.float32)
        slots = [session.alloc_tensor(i, values.shape, wse.f32) for i in range(3)]
        for distinct in (0, 1):
            for slot in slots:
                session.copy_to(slot, values)
            path = tmp_path / str(distinct)
            session.run(program, slots, distinct, output_dir=path)
            assert events(path)[0]["expected_tasks"] == 9
            for i, slot in enumerate(slots):
                actual = np.empty_like(values)
                session.copy_from(actual, slot)
                blocks = 1 if i == 2 and distinct else 36
                expected = values.copy()
                expected[:blocks, :, 0] = np.arange(blocks)[:, None]
                np.testing.assert_array_equal(actual, expected)


probe = external("deployment", "probe", [IN, IO, IO, S, S])


@wse.graph_config
class PredicateConfig:
    enabled: bool
    core_id: wse.u32


@wse.subgraph
def body(x: Raw, y: Raw, log: Raw, token: Int, cfg: PredicateConfig):
    for stage in range(2):
        pred = wse.predicate(
            log, op="==", indices=(stage,), ndims=3, target=999 if cfg.enabled else 0
        )
        probe.on(core=cfg.core_id, pes=[3 - stage], predicate=pred)(x, y, log, stage, token)


@wse.orchestration
def binding(x: Raw, y: Raw, log: Raw, blocks: Int, enabled: Int, native: Int, token: Int):
    cfg = PredicateConfig(enabled != 0, wse.available_cores() - 1)
    if native:
        wse.submit_graph(body, x, y, log, token, config=cfg)
    else:
        body(x, y, log, token, config=cfg)


def test_binding(tmp_path):
    program = wse.Program(binding)
    for native in (0, 1):
        for enabled in (0, 1):
            x = np.arange(1024, dtype=np.float32).reshape(32, 32) - 513
            y = np.full((2, 1, 32, 32), -999, np.float32)
            log = np.full((2, 1, 8), 999, np.uint64)
            run(
                program,
                tmp_path / f"{native}-{enabled}",
                [(0, x, wse.f32), (0, y, wse.f32), (0, log, wse.u64)],
                1,
                enabled,
                native,
                91,
            )
            if enabled:
                np.testing.assert_array_equal(y, np.broadcast_to(np.maximum(x, 0), y.shape))
                np.testing.assert_array_equal(log[:, 0, 2], [3, 2])
                assert (log[:, :, 7] == 91).all()
            else:
                assert (log == 999).all() and (y == -999).all()


fused = external("calendar", "fused", [IN, IN, OUT, S])
F = IN[wse.f32]
Y = OUT[wse.f32]


@wse.subgraph
def kernel_and_barrier(x: F, w: F, y: Y):
    tid = fused.on(core=7)(x, w, y, 1)
    wse.dummy_task(deps=[tid])


@wse.orchestration
def control(x: F, w: F, y: Y):
    result = wse.submit_graph(kernel_and_barrier, x, w, y)
    if not result.has_error:
        wse.dummy_task(deps=[result.task_id])
    standalone = wse.dummy_task()
    wse.dummy_task(deps=[standalone])


def test_control(tmp_path):
    x = np.array([[1, -3], [2, 1]], np.float32)
    w = np.array([[2, 1], [-1, 2]], np.float32)
    y = np.zeros_like(x)
    run(control, tmp_path, [(i, t, wse.f32) for i, t in enumerate((x, w, y))])
    np.testing.assert_array_equal(y, np.maximum(x @ w, 0))
    assert events(tmp_path)[0]["expected_tasks"] == 7
