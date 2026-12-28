import numpy as np

import wse

from .common import IO, OUT, Int, Raw, S, external, run

both, producer, consumer = [
    external("counter", name, [IO] * 3 + [S] * 5, kernel_id=i)
    for i, name in enumerate(("producer_consumer", "producer", "consumer"))
]


@wse.helper
def protocol(split, counters, payload, result, *params):
    c = wse.manual_dep(counters)
    p = wse.manual_dep(payload)
    r = wse.manual_dep(result)
    if split:
        producer.on(core=0, pes=[0, 1])(c, p, r, *params)
        consumer.on(core=1, pes=[0, 1])(c, p, r, *params)
    else:
        both.on(placement=[0, 1], threads=2)(c, p, r, *params)


@wse.subgraph
def combined(
    c: Raw, p: Raw, r: Raw, n: Int, m: Int, rounds: Int, base: Int, gated: Int, split: Int
):
    protocol(False, c, p, r, n, m, rounds, base, gated)


@wse.subgraph
def separate(
    c: Raw, p: Raw, r: Raw, n: Int, m: Int, rounds: Int, base: Int, gated: Int, split: Int
):
    protocol(True, c, p, r, n, m, rounds, base, gated)


@wse.orchestration
def counter(c: Raw, p: Raw, r: Raw, n: Int, m: Int, rounds: Int, base: Int, gated: Int, split: Int):
    if split:
        wse.submit_graph(separate, c, p, r, n, m, rounds, base, gated, split)
    else:
        wse.submit_graph(combined, c, p, r, n, m, rounds, base, gated, split)


def test_counter(tmp_path):
    program = wse.Program(counter)
    for split in (0, 1):
        snapshot = np.zeros(3, np.uint64)
        payload = np.zeros(4, np.uint64)
        rows = np.zeros((8, 3, 6), np.uint64)
        run(
            program,
            tmp_path / str(split),
            [(i, t, wse.u64) for i, t in enumerate((snapshot, payload, rows))],
            2,
            2,
            3,
            17,
            0,
            split,
        )
        np.testing.assert_array_equal(snapshot, [23, 6, 2])
        np.testing.assert_array_equal(payload, [317, 318, 0, 0])
        np.testing.assert_array_equal(rows[4:6, :, 5], [[235, 435, 635]] * 2)


exchange = external("dma", "exchange", [IO, IO, OUT])


@wse.orchestration
def dma(a: Raw, b: Raw, c: OUT[wse.f32]):
    exchange.on(placement=[(2, [2, 3]), (6, [2, 3])], threads=2)(a, b, c)


def test_dma(tmp_path):
    a = np.full(176, -1, np.float32)
    b = np.full(112, -1, np.float32)
    b[-1] = 21
    c = np.zeros(65, np.float32)
    run(dma, tmp_path, [(2, a, wse.f32), (6, b, wse.f32), (6, c, wse.f32)])
    expected = np.full_like(b, -1)
    expected[-1] = 21
    for i in range(3):
        expected[24 * i : 24 * i + 16] = 100 * i + 1 + np.arange(16)
    expected[80:96] = 1000 + np.arange(16)
    np.testing.assert_array_equal(b, expected)
    np.testing.assert_array_equal(
        c, np.r_[expected[:16], expected[24:40], expected[48:64], expected[80:96], 42]
    )
