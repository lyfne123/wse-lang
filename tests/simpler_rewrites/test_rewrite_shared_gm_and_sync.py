import numpy as np

import wse

from .common import (
    IN,
    IO,
    OUT,
    READ,
    RW,
    WRITE,
    Raw,
    S,
    UInt,
    args,
    config,
    devices,
    external,
    group_run,
    transfer,
)

reader = external("shared_gm", "read_kv", [IN, IN, OUT])
bound_reader = external("shared_gm", "bound_kv", [IN, IO, IO, S, S])
exchange = external("shared_sync", "exchange", [IO] * 4 + [S] * 4)
Word = S[wse.u64]
Page = IN[wse.i32]


@wse.orchestration
def read(home: Page, dest: OUT[wse.i32], domain: UInt, offset: Word):
    source = wse.global_tensor(domain, offset, shape_of=home, ndims=1, dtype=wse.i32)
    reader.on(core=2, pes=[2])(source, home, dest)


@wse.orchestration
def bound(source: Page, dest: Raw, log: Raw, mode: UInt, domain: UInt, offset: Word):
    if mode == 2:
        wse.global_tensor(domain, offset, shape_of=source, ndims=1, dtype=wse.i32)
        return
    src = wse.as_inout(source) if mode == 1 else wse.as_input(source)
    bound_reader.on(core=6, pes=[3])(src, dest, log, wse.device_id(), mode)


def test_global_tensor_and_binding(tmp_path):
    with devices(read, bound) as (worker, read_handle, bound_handle):
        gm = worker.device_memory(worker_id=0).get_base_addr(memory="global")
        peer = worker.device_memory(worker_id=1)
        dest = peer.get_base_addr(coreid=2)
        out = peer.get_base_addr(coreid=6)
        log = out + 4096
        data = np.arange(1024, dtype=np.int32) * 3 + 17
        transfer(worker, gm + 8192, data)
        home = peer.get_base_addr(memory="global") + 12288
        transfer(worker, home, -data)

        def root(orch, _args, _config):
            task = args([(home, (1024,), wse.i32, READ), (dest, (2048,), wse.i32, WRITE)], 0, 8192)
            orch.submit_next_level(read_handle, task, config(tmp_path / "read"), worker=1)

        worker.submit(root).wait(timeout=90)
        np.testing.assert_array_equal(
            transfer(worker, dest, np.empty(2048, np.int32), read=True), np.r_[data, -data]
        )

        def consume(orch, _args, _config):
            domain = orch.get_or_allocate_domain(
                name="kv",
                members=[0, 1],
                bindings={
                    "kv": {
                        "source": (gm + 8192).tensor(shapes=(1024,), dtype=wse.i32.data_type),
                        "reader_ranks": [1],
                    }
                },
                retain_after_run=True,
            )
            alias = domain.member(1).buffers["kv"]
            task = args(
                [
                    (alias, (1024,), wse.i32, READ),
                    (out, (1024,), wse.i32, RW),
                    (log, (4,), wse.u64, RW),
                ],
                0,
                0,
                8192,
            )
            orch.submit_next_level(bound_handle, task, config(tmp_path / "bound"), worker=1)

        worker.submit(consume).wait(timeout=90)
        np.testing.assert_array_equal(transfer(worker, out, np.empty_like(data), read=True), data)
        info = transfer(worker, log, np.zeros(4, np.uint64), read=True)
        np.testing.assert_array_equal(info[1:], [1, 6, 3])


@wse.orchestration
def shared_sync(
    src: Raw,
    payload: Raw,
    out: Raw,
    log: Raw,
    producer: UInt,
    consumer: UInt,
    epoch: Word,
    invalid: UInt,
):
    offset = 2**64 - 8 if invalid == 4 else 1 if invalid == 2 else 0
    width = 0 if invalid == 5 else 3 if invalid == 3 else 8
    ready = wse.kernel_sync_addr(
        producer + 4 if invalid == 1 else producer, offset, word_bytes=width
    )
    ack = wse.kernel_sync_addr(consumer, 0, 8)
    sends = wse.device_id() == producer
    pl = wse.placement()
    if sends:
        pl.add(2, pes=[2])
    else:
        pl.add(6, pes=[3])
    exchange.on(placement=pl)(src, payload, out, log, ready, ack, epoch, sends)


def test_sync(tmp_path):
    with devices(shared_sync) as (worker, handle):
        src = worker.device_memory(worker_id=0).get_base_addr(coreid=2)
        payload = src + 1024
        out = worker.device_memory(worker_id=1).get_base_addr(coreid=6)
        logs = [src + 2048, out + 2048]
        for epoch in (0, 2):
            data = np.arange(256, dtype=np.float32).reshape(2, 128) + 17 + epoch
            transfer(worker, src, data)
            tasks = [
                args(
                    [
                        (src, (2, 128), wse.f32, RW),
                        (payload, (128,), wse.f32, RW),
                        (out, (2, 128), wse.f32, RW),
                        (log, (7,), wse.u64, RW),
                    ],
                    0,
                    1,
                    epoch,
                    0,
                )
                for log in logs
            ]
            group_run(worker, handle, tasks, tmp_path / str(epoch))
            np.testing.assert_array_equal(
                transfer(worker, out, np.empty_like(data), read=True), data
            )
            a, b = [transfer(worker, log, np.empty(7, np.uint64), read=True) for log in logs]
            assert tuple(a[:2]) == tuple(b[:2]) == (a[2], b[2])
            assert tuple(a[3:5]) == (2, 2) and tuple(b[3:5]) == (6, 3)
            assert a[6] == b[6] == epoch
