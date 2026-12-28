import numpy as np

import wse

from .common import IO, RW, Raw, S, UInt, args, devices, external, group_run, run, transfer

block = external("groups", "block", [IO])
shared = external("groups", "shared_tasks", [IO, S, S])
domain = external("groups", "domain", [IO, IO, S])


@wse.orchestration
def selected(x: Raw):
    block.on(core=2, pes=[3, 2])(x)


def test_block(tmp_path):
    x = np.zeros(4, np.uint32)
    run(selected, tmp_path, [(2, x, wse.u32)])
    np.testing.assert_array_equal(x, [83, 82, 165, 165])


@wse.helper
def submit(x, count, stage, blocks, deps=()):
    return shared.on(
        placement=blocks, sync_start=len(blocks) > 1, group_ids=range(count), deps=deps
    )(wse.no_dep(x), stage, count)


@wse.orchestration
def shared_tasks(x: Raw, mode: UInt):
    dev = wse.device_id()
    count = 8 if mode == 2 else 1
    if mode == 6:
        wse.define_group(0, [(dev, 2, 0), (dev, 2, 1)])
        first = submit(x, count, 0, [(2, [0, 1])])
        wse.define_group(0, [(dev, 2, 2), (dev, 2, 3)])
        submit(x, count, 1, [(2, [2, 3])], [first])
        return
    for gid in range(count):
        wse.define_group(gid, [(dev, 2, 0), (dev, 4, 0), (dev, 6, 0), (dev, 8, 0)])
    if mode == 5:
        wse.define_group(8, [(dev, 2, 0)])
    left = submit(x, count, 0, [(2, [0]), (4, [0])])
    if mode == 7:
        submit(x, count, 0, [(6, [0]), (8, [0])], [left])
        return
    right = submit(x, count, 0, [(6, [0]), (8, [0])])
    if mode == 1 or mode == 4:
        wse.define_group(0, [(dev, 10, 1), (dev, 12, 1)])
        submit(x, count, 1, [(10, [2 if mode == 4 else 1]), (12, [1])], [left, right])
    elif mode == 3:
        submit(x, count, 1, [(2, [0]), (4, [0]), (6, [0]), (8, [0])], [left, right])


def test_shared(tmp_path):
    program = wse.Program(shared_tasks)
    for mode in (0, 1, 2, 3, 6):
        x = np.zeros((2, 8, 64), np.uint32)
        run(program, tmp_path / str(mode), [(2, x, wse.u32)], mode)
        for stage in range(2 if mode in (1, 3, 6) else 1):
            size = 2 if mode == 6 or (mode == 1 and stage) else 4
            for gid in range(8 if mode == 2 else 1):
                row = x[stage, gid]
                values = 1000 * gid + 100 * stage + 30 + np.arange(size)
                np.testing.assert_array_equal(row[:size], values)
                np.testing.assert_array_equal(row[16 : 16 + size], values.sum())


@wse.orchestration
def domain_groups(payload: Raw, marker: Raw, left: UInt, right: UInt, other: UInt, mode: UInt):
    dev = wse.device_id()
    grouped = dev != other and not (mode == 1 and dev == right)
    if grouped:
        members = wse.group_members()
        for chip in (left, right):
            for pe in range(2, 4):
                members.append((chip, 2, pe))
        if mode == 2 and dev == right:
            members.duplicate_last()
        if mode == 3:
            members.set(3, (other, 2, 3))
        if mode == 4 and dev == right:
            members.set(3, (right, 2, 1))
        if mode == 5 and dev == right:
            members.swap(0, 1)
        wse.define_group(0, members)
        domain.on(core=2, pes=[2, 3], group_ids=[0])(payload, marker, grouped)
    else:
        domain.on(core=2, pes=[2, 3])(payload, marker, grouped)


def test_domain(tmp_path):
    with devices(domain_groups) as (worker, entry):
        tasks, markers = [], []
        for rank in (0, 1):
            gm = worker.device_memory(worker_id=rank).get_base_addr(memory="global")
            marker = gm + 8192 + rank * 64
            markers.append(marker)
            tasks.append(
                args([(gm + 4096, (4,), wse.u32, RW), (marker, (6,), wse.u32, RW)], 0, 1, 4, 0)
            )
        group_run(worker, entry, tasks, tmp_path)
        for marker in markers:
            observed = transfer(worker, marker, np.empty(6, np.uint32), read=True)
            np.testing.assert_array_equal(observed, [42, 42, 406, 806, 406, 806])
