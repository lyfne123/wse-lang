"""Exercise runtime state across inlined helpers and per-block submissions."""

import numpy as np

import wse


@wse.kernel
def store(dst: wse.InOut[wse.u64], word: wse.Scalar[wse.u64], flag: wse.Scalar[wse.bool]):
    """dst[0] = flag ? word : 0;"""


def transform(x):
    x ^= 7
    if x & 1:
        return ~x
    return x


@wse.orchestration
def segmented(dst: wse.InOut[wse.u64], words: wse.ScalarArray[wse.u64, 36], n: wse.Scalar[wse.u32]):
    valid = wse.array(wse.bool, n, init=True)
    for i in range(n):
        if i == 1:
            continue
        if i >= n - 1:
            break
        valid[i] = False
    with wse.launch(store) as lb:
        for i in range(n):
            tile = dst.slice(0, i, i + 1)
            lb.add_block(core=i)(wse.manual_dep(tile), transform(words[i]), valid[i])
    waits = wse.task_list()
    waits.append(lb.task_id)
    with wse.spmd(count=n, deps=waits) as (b, handle):
        store.block(core=b, pes=[0])(
            dst.view((1,), (b,), True), words[b] if valid[b] else transform(words[b]), True
        )
    wse.dummy_task(deps=[handle.task_id])


def test_segmented(tmp_path):
    words = [2**64 - 1, 1, 2, 3, 4, 5, 6, 7]
    with wse.DeviceSession() as session:
        out = session.alloc_tensor(0, (len(words),), wse.u64)
        session.run(segmented, out, words, len(words), output_dir=tmp_path)
        actual = np.zeros(len(words), np.uint64)
        session.copy_from(actual, out)
    expected = [
        x if i in (1, len(words) - 1) else transform(x) % (2**64) for i, x in enumerate(words)
    ]
    np.testing.assert_array_equal(actual, np.array(expected, np.uint64))
