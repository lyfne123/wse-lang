import torch
from simpler.task_interface import ChipCallable

import wse

from .common import IN, IO, Int, S, UInt, check_native, external

OPERATORS = "dsv41/operators/"
WORDS = wse.ScalarArray[wse.u64, 3]
IDS = (44, 46, 47, 48, 144)
kernels = [
    external(
        OPERATORS + "ffn",
        "incore/standard",
        [IO, IN, IN, IN, S, S, S, S],
        kernel_id=k,
        extra_compile_flags=["-DDSV41_FFN_RECIPES_BF16"],
    )
    for k in IDS
]
ffn = kernels[0]
norm = external(OPERATORS + "qa_norm", "incore/kernel", [IN, IO, S, S], kernel_id=14)


def core_at(words, i):
    return (words[i // 12] >> (5 * (i % 12))) & 31


@wse.orchestration
def feed_forward(
    xs: wse.TensorArray[(IO, IN, IN), wse.any_dtype, 90],
    table: IN[wse.any_dtype],
    count: UInt,
    entry: UInt,
    slot: UInt,
    capacity: UInt,
    barriers: UInt,
    cores: WORDS,
):
    if count == 0 or count > 30 or len(xs) != count * 3:
        wse.report_fatal("invalid FFN core count")
    device = wse.device_id()
    if barriers:
        for pe in range(4):
            members = wse.group_members()
            for i in range(count):
                members.append((device, core_at(cores, i), pe))
            wse.define_group(pe, members)
    with wse.launch(ffn, kernel_id=entry) as lb:
        lb.set_threads(4)
        if barriers:
            lb.set_sync_start(True)
            for pe in range(4):
                lb.add_group_id(pe)
        for i in range(count):
            lb.add_block(core=core_at(cores, i))(
                xs[3 * i], xs[3 * i + 1], xs[3 * i + 2], table, entry, device, slot, capacity
            )


def test_ffn(tmp_path):
    program = wse.Program(feed_forward, extra_kernels=kernels[1:])
    chip = program.assemble(build_dir=tmp_path, array_lengths={"xs": 90, "cores": 3})
    assert isinstance(chip, ChipCallable)
    assert tuple(program.lowered.kernels.values()) == IDS
    check_native(tmp_path)


@wse.orchestration
def qa_norm(
    buffers: wse.TensorArray[(IN, IO), wse.any_dtype, 40],
    child: Int,
    publish: UInt,
    count: UInt,
    cores: WORDS,
):
    if child < 0 or child >= 4 or count == 0 or count > 20 or len(buffers) != 2 * count:
        wse.report_fatal("invalid QA placement")
    with wse.launch(norm, threads=4) as lb:
        for b in range(count):
            rank = 4 * b + child
            lb.add_block(core=core_at(cores, b))(
                buffers[2 * b], buffers[2 * b + 1], rank, publish != 0
            )


def test_qa_norm(tmp_path):
    gen = torch.Generator().manual_seed(14)
    physical = [5, 2, 7, 3]
    packed = sum(core << (5 * i) for i, core in enumerate(physical))
    qa = torch.randn(8, 1280, generator=gen).bfloat16()
    gamma = torch.randn(1280, generator=gen).bfloat16()
    expected = torch.nn.functional.rms_norm(qa.float(), (1280,), eps=1e-6) * gamma.float()
    with wse.DeviceSession() as session:
        buffers = []
        for i, core in enumerate(physical):
            x = session.alloc_tensor(core, (8, 1280), wse.bf16)
            arena = session.alloc_tensor(core, (704,), wse.u8)
            lane = (4 * i + 1) % 10
            data = torch.zeros(704, dtype=torch.uint8)
            data[:256] = gamma[128 * lane : 128 * (lane + 1)].view(torch.uint8)
            session.copy_to(x, qa)
            session.copy_to(arena, data)
            buffers.extend([x, arena])
        session.run(qa_norm, buffers, 1, 1, len(physical), [packed, 0, 0], output_dir=tmp_path)
        for i, arena in enumerate(buffers[1::2]):
            session.copy_from(data, arena)
            actual = data[256:512].view(torch.bfloat16).float()
            row, lane = divmod(4 * i + 1, 10)
            torch.testing.assert_close(
                actual, expected[row, 128 * lane : 128 * (lane + 1)], rtol=0.008, atol=1e-6
            )
