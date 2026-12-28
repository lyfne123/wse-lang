"""TP36 decode orchestration for the resident Qwen3-1.7B compute kernel."""

from simpler.task_interface import ChipCallable
from simpler.worker import Worker

import wse

from .common import EXAMPLES, Int, S, check_native

CORES, PES, LAYERS = 36, 4, 28
HEAD, KV_HEADS, QKV_CORES = 128, 8, 32
VOCAB_TILES = 151936 // 32
BAND = CORES // PES
EMBED, QKV, ATTENTION, O_FFN_DOWN, VOCAB, LOCAL_BEST, GREEDY, PHASE_COUNT = range(8)
OUTPUT_PROJECTION, GATE_UP, DOWN = 1000, 1001, 1002
OUTPUT_COLUMN_CUTS = (0, 592, 1184, 1776, 2048)
OUTPUT_CONTEXT_RANKS = (0, 2, 4, 6, 8, 10, 12, 16, 14, 24, 20, 22, 25, 27, 28, 30)

Word = S[wse.u64]
compute = wse.extern_kernel(
    EXAMPLES / "qwen3_1_7b_decode/kernels/compute.cpp", signature=[Word] * 8, kernel_id=0
)


def output_rank(group, lane, partitioned):
    idx = group * PES + lane
    return OUTPUT_CONTEXT_RANKS[idx] if partitioned else 2 * idx


def output_table(partitioned):
    return [output_rank(g, i, partitioned) for g in range(PES) for i in range(PES)]


def rank_at(group, lane, layer):
    index = group * PES + lane
    return output_table(True)[index] if layer > 0 else output_table(False)[index]


@wse.helper
def down_placement(words, layer, group):
    word = layer * (PES // 2) + group // 2
    ranks = words[word] >> ((group % 2) * PES * 6)
    root = (4 * layer + layer % 4) % CORES
    mask = wse.u64(0)
    for lane in range(PES):
        rank = (ranks >> (lane * 6)) & 63
        if rank >= CORES:
            wse.report_fatal("invalid Down Core rank")
        mask |= 1 << ((root + rank) % CORES)
    return mask


@wse.helper
def assigned(phase, core, root, token, partition, layer, mask):
    rank = (core + CORES - root) % CORES
    if phase == EMBED:
        return VOCAB_TILES * core // CORES <= token // 32 < VOCAB_TILES * (core + 1) // CORES
    if phase == QKV:
        return rank // PES == partition
    if phase == ATTENTION:
        return rank == partition * PES
    if phase == OUTPUT_PROJECTION:
        for lane in range(PES):
            if rank == rank_at(partition, lane, layer):
                return True
        return False
    if phase == GATE_UP:
        return core // BAND == partition
    if phase == DOWN:
        return (mask & (1 << core)) != 0
    if phase == GREEDY:
        return core == root
    if phase == O_FFN_DOWN or phase == VOCAB or phase == LOCAL_BEST:
        return True
    wse.report_fatal("unknown Qwen stage")
    return False


@wse.helper
def submit_phase(context, layer, phase, head, waits):
    base, start, end, token, position, addresses, words = context
    root = (4 * layer + layer % 4) % CORES
    layered = end > start + 1
    mask = down_placement(words, layer, head) if phase == DOWN else 0
    threads = 1 if phase == LOCAL_BEST or phase == GREEDY else PES
    with wse.launch(compute, threads=threads, deps=waits) as lb:
        for core in range(CORES):
            if assigned(phase, core, root, token, head, layer, mask):
                block = (base, addresses[core], layer, phase, 2, token, position, end)
                if layered and phase == GREEDY:
                    lb.add_block(core=core, pes=[root % PES])(*block)
                else:
                    lb.add_block(core=core)(*block)
    return lb.task_id


@wse.orchestration
def decode(
    base: Word,
    start: Int,
    end: Int,
    token: Word,
    position: Word,
    first: Int,
    stop: Int,
    addresses: wse.ScalarArray[wse.u64, CORES],
    words: wse.ScalarArray[wse.u64, LAYERS * 2],
):
    if (
        wse.available_cores() < CORES
        or start < 0
        or end > LAYERS
        or start >= end
        or first < 0
        or stop > PHASE_COUNT
        or (end == start + 1 and first >= stop)
    ):
        wse.report_fatal("invalid Qwen TP36 placement or stage range")
    context = (base, start, end, token, position, addresses, words)
    prior = wse.task_list()
    if end > start + 1:
        prior.append(submit_phase(context, start, EMBED, 0, []))
        for layer in range(start, end):
            qkv = wse.task_array(KV_HEADS)
            attention = wse.task_array(KV_HEADS)
            for head in range(KV_HEADS):
                qkv[head] = submit_phase(context, layer, QKV, head, prior)
            for head in range(KV_HEADS):
                attention[head] = submit_phase(context, layer, ATTENTION, head, [qkv[head]])
            output = wse.task_array(PES)
            for group in range(PES):
                first_head = OUTPUT_COLUMN_CUTS[group] // (2 * HEAD)
                last_head = (OUTPUT_COLUMN_CUTS[group + 1] - 1) // (2 * HEAD)
                waits_attention = wse.array(wse.bool, KV_HEADS)
                waits_qkv = wse.array(wse.bool, KV_HEADS)
                if last_head - first_head == 2:
                    waits_attention[first_head + 1] = True
                else:
                    for head in range(first_head, last_head + 1):
                        waits_attention[head] = True
                # Colocated producers precede consumers sharing their PE calendar row.
                for lane in range(PES):
                    rank = rank_at(group, lane, layer)
                    if rank >= QKV_CORES:
                        continue
                    head = rank // PES
                    waits_qkv[head] = True
                    if rank % PES == 0:
                        waits_attention[head] = True
                waits = wse.task_list()
                for head in range(KV_HEADS):
                    if waits_attention[head]:
                        waits.append(attention[head])
                    elif waits_qkv[head]:
                        waits.append(qkv[head])
                output[group] = submit_phase(context, layer, OUTPUT_PROJECTION, group, waits)
            gate = wse.task_array(PES)
            for band in range(PES):
                gate[band] = submit_phase(context, layer, GATE_UP, band, output)
            prior.clear()
            for group in range(PES):
                mask = down_placement(words, layer, group)
                local_gate = wse.task_list()
                for band in range(PES):
                    if mask & (((1 << BAND) - 1) << (band * BAND)):
                        local_gate.append(gate[band])
                prior.append(submit_phase(context, layer, DOWN, group, local_gate))
        for phase in (VOCAB, LOCAL_BEST, GREEDY):
            tid = submit_phase(context, end - 1, phase, 0, prior)
            prior.clear()
            prior.append(tid)
        return

    for phase in range(first, stop):
        submitted = wse.task_list()
        if phase == QKV or phase == ATTENTION:
            match_head = phase == ATTENTION and len(prior) == KV_HEADS
            for head in range(KV_HEADS):
                if match_head:
                    submitted.append(submit_phase(context, start, phase, head, [prior[head]]))
                else:
                    submitted.append(submit_phase(context, start, phase, head, prior))
        else:
            submitted.append(submit_phase(context, start, phase, 0, prior))
        prior.clear()
        for i in range(len(submitted)):
            prior.append(submitted[i])


def test_decode_registration(tmp_path):
    program = wse.Program(decode)
    chip = program.assemble(
        build_dir=tmp_path, array_lengths={"addresses": CORES, "words": LAYERS * 2}
    )
    assert isinstance(chip, ChipCallable)
    check_native(tmp_path)
    worker = Worker(level=2, platform="wsesim", runtime="host_build_graph", device_id=0)
    try:
        worker.init()
        handle = worker.register(chip)
        worker.unregister(handle)
    finally:
        worker.close()
