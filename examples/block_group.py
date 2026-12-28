"""Two explicitly ordered PEs exchange values across eight barrier generations."""

from pathlib import Path

import numpy as np

import wse


@wse.kernel
def exchange(data: wse.InOut[wse.u32]):
    """
    auto block = wse::init_block_group(raw_args);
    for (uint32_t generation = 1; generation <= 8; ++generation) {
        auto *row = data + (generation - 1) * 4;
        row[block.rank()] = 10 * generation + get_pe_id();
        block.sync();
        row[2 + block.rank()] = row[0] + row[1];
        block.sync();
    }
    """


@wse.orchestration
def graph(data: wse.InOut[wse.u32]):
    exchange.on(core=2, pes=[3, 2])(data)


program = wse.Program(graph)


def run(output_dir: Path = Path("output/block_group")) -> np.ndarray:
    result = np.empty((8, 4), dtype=np.uint32)
    with wse.DeviceSession() as session:
        data = session.alloc_tensor(2, result.shape, wse.u32)
        session.run(program, data, output_dir=output_dir)
        session.copy_from(result, data)
    return result


if __name__ == "__main__":
    print(run())
