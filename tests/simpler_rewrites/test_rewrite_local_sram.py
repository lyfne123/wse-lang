import numpy as np
from simpler.task_interface import CallConfig, DataType, TaskArgs, TensorArgType
from simpler.worker import Worker

import wse

from .common import IO, Int, Raw, S, external

probe = external("local_sram", "probe", [IO, IO, IO, S])


@wse.graph_config
class SramConfig:
    skew: bool


@wse.subgraph
def probe_graph(a: Raw, b: Raw, log: Raw, cfg: SramConfig):
    cores = wse.available_cores()
    for stage in range(2):
        pl = wse.placement()
        for block in range(a.shape[0]):
            pl.add(1 if cfg.skew else block % cores)
        probe.on(placement=pl)(a, b, log, stage)


@wse.orchestration
def local_sram_probe(a: Raw, b: Raw, log: Raw, mode: Int):
    cfg = SramConfig((mode & 2) != 0)
    if mode & 1:
        wse.submit_graph(probe_graph, a, b, log, config=cfg)
    else:
        probe_graph(a, b, log, config=cfg)


def test_local_sram_shape_driven_placement(tmp_path):
    chip = wse.Program(local_sram_probe).assemble(build_dir=tmp_path / "build")
    worker = Worker(level=2, platform="wsesim", runtime="host_build_graph", device_id=0)
    worker.init()
    try:
        handle = worker.register(chip)
        blocks, owner, stride = 5, 35, 2
        mem = worker.device_memory()
        bases = [mem.get_base_addr(coreid=owner), mem.get_base_addr(coreid=0)]
        addrs = [bases[0], bases[1], bases[1] + 4096]
        for native in (0, 1):
            host = [
                np.full(blocks * stride + 2, 999, np.uint64),
                np.full(blocks * stride + 2, 999, np.uint64),
                np.full(blocks * 8, 999, np.uint64),
            ]
            task = TaskArgs()
            for idx, (addr, arr) in enumerate(zip(addrs, host, strict=True)):
                worker.copy_to(addr, arr)
                task.add_tensor(
                    addr.tensor(
                        shapes=(blocks,) if idx < 2 else (arr.size,),
                        dtype=DataType.UINT64,
                        strides=(stride,) if idx < 2 else (1,),
                        byte_offset=8 if idx < 2 else 0,
                    ),
                    TensorArgType.INOUT,
                )
            task.add_scalar(native)
            cfg = CallConfig()
            cfg.output_prefix = str(tmp_path / f"run_{native}")
            worker.run(handle, task, cfg)
            for addr, arr in zip(addrs, host, strict=True):
                worker.copy_from(arr, addr)
            for idx in range(2):
                expected = np.full(blocks * stride + 2, 999, np.uint64)
                for blk in range(blocks):
                    expected[1 + blk * stride] = 100 + idx + blk
                np.testing.assert_array_equal(host[idx], expected)
            rows = host[2].reshape(blocks, 2, 4).tolist()
            assert rows == [[[owner, 0, blk, 0]] * 2 for blk in range(blocks)]
        worker.unregister(handle)
    finally:
        worker.close()
