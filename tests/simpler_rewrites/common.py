"""Execute native rewrites using the matching installed simpler checkout."""

import json
import subprocess
from contextlib import contextmanager

import numpy as np
from simpler.task_interface import CallConfig, TaskArgs, TensorArgType
from simpler.worker import Worker
from simpler_setup.environment import PROJECT_ROOT

import wse

ROOT = PROJECT_ROOT / "tests/st/wse/host_build_graph"
EXAMPLES = PROJECT_ROOT / "examples/wse/host_build_graph"
IN, OUT, IO, S = wse.In, wse.Out, wse.InOut, wse.Scalar
UInt = S[wse.u32]
Int = S[wse.i64]
Raw = IO[wse.any_dtype]
READ, WRITE, RW = TensorArgType.INPUT, TensorArgType.OUTPUT_EXISTING, TensorArgType.INOUT


def external(case, name, signature, **options):
    return wse.extern_kernel(
        ROOT / case / "kernels" / f"{name}.cpp", signature=signature, **options
    )


def events(path):
    return [json.loads(s) for s in (path / "wse_events.jsonl").read_text().splitlines()]


def run(entry, path, buffers, *scalars):
    with wse.DeviceSession() as session:
        slots = []
        for core, host, dtype in buffers:
            slot = session.alloc_tensor(core, tuple(host.shape), dtype)
            session.copy_to(slot, host)
            slots.append(slot)
        session.run(entry, *slots, *scalars, output_dir=path)
        for slot, (_, host, _) in zip(slots, buffers):
            session.copy_from(host, slot)


@contextmanager
def devices(*entries):
    worker = Worker(
        level=3, platform="wsesim", runtime="host_build_graph", device_ids=(0, 1), num_sub_workers=0
    )
    try:
        handles = [worker.register(wse.Program(entry).assemble()) for entry in entries]
        worker.init()
        yield worker, *handles
    finally:
        worker.close()


def transfer(worker, address, array, *, read=False):
    host = worker.create_buffer(array.nbytes)
    try:
        if read:
            worker.copy_from(host, address)
            array[...] = np.frombuffer(host.shm.buf, array.dtype).reshape(array.shape)
        else:
            host.shm.buf[:] = array.tobytes()
            worker.copy_to(address, host)
    finally:
        worker.release_buffer(host)
    return array


def args(tensors, *scalars):
    task = TaskArgs()
    for address, shape, dtype, tag in tensors:
        task.add_tensor(address.tensor(shapes=shape, dtype=dtype.data_type), tag)
    for value in scalars:
        task.add_scalar(value)
    return task


def config(path):
    cfg = CallConfig()
    cfg.output_prefix = str(path)
    return cfg


def group_run(worker, entry, tasks, path):
    def root(orch, _args, _config):
        orch.submit_next_level_group(entry, tasks, config(path), workers=[0, 1])

    worker.submit(root).wait(timeout=90)


def check_native(path):
    libs = list(path.glob("*.so"))
    assert len(libs) == 2
    for lib in libs:
        assert lib.read_bytes().startswith(b"\x7fELF")
        dynamic = subprocess.check_output(["readelf", "-d", lib], text=True)
        assert "libpython" not in dynamic
        symbols = subprocess.check_output(["nm", "-D", "--defined-only", lib], text=True)
        names = {line.split()[-1] for line in symbols.splitlines()}
        expected = (
            {"aicpu_orchestration_config", "aicpu_orchestration_entry"}
            if ".orch_" in lib.name
            else {"kernel_entry"}
        )
        assert expected <= names
