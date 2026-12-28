# wse

A standalone Python front end for the `simpler` WSE simulator. It uses
`simpler` and `simpler_setup` directly and has no Ascend PyPTO dependency.
Python builds and launches the program. On `wsesim`, the host runs native
C++ orchestration and simulated PEs execute native LINX kernels. Neither
generated entry point calls Python.

## Run the examples

From the repository root in an active `wsesim` Python environment (with `simpler`, `simpler_setup`, and `g++-15` available), install and run:

```bash
pip install --no-build-isolation --no-deps -e .
python examples/vector_dag.py
python examples/block_group.py
python examples/qa_norm.py
```

The package targets Python 3.10+. Building requires an installed WSE-enabled
`simpler` runtime, its matching `simpler_setup` tools, a prepared PTO-ISA
checkout (prepared automatically if missing) and GCC 15 for LINX. Examples use NumPy and CPU Torch. Each example
writes its simulation records under `output/`.

## Write a program

Put decorated functions in a Python file so the compiler can read their source.

```python
import numpy as np
import wse


@wse.kernel
def fill(dst: wse.Out[wse.f32], value: wse.Scalar[wse.f32]):
    """dst[0] = value;"""


@wse.orchestration
def graph(dst: wse.Out[wse.f32], value: wse.Scalar[wse.f32]):
    fill.on(core=2)(dst, value)


program = wse.Program(graph)
print(program.emit_sources()["orchestration.cpp"])
with wse.DeviceSession() as session:
    dst = session.alloc_tensor(2, (1,), wse.f32)
    session.run(program, dst, 1.25, output_dir="output/fill")
    result = np.empty(1, dtype=np.float32)
    session.copy_from(result, dst)
    assert result.item() == 1.25
```

- **Kernels** use C++ bodies supplied as docstrings, returned string literals,
  `cpp_body=`, or a file of statements via `cpp_source=`. The generated
  `kernel_entry` unpacks typed pointers, layout views and scalar bits.
  The body can call `wse::init_block_group(raw_args)`, `get_pe_id()` and
  `get_core_id()`. Tensor shapes are the kernel author's responsibility.
- **Orchestration** evaluates static Python expressions and helpers when
  lowering. Use trusted code, since Python calls can run at compile time.
  A static condition selects a single branch. Iterating over Python lists or
  tuples unrolls the loop. A `range` with runtime bounds or a runtime body
  produces a C++ loop. Use `tuple(range(n))` to explicitly unroll a static
  range. Helpers that take runtime arguments are interpreted in an isolated
  scope. Mark a helper with `@wse.helper` to inline even with constant inputs.
- **SRAM** allocations advance a separate aligned cursor on each core.
  A `SramStruct` defines the host slices and generated C++ accessors together.
  See [qa_norm.py](examples/qa_norm.py) for `arena["qa"]` on the host and
  `arena.qa()` in C++. Copies transfer the exact byte extent of the view.
  Use contiguous CPU tensors, NumPy arrays or byte buffers. Downloads need
  writable storage. Allocations expire when the session closes.

## From Python to a native callable

1. `src/wse/frontend` captures decorators and interprets the Python AST.
   `entry.lower()` returns an `OrchModule` with structured expressions, control
   flow, launches, graph calls and a kernel table.
2. `src/wse/codegen` directly emits C++17 from this IR. Run
   `program.emit_sources()` to inspect the orchestration, typed wrappers and
   SRAM layout headers. There are no optimization passes.
3. `src/wse/assemble` compiles with simpler's `KernelCompiler`. Use
   `program.compile(build_dir="build", dump_dir="build/src")` to retain
   native products and generated sources. `program.assemble()` returns the
   same `ChipCallable` as `program.compile().chip_callable`.

For an existing translation unit that exports `kernel_entry`, use its original
path. The compiler resolves relative includes there. An explicit signature
documents the ABI and enables argument checking. If omitted, the first call
sets the argument directions. Use typed scalar slots for a specific floating
point encoding. A raw `Scalar` uses the argument's dtype.

```python
from simpler.worker import Worker
from simpler_setup.environment import PROJECT_ROOT

kernels = PROJECT_ROOT / "tests/st/wse/host_build_graph/groups/kernels"
block = wse.extern_kernel(kernels / "block.cpp", signature=[wse.InOut], kernel_id=0)


@wse.orchestration
def selected(dst: wse.InOut[wse.u32]):
    block.on(core=2, pes=[3, 2])(dst)


chip = wse.Program(selected).assemble()
worker = Worker(level=2, platform="wsesim", runtime="host_build_graph", device_id=0)
try:
    worker.init()
    handle = worker.register(chip)
    # Invoke with worker.run(handle, task_args, call_config).
    worker.unregister(handle)
finally:
    worker.close()
```

For level 3, register the callable before initialization and submit through
`submit_next_level` or `submit_next_level_group` inside the root function.
See the [two-device tests](tests/simpler_rewrites/test_rewrite_shared_gm_and_sync.py).
`DeviceSession` is an optional level-2 convenience for allocations, transfers
and lazy registration. Its `run` accepts `enable_dep_gen=True` and
`enable_chip_swimlane=2` for diagnostics.

### Launches and dependencies

- Use `kernel.on(core=...)` for one block or `placement=[(2, [2, 3]), (6, [2, 3])]`
  for blocks sharing task arguments. A `wse.placement()` builder accepts
  `.add(core, pes=[...])` inside runtime loops.
- For per-block arguments, use `with wse.spmd(count=n, threads=4) as b`
  with a single `kernel.block(core=...)(...)`, or
  `with wse.launch(kernel, threads=4) as lb` and call
  `lb.add_block(core=...)(...)` conditionally. Dynamic launches retain block
  arguments and local tensor views in deques until submission. Use
  `extra_kernels=` on `Program` for additional IDs selected by a runtime
  `kernel_id=` expression. Matching source, flags, includes and core type
  share a compiled image.
- Pass `deps=[tid]`, a `wse.task_list()` or a `wse.task_array(n)`. A
  shared launch returns a task ID. A builder exposes `lb.task_id` after
  the block. SPMD supports `as (b, handle)` or `wse.last_task()`.
  `wse.dummy_task(deps=...)` creates a control edge.
- Use `wse.no_dep(x)` for an untracked argument or `wse.manual_dep(x)`
  for a local tensor copy. `as_input`, `as_inout` and `as_output` override
  the direction at a call site. Tensor methods `.slice(dim, start, end)`
  and `.view(shape, offsets, manual_dep=True)` preserve the native geometry.
- `wse.submit_graph(sub, *args, config=cfg)` records or replays a
  `@wse.subgraph`. Inspect `.recording`, `.has_error` and `.task_id`.
  A direct call executes the same body without recording. Graph scalars
  forward to kernels as inherited slots. Put values that control recording
  in a `@wse.graph_config` so the graph cache keys include them.
  See [predicates and graphs](tests/simpler_rewrites/test_rewrite_predicate_and_graph.py).

### Array ABI

Use `program.compile(count=4)` for a single array or
`array_lengths={"xs": 3, "ys": 2}` for multiple arrays. `DeviceSession.run`
infers lengths from lists and tuples. Tensor slots precede scalar slots.

- `TensorArray[In, any_dtype, 8]` accepts raw tensors. `SramArray` carries
  a layout. Repeating records such as `TensorArray[(In, InOut), any_dtype, 40]`
  use the total number of slots as the length. The last tensor array consumes
  the remaining tensor slots. Earlier tensor array lengths follow the user
  scalar slots in declaration order.
- `ScalarArray[u64, 36]` carries packed words or addresses. The last scalar
  array consumes the remaining user scalar slots. Earlier scalar lengths
  specialize the native source, preserving the original scalar ABI without
  additional words. Pass the same `array_lengths=` to `emit_sources` to
  inspect a specific specialization. Otherwise earlier scalar arrays use
  their declared maxima.
- Local storage uses `wse.array(dtype, size, init=0)`. Constant sizes emit
  `std::array` and runtime sizes emit `std::vector`.

## Verify

```bash
pytest tests/ut -v
pytest tests/e2e -v
pytest tests/simpler_rewrites -v
ruff check .
ruff format --check .
```


The [rewrite suite](tests/simpler_rewrites/) uses the installed runtime's
unmodified incore sources. It runs the simulator cases on L2 and L3, checks
the DSv4.1 FFN images, and compiles and registers the full Qwen3 decode
orchestration. The FFN and Qwen3 checks require no model weights.
