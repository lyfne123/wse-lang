import textwrap

from ..types import wire_order


def _include(header: str) -> str:
    if header.startswith(("<", '"')):
        return f"#include {header}"
    return f'#include "{header}"'


def emit_kernel(kernel):
    layouts = dict.fromkeys(p.layout for p in kernel.params.values() if p.layout)
    headers = [
        "<cstdint>",
        "<cstring>",
        "<pto/pto-inst.hpp>",
        "tensor.h",
        "intrinsic.h",
        "<wse/pe_identity.h>",
        "<wse/group.h>",
        *(f"layout_{layout.__name__}.h" for layout in layouts),
        *kernel.headers,
    ]
    lines = [_include(h) for h in dict.fromkeys(headers)]
    lines += [f"using namespace {ns};" for ns in kernel.namespaces]
    typed = ["int64_t *raw_args"]
    unpack = []
    for i, name in enumerate(wire_order(kernel.params)):
        p = kernel.params[name]
        cpp = p.dtype.cpp if p.dtype else "uint8_t"
        if p.scalar:
            typed.append(f"{cpp} {name}")
            if p.dtype.floating:
                bits = f"uint{8 * p.dtype.nbytes}_t"
                unpack.extend(
                    [
                        f"const auto {name}_bits = static_cast<{bits}>(args[{i}]);",
                        f"{cpp} {name};",
                        f"std::memcpy(&{name}, &{name}_bits, sizeof({name}));",
                    ]
                )
            else:
                unpack.append(f"auto {name} = static_cast<{cpp}>(args[{i}]);")
        else:
            t = f"{name}_tensor"
            unpack.append(f"const Tensor &{t} = *reinterpret_cast<const Tensor *>(args[{i}]);")
            ptr = f"reinterpret_cast<{cpp} *>({t}.buffer.addr) + {t}.start_offset"
            if p.dtype is None:
                ptr += f" * get_element_size({t}.dtype)"
            if p.layout:
                view = f"{p.layout.__name__}View"
                typed.append(f"{view} {name}")
                unpack.append(f"{view} {name}{{{ptr}}};")
            else:
                typed.append(f"{cpp} *{name}")
                unpack.append(f"auto *{name} = {ptr};")
    args = ", ".join(["args", *wire_order(kernel.params)])
    lines += [
        "",
        f"static inline void {kernel.name}_impl({', '.join(typed)}) {{",
        *("    (void)" + arg + ";" for arg in ["raw_args", *kernel.params]),
        textwrap.indent(kernel.body.strip(), "    "),
        "}",
        "",
        'extern "C" void kernel_entry(int64_t *args) {',
        *("    " + s for s in unpack),
        f"    {kernel.name}_impl({args});",
        "}",
        "",
    ]
    return "\n".join(lines)
