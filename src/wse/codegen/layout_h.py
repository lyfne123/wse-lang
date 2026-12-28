from ..types import identifier


def emit_layout(cls, namespace):
    ns = identifier(namespace or f"{cls.__name__}_layout")
    lines = ["#pragma once", "#include <cstdint>", "", f"namespace {ns} {{"]
    for name, item in cls.fields.items():
        lines += [
            f"inline constexpr uint64_t {name}_offset = {item.offset};",
            f"inline constexpr uint64_t {name}_bytes = {item.nbytes};",
        ]
    lines += [
        f"inline constexpr uint64_t TotalBytes = {cls.total_bytes};",
        "}",
        "",
        f"struct {cls.__name__}View {{",
        "    uint8_t *base;",
    ]
    for name, item in cls.fields.items():
        cpp = item.dtype.cpp
        lines += [
            f"    {cpp} *{name}() const {{",
            f"        return reinterpret_cast<{cpp} *>(base + {ns}::{name}_offset);",
            "    }",
        ]
    return "\n".join([*lines, "};", ""])
