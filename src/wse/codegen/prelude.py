_PREAMBLE = """#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
#include <deque>
#include <algorithm>
#include "orchestration_api.h"

template<class T> static inline uint64_t wse_pack(T value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(value));
    return bits;
}
"""
# The host compiler can be older than the GCC 15 used for LINX. Use float
# arithmetic for BF16 and convert only at the two scalar ABI boundaries.
_HALF = """
#if defined(__aarch64__) && defined(__GNUC__) && __GNUC__ < 13 && !defined(__clang__)
using wse_half = __fp16;
#else
using wse_half = _Float16;
#endif
"""
_BFLOAT = """
static inline float wse_from_bf16(uint32_t bits) {
    bits <<= 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
static inline uint64_t wse_to_bf16(float value) {
    uint32_t bits = wse_pack(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (bits + 0x7fffU + ((bits >> 16) & 1)) >> 16;
}
"""
_DIVISION = """
static inline int64_t wse_divmod(int64_t x, int64_t y, bool remainder) {
    if (!y || (x == INT64_MIN && y == -1)) {
        rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "invalid integer division");
        return 0;
    }
    auto r = x % y;
    bool adjust = r && ((r < 0) != (y < 0));
    return remainder ? (adjust ? r + y : r) : x / y - adjust;
}
"""

_COMPARE = """
static inline int wse_compare(int64_t x, uint64_t y) {
    if (x < 0) return -1;
    const auto u = static_cast<uint64_t>(x);
    return (u > y) - (u < y);
}
"""
