// Header-only C/CUDA/MACA operator harness probes (karsi-op-contract/v1).
// Guards against two field defects:
//   1. f32->f16 round-to-nearest-even exponent carry corruption (using '|' instead of '+'
//      when mantissa 0x7fe000 + 0x1000 overflows into the exponent bit, turning 1.0f-eps into 0.5f).
//   2. Unified/paged KV-cache (-kvu) masked slot-recycling NaN holes triggering IEEE-754
//      0.0 * NaN = NaN inside FP16/BF16 Matrix Core P @ V kernels.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

static inline uint16_t karsi_f32_to_f16_rn(float val) {
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp32 = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | (mant ? 0x7FFFu : 0x7C00u));
    }
    if (exp32 <= 0) {
        if (exp32 < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp32);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t odd = (mant >> shift) & 1u;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t sub = mant >> shift;
        if (rem > half_bit || (rem == half_bit && odd != 0u)) {
            sub += 1u;
        }
        return static_cast<uint16_t>(sign + sub);
    }
    if (exp32 >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t odd = (mant >> 13) & 1u;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t rounded_mant = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && odd != 0u)) {
        rounded_mant += 1u;
    }
    // Critical: use '+' (NOT '|') so mantissa overflow (0x400) carries cleanly into exponent!
    const uint32_t packed = (static_cast<uint32_t>(exp32) << 10) + rounded_mant;
    if (packed >= 0x7C00u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | packed);
}

// Fill masked-out / inactive KV-cache half-precision slots with quiet NaN (0x7FFF) in T1-micro
// checks so any kernel computing 0.0 * V_masked without skipping/sanitizing fails immediately.
static inline void karsi_poison_f16_nan_holes(uint16_t* dst, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = 0x7FFFu;
    }
}

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MACA__) || defined(__MACACC__)
// Sanitize packed half2 raw bits on partially masked tiles before feeding FP16 Matrix Core P @ V:
// maps any Inf/NaN half lane ((bits & 0x7C00) == 0x7C00) to +0.0 without branches.
__device__ __forceinline__ uint32_t karsi_sanitize_half2_finite_bits(uint32_t h2_bits) {
    const uint32_t lo_nonfinite = ((h2_bits & 0x7C00u) == 0x7C00u) ? 0xFFFFu : 0u;
    const uint32_t hi_nonfinite = ((h2_bits & 0x7C000000u) == 0x7C000000u) ? 0xFFFF0000u : 0u;
    return h2_bits & ~(lo_nonfinite | hi_nonfinite);
}
#endif
