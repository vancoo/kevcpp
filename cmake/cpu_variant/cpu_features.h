#pragma once

// MSVC may emit instructions associated with /arch beyond vector operations.
// Require the full conservative Haswell feature set plus OS vector state.
constexpr int kev_cpu_feature_level(unsigned max_leaf, unsigned ecx1, unsigned ebx7,
                                    unsigned max_extended, unsigned ecx_extended,
                                    unsigned long long xcr0) {
    constexpr unsigned ecx_required = (1u << 0) | (1u << 9) | (1u << 12) |
        (1u << 19) | (1u << 20) | (1u << 22) | (1u << 23) |
        (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
    constexpr unsigned ebx_required = (1u << 3) | (1u << 5) | (1u << 8);
    constexpr unsigned avx512 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    if (max_leaf < 7 || max_extended < 0x80000001u || !(ecx_extended & (1u << 5)) ||
        (ecx1 & ecx_required) != ecx_required || (ebx7 & ebx_required) != ebx_required ||
        (xcr0 & 6) != 6) return 0;
    return (ebx7 & avx512) == avx512 && (xcr0 & 0xe6) == 0xe6 ? 2 : 1;
}
