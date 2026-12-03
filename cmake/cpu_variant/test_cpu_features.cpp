#include "cpu_features.h"

int main() {
    constexpr unsigned ecx = (1u << 0) | (1u << 9) | (1u << 12) | (1u << 19) |
        (1u << 20) | (1u << 22) | (1u << 23) | (1u << 26) | (1u << 27) |
        (1u << 28) | (1u << 29);
    constexpr unsigned ebx = (1u << 3) | (1u << 5) | (1u << 8);
    constexpr unsigned avx512 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    constexpr unsigned extended = 0x80000001u;
    if (kev_cpu_feature_level(7, ecx, ebx | avx512, extended, 1u << 5, 0xe6) != 2) return 1;
    if (kev_cpu_feature_level(7, ecx, ebx | avx512, extended, 1u << 5, 6) != 1) return 2;
    for (unsigned bit = 0; bit < 32; ++bit) {
        if ((ecx & (1u << bit)) && kev_cpu_feature_level(7, ecx & ~(1u << bit), ebx, extended, 1u << 5, 6) != 0) return 3;
        if ((ebx & (1u << bit)) && kev_cpu_feature_level(7, ecx, ebx & ~(1u << bit), extended, 1u << 5, 6) != 0) return 4;
        if ((avx512 & (1u << bit)) && kev_cpu_feature_level(7, ecx, ebx | (avx512 & ~(1u << bit)), extended, 1u << 5, 0xe6) != 1) return 5;
    }
    if (kev_cpu_feature_level(6, ecx, ebx, extended, 1u << 5, 6) != 0 ||
        kev_cpu_feature_level(7, ecx, ebx, 0x80000000u, 1u << 5, 6) != 0 ||
        kev_cpu_feature_level(7, ecx, ebx, extended, 0, 6) != 0 ||
        kev_cpu_feature_level(7, ecx, ebx, extended, 1u << 5, 2) != 0) return 6;
    return 0;
}
