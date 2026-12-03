int cpu_level() {
    int r[4] = {};
    __cpuid(r, 0);
    const unsigned max_leaf = static_cast<unsigned>(r[0]);
    if (max_leaf < 7) return 0;
    __cpuidex(r, 1, 0);
    const unsigned ecx1 = static_cast<unsigned>(r[2]);
    unsigned long long xcr0 = 0;
    if ((ecx1 & ((1u << 26) | (1u << 27))) == ((1u << 26) | (1u << 27))) xcr0 = _xgetbv(0);
    __cpuidex(r, 7, 0);
    const unsigned ebx7 = static_cast<unsigned>(r[1]);
    __cpuid(r, static_cast<int>(0x80000000u));
    const unsigned max_extended = static_cast<unsigned>(r[0]);
    unsigned ecx_extended = 0;
    if (max_extended >= 0x80000001u) {
        __cpuid(r, static_cast<int>(0x80000001u));
        ecx_extended = static_cast<unsigned>(r[2]);
    }
    return kev_cpu_feature_level(max_leaf, ecx1, ebx7, max_extended, ecx_extended, xcr0);
}
