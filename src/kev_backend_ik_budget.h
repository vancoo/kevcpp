#pragma once

#include <cstdint>

namespace kev_ik {
enum class BudgetCheck { ok, init_failed, error };

// Successful probes must retain a context only when keep is true and it fits.
template<typename Probe>
BudgetCheck select_budget(uint32_t upper, uint64_t limit, Probe probe, uint32_t & selected, uint64_t & bytes) {
    selected = 0;
    bool init_failed = false;
    while (upper) {
        uint32_t lo = 0, hi = upper;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo + 1) / 2;
            const BudgetCheck result = probe(mid, false, bytes);
            if (result == BudgetCheck::error) return result;
            if (result == BudgetCheck::init_failed) init_failed = true;
            if (result == BudgetCheck::ok && bytes <= limit) lo = mid;
            else hi = mid - 1;
        }
        if (!lo) break;
        const BudgetCheck result = probe(lo, true, bytes);
        if (result == BudgetCheck::error) return result;
        if (result == BudgetCheck::ok && bytes <= limit) {
            selected = lo;
            return BudgetCheck::ok;
        }
        if (result == BudgetCheck::init_failed) init_failed = true;
        upper = lo - 1;
    }
    return init_failed ? BudgetCheck::init_failed : BudgetCheck::ok;
}
} // namespace kev_ik
