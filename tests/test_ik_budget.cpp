#include "../src/kev_backend_ik_budget.h"
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using kev_ik::BudgetCheck;
    uint32_t selected = 0;
    uint64_t bytes = 0;
    std::vector<uint32_t> attempts;
    auto smaller_only = [&](uint32_t units, bool, uint64_t & size) {
        attempts.push_back(units);
        size = units * 10;
        return units > 3 ? BudgetCheck::init_failed : BudgetCheck::ok;
    };
    CHECK(kev_ik::select_budget(8, 100, smaller_only, selected, bytes) == BudgetCheck::ok);
    CHECK(selected == 3 && bytes == 30 && attempts.front() == 4 && attempts.back() == 3);
    auto always_fail = [](uint32_t, bool, uint64_t &) { return BudgetCheck::init_failed; };
    CHECK(kev_ik::select_budget(8, 100, always_fail, selected, bytes) == BudgetCheck::init_failed && selected == 0);
    auto too_large = [](uint32_t units, bool, uint64_t & size) { size = units * 10; return BudgetCheck::ok; };
    CHECK(kev_ik::select_budget(8, 5, too_large, selected, bytes) == BudgetCheck::ok && selected == 0);
    auto measurement_error = [](uint32_t, bool, uint64_t &) { return BudgetCheck::error; };
    CHECK(kev_ik::select_budget(8, 100, measurement_error, selected, bytes) == BudgetCheck::error && selected == 0);
    bool failed_final = false;
    auto final_failure = [&](uint32_t units, bool keep, uint64_t & size) {
        size = units * 10;
        if (keep && !failed_final) { failed_final = true; return BudgetCheck::init_failed; }
        return BudgetCheck::ok;
    };
    CHECK(kev_ik::select_budget(8, 100, final_failure, selected, bytes) == BudgetCheck::ok);
    CHECK(failed_final && selected == 7 && bytes == 70);
    auto final_error = [](uint32_t units, bool keep, uint64_t & size) {
        size = units * 10;
        return keep ? BudgetCheck::error : BudgetCheck::ok;
    };
    CHECK(kev_ik::select_budget(8, 100, final_error, selected, bytes) == BudgetCheck::error && selected == 0);
    return 0;
}
