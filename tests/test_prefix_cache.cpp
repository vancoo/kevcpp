#include "../src/kev_prefix.h"

#include <cstdlib>
#include <iostream>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(1); }
}

int main() {
    kev::PrefixLRU cache(3, 2);
    auto a = cache.lookup({1, 2, 3, 9}, 1);
    check(!a.hit && a.evict_seq == 2, "first allocation");
    cache.register_({1, 2, 3}, a.evict_seq);
    auto b = cache.lookup({4, 5, 6, 9}, 1);
    cache.register_({4, 5, 6}, b.evict_seq);
    auto c = cache.lookup({7, 8, 9, 0}, 1);
    cache.register_({7, 8, 9}, c.evict_seq);
    check(b.evict_seq == 3 && c.evict_seq == 4, "distinct allocations");
    check(cache.lookup({1, 2, 3, 0}, 1).seq == 2, "whole checkpoint hit");
    check(!cache.lookup({1, 2, 3}, 1).hit, "must leave one token");
    // The previous miss evicts seq 3, then invalidating seq 2 leaves holes.
    cache.invalidate(2);
    auto hole = cache.lookup({11, 12}, 1);
    check(hole.evict_seq == 2, "allocate actual free slot, not entries size");
    cache.register_({11}, hole.evict_seq);
    auto hole2 = cache.lookup({13, 14}, 1);
    check(hole2.evict_seq == 3, "second free slot does not duplicate live seq");
    cache.register_({13}, hole2.evict_seq);
    check(cache.lookup({7, 8, 0}, 1).hit == false, "cannot truncate recurrent checkpoint");
    const auto stats = cache.snapshot();
    check(stats.capacity == 3 && stats.cached_prefixes == 2 && stats.hits == 1 &&
          stats.lookups == stats.hits + stats.misses && stats.evictions == 2,
          "snapshot counters and eviction");
    std::cout << "prefix LRU tests passed\n";
}
