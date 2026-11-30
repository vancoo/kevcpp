#include "kev_noul_letter.h"

#include <iostream>
#include <string>

int main() {
    using nlohmann::ordered_json;
    struct Test { ordered_json criteria; std::string expected; };
    const Test tests[] = {
        {ordered_json::object(), "A: no\nB: yes"},
        {{{"true", "allowed"}, {"false", "denied"}}, "A: denied\nB: allowed"},
        {{{"false", "denied"}, {"true", "allowed"}}, "A: denied\nB: allowed"},
        {{{"true", "allowed"}}, "A: no\nB: allowed"},
        {{{"false", "denied"}, {"true", nullptr}}, "A: denied\nB: yes"},
        {{{"false", ""}, {"true", nullptr}}, "A: no\nB: yes"},
        {{{"false", {{"z", 1}, {"a", 2}}}}, "A: {\"a\":2,\"z\":1}\nB: yes"},
    };
    for (const auto & test : tests) {
        const std::string actual = kev::noul_letter_choices(test.criteria);
        if (actual != test.expected) {
            std::cerr << "Expected: " << test.expected << "\nActual: " << actual << '\n';
            return 1;
        }
    }
    const auto both = ordered_json::parse(R"({"false":"denied","true":"allowed"})");
    if (kev::noul_letter_choices(both, true) != "A: allowed\nB: denied" ||
        kev::noul_letter_choices(ordered_json::object(), true) != "A: yes\nB: no" ||
        kev::noul_letter_index(0, true) != 1 || kev::noul_letter_index(1, true) != 0 ||
        kev::noul_letter_index(0, false) != 0 || kev::noul_letter_index(1, false) != 1) {
        std::cerr << "Reversed choices or semantic index mapping failed\n";
        return 1;
    }
    std::cout << "noul letter choices and mapping tests passed\n";
    return 0;
}
