#pragma once

#include <nlohmann/json.hpp>
#include <string>

namespace kev {

inline std::string noul_letter_choices(const nlohmann::ordered_json & criteria, bool reversed = false) {
    std::string choices;
    for (int i = 0; i < 2; ++i) {
        const bool is_true = (i == 0) == reversed;
        const char * key = is_true ? "true" : "false";
        choices += i == 0 ? "A: " : "\nB: ";
        std::string description;
        if (criteria.contains(key) && !criteria[key].is_null()) {
            const auto & value = criteria[key];
            description = value.is_string()
                ? value.get<std::string>() : nlohmann::json(value).dump();
        }
        choices += description.empty() ? (is_true ? "yes" : "no") : description;
    }
    return choices;
}

inline int noul_letter_index(int semantic_index, bool reversed) {
    return reversed ? 1 - semantic_index : semantic_index;
}

} // namespace kev
