#pragma once

#include <pybind11/pybind11.h>
#include <limits>
#include <optional>
#include <utility>

namespace py = pybind11;

namespace pynetim_bind {

inline std::optional<unsigned int> get_valid_seed(py::object seed_obj) {
    if (seed_obj.is_none()) {
        try {
            py::module_ random_module = py::module_::import("pynetim.random");
            py::object global_seed = random_module.attr("get_random_seed")();
            if (!global_seed.is_none()) {
                seed_obj = global_seed;
            }
        } catch (...) {
            return std::nullopt;
        }
        if (seed_obj.is_none()) {
            return std::nullopt;
        }
    }

    if (!py::isinstance<py::int_>(seed_obj) || py::isinstance<py::bool_>(seed_obj)) {
        throw py::type_error("random_seed must be a non-negative integer or None");
    }
    long long value = py::cast<long long>(seed_obj);
    if (value < 0) {
        throw py::value_error("random_seed must be a non-negative integer");
    }
    if (value > static_cast<long long>(std::numeric_limits<unsigned int>::max())) {
        throw py::value_error("random_seed is out of the 32-bit unsigned integer range");
    }
    return static_cast<unsigned int>(value);
}

inline std::pair<bool, unsigned int> resolve_random_seed(py::object seed_obj) {
    auto seed = get_valid_seed(seed_obj);
    if (seed.has_value()) {
        return {false, seed.value()};
    }
    return {true, 0};
}

inline std::optional<int> resolve_random_seed_opt(py::object seed_obj) {
    auto seed = get_valid_seed(seed_obj);
    if (!seed.has_value()) {
        return std::nullopt;
    }
    if (seed.value() > static_cast<unsigned int>(std::numeric_limits<int>::max())) {
        throw py::value_error("random_seed is out of the int range");
    }
    return static_cast<int>(seed.value());
}

}
