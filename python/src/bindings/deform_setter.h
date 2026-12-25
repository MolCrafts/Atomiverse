/// @file deform_setter.h
/// @brief Shared Python MD.set_deform validation and phase registration.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/stage.h"

namespace ATV::python {

template <class Deform, class Driver>
void register_deform(Driver& driver, const std::string& mode, double rate,
                     double dt, int axis) {
    if (mode != "erate" && mode != "trate")
        throw std::invalid_argument("set_deform: mode must be erate or trate");
    if (!std::isfinite(rate))
        throw std::invalid_argument("set_deform: rate must be finite");
    if (!std::isfinite(dt) || dt <= 0.0)
        throw std::invalid_argument(
            "set_deform: dt must be finite and positive");
    if (axis < 0 || axis > 2)
        throw std::invalid_argument("set_deform: axis must be 0, 1 or 2");
    const auto law =
        mode == "erate" ? Deform::Mode::erate : Deform::Mode::trate;
    driver.on(ATV::md::Phase::initial_integrate)
        .add(Deform{law, rate, dt, axis}, 200);
}

} // namespace ATV::python
