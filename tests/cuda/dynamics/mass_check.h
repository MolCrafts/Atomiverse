/// @file tests/cuda/dynamics/mass_check.h
/// @brief The host-Frame mass check that every CUDA component dividing by a
///        mass makes before the upload (`cuda::Component::check_frame`).
#pragma once

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/component/component.cuh"

namespace atv_test::dynamics {

/// @param component Component under test; needs no device.
/// @param accepts_sites Whether it accepts the zero mass of a virtual site.
inline void expect_mass_check(const ATV::cuda::Component& component,
                              bool accepts_sites) {
    using ATV::kAtom_mass;
    ATV::cpu::Frame frame(2);
    frame.span(kAtom_mass)[0] = 1;
    for (double mass : {0., -1., std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity()}) {
        frame.span(kAtom_mass)[1] = mass;
        EXPECT_THROW(component.check_frame(frame, 0), std::invalid_argument)
            << mass;
    }
    frame.span(kAtom_mass)[1] = 0;
    if (accepts_sites)
        EXPECT_NO_THROW(component.check_frame(frame, 1));
    else
        EXPECT_THROW(component.check_frame(frame, 1), std::invalid_argument);
    frame.span(kAtom_mass)[1] = 2;
    EXPECT_NO_THROW(component.check_frame(frame, 0));
}

} // namespace atv_test::dynamics
