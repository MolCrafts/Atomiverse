/// @file tests/cpu/gpw/internal/d2_helpers.h
#pragma once
#include "atomiverse/cpu/gpw/internal/periodic_d2.h"
#include <cmath>
#include <gtest/gtest.h>

namespace atv_test
{
template <class Evaluate>
void check_d2_cutoff(Evaluate evaluate)
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(5);
    for (int i = 0; i < 2; ++i)
        frame.span(kAtom_atomic_number)[i] = 1;
    const pw::D2 model{0.75, units::kAngstromInBohr, {{1, {5, 1.9}}}};
    auto x = frame.span(kAtom_x);
    for (StorageReal origin : {1, 2, 4, 7})
    {
        SCOPED_TRACE(origin);
        x[0] = origin;
        const StorageReal end = origin + 1;
        x[1] = end;
        EXPECT_NEAR(evaluate(frame, model), -1.7707651014483483e-6, 1e-18);
        x[1] = std::nextafter(end, origin);
        EXPECT_LT(evaluate(frame, model), 0);
        x[1] = std::nextafter(end, end + StorageReal{1});
        EXPECT_EQ(evaluate(frame, model), 0);
    }
}

template <class Evaluate>
void check_d2_overflow(Evaluate evaluate)
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::orthorhombic(5, 6, 7);
    for (int i = 0; i < 2; ++i)
        frame.span(kAtom_atomic_number)[i] = 8;
    // The scaled coefficient and self images are finite, but the close
    // pair overflows even after damping.
    frame.span(kAtom_x)[1] = 0.001;
    const pw::D2 model{1, 14, {{8, {1e305, 2.5}}}};
    EXPECT_THROW(evaluate(frame, model), std::runtime_error);
}
} // namespace atv_test
