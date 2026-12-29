/// @file tests/cuda/open_space_helpers.h
/// @brief A water molecule across the cell face, for terms in open space.
#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "cuda/precision_helpers.h"

#include <cmath>
#include <gtest/gtest.h>

namespace atv_test
{

/// @brief Water with atom 2 at negative x in a 32 Å cube.
/// @param wrapped Put atom 2 back into the cell and count its image, as the
///        integrators do. All coordinates are binary fractions, so the wrap is
///        exact in single precision too.
/// @return Frame with tags, types, masses, charges and atomic numbers.
inline ATV::cpu::Frame water_across_face(bool wrapped)
{
    using namespace ATV;
    constexpr double box = 32;
    constexpr double x[] = {0.125, 0.875, -0.625};
    constexpr double y[] = {16, 16.625, 16.5625};
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(box);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = i ? 1 : 0;
        frame.span(kAtom_mass)[i] = i ? 1.008 : 15.999;
        frame.span(kAtom_charge)[i] = i ? 0.4 : -0.8;
        frame.span(kAtom_atomic_number)[i] = i ? 1 : 8;
        frame.span(kAtom_x)[i] = x[i];
        frame.span(kAtom_y)[i] = y[i];
        frame.span(kAtom_z)[i] = 16;
        for (int d = 0; d < 3; ++d)
            frame.span(kAtom_image)(i, d) = 0;
    }
    if (wrapped)
    {
        frame.span(kAtom_x)[2] += box;
        frame.span(kAtom_image)(2, 0) = -1;
    }
    return frame;
}

/// @brief Compare energy and forces of the wrapped and the whole molecule, and
///        check that the caller's coordinates come back wrapped.
/// @param mount Adds the term, and a list if it needs one, to the driver.
template <class Mount>
void check_molecule_across_face(Mount mount)
{
    using namespace ATV;
    auto whole = water_across_face(false);
    auto wrapped = water_across_face(true);
    for (auto* frame : {&whole, &wrapped})
    {
        cuda::Evaluate eval;
        eval.set_units("metal");
        mount(eval);
        eval.build();
        eval.run(*frame);
    }
    const double energy = whole.meta.get(kEnergy);
    ASSERT_NE(energy, 0);
    EXPECT_NEAR(wrapped.meta.get(kEnergy), energy, 1e-9 * std::abs(energy));
    for (int i = 0; i < 3; ++i)
    {
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            const double force = whole.span(key)[i];
            EXPECT_NEAR(wrapped.span(key)[i], force, tolerance<cuda::force_t>(1e-8, 1 + std::abs(force)));
        }
    }
    EXPECT_EQ(wrapped.span(kAtom_x)[2], 31.375);
}

} // namespace atv_test
