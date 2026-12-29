/// @file tests/support/wrapped_molecule.h
/// @brief Check that a molecule cut by the faces of the periodic cell gives
///        the results of the whole one, for the tests of the methods without
///        lattice sums and of the lattice methods alike.
#pragma once

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/pbc.h"

namespace atv_test
{

/// @brief Move the mean position of the atoms to the corner of the cell, so all three faces cut the molecule.
/// @param frame Whole molecule.
/// @return The moved molecule. Its coordinates are continuous and its image flags zero.
inline ATV::cpu::Frame at_cell_corner(ATV::cpu::Frame frame)
{
    for (auto key : {ATV::kAtom_x, ATV::kAtom_y, ATV::kAtom_z})
    {
        auto axis = frame.span(key);
        double mean = 0;
        for (int i = 0; i < frame.nlocal(); ++i)
            mean += axis[i] / frame.nlocal();
        for (int i = 0; i < frame.nlocal(); ++i)
            axis[i] -= mean;
    }
    return frame;
}

/// @brief `evaluate` gives the same energy and forces for a molecule across the cell corner and for its wrapped
///        copy, and leaves the wrapped coordinates and the image flags as they were.
/// @param molecule Whole molecule with a cell. Its atoms must differ in x.
/// @param evaluate Called as `evaluate(Frame&)`; writes the energy and the forces of the Frame.
/// @param tolerance Absolute, energy [eV] and forces [eV/Å].
template <class Evaluate>
void expect_wrap_changes_nothing(const ATV::cpu::Frame& molecule, Evaluate evaluate, double tolerance)
{
    using namespace ATV;
    cpu::Frame whole = at_cell_corner(molecule);
    cpu::Frame wrapped = whole;
    const int n = wrapped.nlocal();
    cpu::md::wrap_owned(wrapped, n);
    int moved = 0;
    for (int i = 0; i < n; ++i)
        moved += wrapped.span(kAtom_x)[i] != whole.span(kAtom_x)[i];
    ASSERT_GT(moved, 0);
    ASSERT_LT(moved, n);
    const cpu::Frame before = wrapped;

    evaluate(whole);
    evaluate(wrapped);

    EXPECT_NEAR(wrapped.meta.get(kEnergy), whole.meta.get(kEnergy), tolerance);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(wrapped.span(key)[i], whole.span(key)[i], tolerance) << "atom " << i;
    }
    for (int i = 0; i < n; ++i)
    {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            EXPECT_EQ(wrapped.span(key)[i], before.span(key)[i]) << "atom " << i;
        for (int d = 0; d < 3; ++d)
            EXPECT_EQ(wrapped.span(kAtom_image)(i, d), before.span(kAtom_image)(i, d)) << "atom " << i;
    }
}

} // namespace atv_test
