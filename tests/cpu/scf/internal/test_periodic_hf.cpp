/// @file tests/cpu/scf/internal/test_periodic_hf.cpp
/// @brief Unit tests of the Γ-point periodic-HF free functions of
///        cpu/scf/internal/periodic_hf.h: the image window (`lattice_spec`) and
///        the Γ-image overlap (`apply_gamma_images`).

#include <algorithm>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/periodic_hf.h"
#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include "atomiverse/cpu/scf/native_integrals.h"

using namespace ATV::cpu::scf;

TEST(PeriodicHf, LatticeSpecKeepsOnlyTZeroForMolecularWindow)
{
    const double L[3] = {40.0, 40.0, 40.0};
    const auto spec = internal::lattice_spec(L, /*rcut=*/12.0);
    EXPECT_FALSE(spec.has_extra());
    EXPECT_EQ(spec.m[0], 0);
}

TEST(PeriodicHf, ApplyGammaImagesKeepsOverlapSymmetricWithPositiveDiagonal)
{
    using namespace ATV;
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.74;
    f.box = cpu::Box::cubic(2.0);

    internal::IntegralWorkspace ws{f, BasisSet::STO3G};
    const double L[3] = {
        units::convert(2.0, units::Length::Angstrom, units::Length::Bohr),
        units::convert(2.0, units::Length::Angstrom, units::Length::Bohr),
        units::convert(2.0, units::Length::Angstrom, units::Length::Bohr),
    };
    auto spec = internal::lattice_spec(L, 8.0);
    ASSERT_TRUE(spec.has_extra());
    spec.m[0] = spec.m[1] = spec.m[2] = 1;
    internal::apply_gamma_images(ws, spec);

    const int n = ws.n_basis;
    double smin = 1e300;
    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(ws.S(i, i), ws.S(i, i), 0.0);
        smin = std::min(smin, ws.S(i, i));
        for (int j = 0; j < i; ++j)
            EXPECT_NEAR(ws.S(i, j), ws.S(j, i), 1e-12);
    }
    EXPECT_GT(smin, 0.0);
}
