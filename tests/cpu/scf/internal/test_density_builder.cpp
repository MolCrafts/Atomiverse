/// @file tests/cpu/scf/internal/test_density_builder.cpp
/// @brief Unit tests of `cpu::scf::internal::DensityBuilder`
///        (cpu/scf/internal/density_builder.h): `step()` builds
///        P = factor · C_occ C_occᵀ, and the zero matrix for no occupied
///        orbitals. Known answers on 2×2 / 3×3 inputs.

#include <cmath>
#include <cstddef>

#include <gtest/gtest.h>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/density_builder.h"

using namespace ATV;
using cpu::scf::RealMatrix;
using cpu::scf::internal::DensityBuilder;

TEST(DensityBuilder, StepBuildsFactorTimesOccupiedProjector)
{
    // One occupied orbital c0 = (1, 0)^T with the restricted factor 2 ⇒
    // P = 2 · c0 c0^T has a single nonzero entry P(0,0) = 2.
    RealMatrix C = xt::zeros<double>({2, 2});
    C(0, 0) = 1.0;
    DensityBuilder db;
    db.prepare(2);
    RealMatrix P = db.step(C, /*n_occ=*/1, /*n_basis=*/2, /*factor=*/2.0);
    EXPECT_NEAR(P(0, 0), 2.0, 1e-12);
    EXPECT_NEAR(P(0, 1), 0.0, 1e-12);
    EXPECT_NEAR(P(1, 0), 0.0, 1e-12);
    EXPECT_NEAR(P(1, 1), 0.0, 1e-12);
}

TEST(DensityBuilder, StepMirrorsProjectorAcrossPartialBlasTiles)
{
    constexpr int n = 39;
    RealMatrix C = xt::zeros<double>({n, n});
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < 13; ++j)
            C(i, j) = std::sin(i + 0.3 * j);
    }
    const auto P = DensityBuilder{}.step(C, 13, n, 2.);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < i; ++j)
            EXPECT_EQ(P(i, j), P(j, i));
    }
}

TEST(DensityBuilder, StepReturnsZeroForEmptyOccupation)
{
    // n_occ = 0 ⇒ no occupied columns ⇒ P is the zero matrix (e.g. the β
    // channel of a one-electron cation). Edge case: no factor is applied.
    RealMatrix C = xt::eye<double>(3);
    DensityBuilder db;
    RealMatrix P = db.step(C, /*n_occ=*/0, /*n_basis=*/3);
    for (std::size_t i = 0; i < 3; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
            EXPECT_NEAR(P(i, j), 0.0, 1e-12);
    }
}
