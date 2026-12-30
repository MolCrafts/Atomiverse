#include "atomiverse/cpu/scf/almo_eda.h"
#include "atomiverse/cpu/scf/internal/almo_orbitals.h"

#include <gtest/gtest.h>
#include <xtensor-blas/xlinalg.hpp>

namespace
{
using ATV::cpu::scf::AlmoEDA;
using ATV::cpu::scf::BasisSet;
using ATV::cpu::scf::RealMatrix;
using ATV::cpu::scf::internal::AlmoBlock;
using ATV::cpu::scf::internal::AlmoProjector;

TEST(AlmoEDA, ConstructorRejectsInvalidControls)
{
    EXPECT_THROW(AlmoEDA(BasisSet::STO3G, 0), std::invalid_argument);
    EXPECT_THROW(AlmoEDA(BasisSet::STO3G, 1e-11, 0), std::invalid_argument);
}

TEST(AlmoProjector, DensityNormalizesOverlappingOccupiedOrbitals)
{
    // Analytic inverse of the occupied 2x2 overlap with off-diagonal 1/2.
    const RealMatrix s = {{1, .5, 0}, {.5, 1, 0}, {0, 0, 1}};
    const RealMatrix c = {{1, 0}, {0, 1}, {0, 0}};
    AlmoProjector projector(3, 2);
    const RealMatrix p = projector.density(c, s);
    EXPECT_NEAR(p(0, 0), 8. / 3, 1e-14);
    EXPECT_NEAR(p(0, 1), -4. / 3, 1e-14);
    const RealMatrix ps = xt::linalg::dot(p, s);
    EXPECT_NEAR(ps(0, 0) + ps(1, 1) + ps(2, 2), 4, 1e-14);
    const RealMatrix psp = xt::linalg::dot(ps, p);
    for (std::size_t i = 0; i < p.size(); ++i)
        EXPECT_NEAR(psp.data()[i], 2 * p.data()[i], 1e-14);
}

TEST(AlmoProjector, DensityIsInvariantUnderFragmentRotation)
{
    const RealMatrix s = {{1, 0, .3, 0}, {0, 1, .1, 0}, {.3, .1, 1, .2}, {0, 0, .2, 1}};
    const RealMatrix c = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}};
    const RealMatrix rotated = {{.8, -.6, 0}, {.6, .8, 0}, {0, 0, 1}, {0, 0, 0}};
    AlmoProjector projector(4, 3);
    const RealMatrix p = projector.density(c, s);
    const auto& q = projector.density(rotated, s);
    for (std::size_t i = 0; i < p.size(); ++i)
        EXPECT_NEAR(q.data()[i], p.data()[i], 1e-10);
}

TEST(AlmoProjector, GradientRemovesOccupiedResponse)
{
    // For c=e1 and S12=1/2, dE/dc2 = 4(F21 - F11/2).
    const RealMatrix s = {{1, .5}, {.5, 1}};
    const RealMatrix f = {{2, .25}, {.25, 3}};
    const RealMatrix c = {{1.}, {0.}};
    AlmoProjector projector(2, 1);
    projector.density(c, s);
    const auto& gradient = projector.gradient(f);
    EXPECT_NEAR(gradient(0, 0), 0, 1e-14);
    EXPECT_NEAR(gradient(1, 0), -3, 1e-14);
}

TEST(AlmoProjector, DensityRejectsDependentColumns)
{
    AlmoProjector projector(2, 2);
    const RealMatrix s = {{1, 0}, {0, 1}};
    const RealMatrix c = {{1, 1}, {0, 0}};
    EXPECT_THROW(projector.density(c, s), std::runtime_error);
}

TEST(AlmoBlock, UpdateProjectsOffPartnerBeforeChoosingLowestRoot)
{
    // Projection changes the first root from 1 to 1/(1-0.5^2) > 1.2.
    const RealMatrix s = {{1, 0, .5}, {0, 1, 0}, {.5, 0, 1}};
    const RealMatrix f = {{1, 0, 0}, {0, 1.2, 0}, {0, 0, 0}};
    const RealMatrix c = {{1, 0}, {0, 0}, {0, 1}};
    AlmoBlock a(RealMatrix{{1, 0}, {0, 1}, {0, 0}}, 0, 1);
    RealMatrix next = c;
    a.update(c, s, f, next);
    EXPECT_NEAR(next(0, 0), 0, 1e-14);
    EXPECT_NEAR(std::abs(next(1, 0)), 1, 1e-14);
    EXPECT_EQ(next(2, 0), 0);
    EXPECT_EQ(next(2, 1), 1);
}
} // namespace
