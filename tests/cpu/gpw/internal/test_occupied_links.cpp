/// @file tests/cpu/gpw/internal/test_occupied_links.cpp
/// @brief Unit tests of cpu/gpw/internal/occupied_links.h.

#include "atomiverse/cpu/gpw/internal/occupied_links.h"

#include <cmath>
#include <complex>
#include <stdexcept>

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/linalg/orbital_tangent.h"

using namespace ATV::cpu::gpw::internal;
using ATV::cpu::gpw::GaussianBasis;
using ATV::cpu::gpw::GthPotential;
using ATV::cpu::linalg::CplxMatrix;
using Cplx = std::complex<double>;

namespace
{
/// H atom at x = `x` [Bohr] in a cube of edge 12 Bohr.
GpwGeometry hydrogen(double x)
{
    const double position[3] = {x, 0, 0};
    const GpwAtom atom(position, GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                       GthPotential(molrs::Element::H, "GTH-PADE-q1"));
    return GpwGeometry({atom}, {12, 12, 12}, 20, 1e-12, true, GpwGridTables::none);
}
} // namespace

// Moving the atom by x multiplies every overlap by exp(−i b x).
TEST(OccupiedLinks, OverlapsCarryPositionPhase)
{
    const std::vector<std::array<double, 3>> k{{0, 0, 0}, {0.5, 0, 0}};
    const double b = std::acos(-1.0) / 12; // half of 2π/L
    const std::vector<KpointLink> links{{0, 1, {b, 0, 0}}, {1, 0, {b, 0, 0}}};
    const std::vector<CplxMatrix> c(2, CplxMatrix(xt::eye<Cplx>(2)));
    const auto here = OccupiedLinks(hydrogen(0), k, links, 1e-12).overlaps(c, 1);
    const auto moved = OccupiedLinks(hydrogen(1.5), k, links, 1e-12).overlaps(c, 1);
    ASSERT_EQ(here.size(), 2u);
    for (std::size_t l = 0; l < 2; ++l)
    {
        EXPECT_GT(here[l](0, 0).real(), 0.5);
        EXPECT_NEAR(here[l](0, 0).imag(), 0, 1e-10);
        EXPECT_NEAR(std::abs(moved[l](0, 0) - here[l](0, 0) * std::polar(1.0, -1.5 * b)), 0, 1e-10);
    }
}

TEST(OccupiedLinks, OverlapsRejectOtherBasisSize)
{
    const OccupiedLinks links(hydrogen(0), {{0, 0, 0}}, {{0, 0, {}}}, 1e-12);
    EXPECT_THROW((void)links.overlaps({CplxMatrix(xt::eye<Cplx>(3))}, 1), std::invalid_argument);
}

TEST(OccupiedLinks, OccupiedColumnsRejectsMissingOrbitals)
{
    const CplxMatrix c{{1, 2, 3}, {4, 5, 6}};
    EXPECT_EQ(occupied_columns(c, 2), (CplxMatrix{{1, 2}, {4, 5}}));
    EXPECT_THROW(occupied_columns(c, 4), std::invalid_argument);
    EXPECT_THROW(occupied_columns(c, 0), std::invalid_argument);
}

// A direct gap of 2 at each point can still leave no common gap.
TEST(OccupiedLinks, RequireIsolatedManifoldChecksBothSpinsAndEveryPoint)
{
    ATV::cpu::gpw::GpwResult result;
    result.n_kpts = 2;
    result.k_frac.resize(2);
    result.C_k.resize(2, CplxMatrix(xt::eye<Cplx>(2)));
    result.eps_k = {{-2, 0}, {-1, 1}};
    EXPECT_NO_THROW(require_isolated_manifold(result, 1, std::nullopt, 1e-8));
    result.C_k_beta = result.C_k;
    result.eps_k_beta = {{-3, -1}, {-2, 0}};
    EXPECT_THROW(require_isolated_manifold(result, 1, 1, 1e-8), std::invalid_argument);
    result.eps_k_beta[0][1] = -1 + 1e-9;
    EXPECT_THROW(require_isolated_manifold(result, 1, 1, 1e-8), std::invalid_argument);
    EXPECT_NO_THROW(require_isolated_manifold(result, 1, 1, 1e-10));
    result.eps_k[1] = {0.5, 2.5};
    EXPECT_THROW(require_isolated_manifold(result, 1, std::nullopt, 1e-8), std::invalid_argument);
    result.eps_k[1] = {-1};
    result.C_k[1] = CplxMatrix(xt::eye<Cplx>(1));
    EXPECT_THROW(require_isolated_manifold(result, 1, std::nullopt, 1e-8), std::invalid_argument);
    result.eps_k.pop_back();
    EXPECT_THROW(require_isolated_manifold(result, 1, std::nullopt, 1e-8), std::runtime_error);
}
