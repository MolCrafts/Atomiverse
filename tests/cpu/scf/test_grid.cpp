/// @file tests/cpu/scf/test_grid.cpp
/// @brief Unit tests of `cpu::scf::MolecularGrid` (cpu/scf/grid.h): the
///        quadrature weights its constructor builds integrate known radial
///        functions of one atom, and stay finite and positive under the
///        two-atom Becke partition.

#ifdef ATV_HAS_HF

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/native_integrals.h"

using namespace ATV::cpu::scf;

namespace
{

constexpr double kPi = std::numbers::pi;

/// @brief Σ_g w_g f(r_g) over the points of `grid`, with r the distance
///        from the origin [Bohr].
template <class F>
double integrate_radial(const MolecularGrid& grid, F f)
{
    double integral = 0;
    for (const auto& gp : grid.points)
    {
        const auto x = static_cast<double>(gp.x);
        const auto y = static_cast<double>(gp.y);
        const auto z = static_cast<double>(gp.z);
        integral += static_cast<double>(gp.weight) * f(std::sqrt(x * x + y * y + z * z));
    }
    return integral;
}

} // namespace

// PySCF 2.15.1 gen_atomic_grids(level=3, radi_method=radi.treutler), elemental Th and Lr,
// Treutler ξ=1.5, Bragg radii 1.80 and 1.75 Å.
TEST(MolecularGrid, ConstructorUsesSeventhPeriodFineGrid)
{
    for (int z : {90, 103})
    {
        native::Atom atom{z, {0.0, 0.0, 0.0}};
        const MolecularGrid grid(&atom, 1, GridLevel::Fine);
        EXPECT_EQ(grid.n_radial, 105);
        ASSERT_EQ(grid.points.size(), z == 90 ? 24198U : 24378U);
        double outer = 0;
        for (const auto& p : grid.points)
            outer = std::max(outer, std::hypot(p.x, p.y, p.z));
        EXPECT_NEAR(outer, 27.62701067308438, 1e-10);
    }
}

TEST(MolecularGrid, ConstructorRejectsElementBeyondLr)
{
    native::Atom atom{104, {0.0, 0.0, 0.0}};
    EXPECT_THROW(MolecularGrid(&atom, 1, GridLevel::Fine), std::invalid_argument);
}

TEST(MolecularGrid, ConstructorRejectsUnsupportedLebedevCount)
{
    native::Atom h = {1, {0.0, 0.0, 0.0}};
    EXPECT_THROW(MolecularGrid(&h, 1, GridLevel::SG0, 1, 974), std::invalid_argument);
}

TEST(MolecularGrid, ConstructorIntegratesDegree64AngularMoment)
{
    // On a unit sphere z = cos(theta) is uniform on [-1,1], so E[z^64] = 1/65.
    native::Atom h = {1, {0.0, 0.0, 0.0}};
    const MolecularGrid grid(&h, 1, GridLevel::SG0, 1, 1454);
    ASSERT_EQ(grid.points.size(), 1454U);
    double weight = 0;
    double moment = 0;
    for (const auto& p : grid.points)
    {
        weight += p.weight;
        moment += p.weight * std::pow(p.z / std::hypot(p.x, p.y, p.z), 64);
    }
    EXPECT_NEAR(moment / weight, 1.0 / 65, 1e-14);
}

// ∫ exp(-α r²) dτ = (π/α)^{3/2} on a one-atom SG0 50x302 grid.
TEST(MolecularGrid, ConstructorIntegratesGaussian)
{
    native::Atom h = {1, {0.0, 0.0, 0.0}};
    const MolecularGrid grid(&h, 1, GridLevel::SG0, 50, 302);
    const double alpha = 1.0;
    const double integral = integrate_radial(grid, [alpha](double r) { return std::exp(-alpha * r * r); });
    const double exact = std::pow(kPi / alpha, 1.5);
    EXPECT_NEAR(integral, exact, 0.5) << "Grid integration of Gaussian failed: got " << integral << " expected "
                                      << exact;
}

// ∫ exp(-2r) dτ = π (the STO-1s density) on a one-atom SG0 50x302 grid.
TEST(MolecularGrid, ConstructorIntegratesSlaterOrbitalDensity)
{
    native::Atom h = {1, {0.0, 0.0, 0.0}};
    const MolecularGrid grid(&h, 1, GridLevel::SG0, 50, 302);
    const double integral = integrate_radial(grid, [](double r) { return std::exp(-2.0 * r); });
    EXPECT_NEAR(integral, kPi, 0.5) << "Grid integration of exp(-2r): got " << integral << " expected " << kPi;
}

TEST(MolecularGrid, ConstructorGivesFinitePositiveWeightsForTwoAtoms)
{
    const double d = 1.4; // Bohr
    native::Atom atoms[] = {{1, {-d / 2, 0, 0}}, {1, {d / 2, 0, 0}}};
    const MolecularGrid grid(atoms, 2, GridLevel::SG0, 50, 110);
    double sum_weights = 0;
    for (const auto& gp : grid.points)
        sum_weights += static_cast<double>(gp.weight);
    EXPECT_GT(sum_weights, 0.0);
    EXPECT_FALSE(std::isinf(sum_weights));
    EXPECT_FALSE(std::isnan(sum_weights));
}

#endif // ATV_HAS_HF
