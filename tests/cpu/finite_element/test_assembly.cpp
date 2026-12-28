/// @file tests/cpu/finite_element/test_assembly.cpp
/// @brief Unit tests of cpu/finite_element/assembly.h: the energy of a uniform
///        strain and the mass of a cube.

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/finite_element/assembly.h"
#include "mesh_helpers.h"

using namespace ATV::cpu::fem;

namespace
{
const std::vector<std::shared_ptr<const Element>> kSolids{std::make_shared<LinearTetrahedron>(),
                                                          std::make_shared<QuadraticTetrahedron>()};
} // namespace

TEST(Assembly, StiffnessMatchesUniformStrainEnergy)
{
    // ux = a x in the unit cube stores (λ + 2 μ) a² / 2; no node is held.
    const double a = 0.01;
    for (const auto& element : kSolids)
    {
        const auto frame = fem_test::cube(*element, Elasticity::kUnknowns);
        const auto k = stiffness(frame, *element, Elasticity(10, 0.25));
        ASSERT_EQ(k.size(), 3 * frame.block("nodes").rows());
        const auto x = frame.span(kNodePosition[0]);
        const auto u = [&](int row) { return row % 3 ? 0 : a * x[row / 3]; };
        double twice = 0;
        for (int r = 0; r < k.size(); ++r)
            k.for_row(r, [&](int c, double entry) { twice += u(r) * entry * u(c); });
        EXPECT_NEAR(twice, (4 + 2 * 4) * a * a, 1e-15);
    }
}

TEST(Assembly, LumpedMassIsPositiveAndComplete)
{
    for (const auto& element : kSolids)
    {
        const auto frame = fem_test::cube(*element, Elasticity::kUnknowns);
        const auto mass = lumped_mass(frame, *element, 2.5);
        EXPECT_GT(*std::min_element(mass.begin(), mass.end()), 0);
        EXPECT_NEAR(std::accumulate(mass.begin(), mass.end(), 0.0), 2.5, 1e-13);
    }
}

TEST(Assembly, LumpedMassRejectsNonPositiveDensity)
{
    const auto frame = fem_test::cube(LinearTetrahedron{}, Elasticity::kUnknowns);
    EXPECT_THROW(lumped_mass(frame, LinearTetrahedron{}, 0), std::invalid_argument);
}
