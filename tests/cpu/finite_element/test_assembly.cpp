/// @file tests/cpu/finite_element/test_assembly.cpp
/// @brief Unit tests of cpu/finite_element/assembly.h: the energy of a uniform
///        strain and the mass of a cube.

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/finite_element/assembly.h"
#include "mesh_helpers.h"

using namespace ATV::cpu::fem;

namespace
{
const std::vector<std::shared_ptr<const Element>> kSolids{std::make_shared<LinearTetrahedron>(),
                                                          std::make_shared<QuadraticTetrahedron>()};

ATV::cpu::Frame unit_brick(const LinearHexahedron& element)
{
    ATV::cpu::Frame frame;
    frame.blocks.emplace("nodes", ATV::cpu::Block(8));
    frame.blocks.emplace("elements", ATV::cpu::Block(1));
    for (const auto& axis : kNodePosition)
        frame.block("nodes").insert(axis.key, {.dtype = ATV::ColDType::Acc});
    frame.block("elements").insert(kElementNodes.key, {.dtype = ATV::ColDType::Int, .cols = 8});
    for (int a = 0; a < 8; ++a)
    {
        frame.span(kElementNodes)(0, a) = a;
        const auto q = element.nodes()[a];
        for (int d = 0; d < 3; ++d)
            frame.span(kNodePosition[d])[a] = q[d];
    }
    return frame;
}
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
        EXPECT_GT(*std::ranges::min_element(mass), 0);
        EXPECT_NEAR(std::accumulate(mass.begin(), mass.end(), 0.0), 2.5, 1e-13);
    }
}

TEST(Assembly, LumpedMassRejectsNonPositiveDensity)
{
    const auto frame = fem_test::cube(LinearTetrahedron{}, Elasticity::kUnknowns);
    EXPECT_THROW(lumped_mass(frame, LinearTetrahedron{}, 0), std::invalid_argument);
}

TEST(Assembly, StiffnessMatchesEnhancedHexahedronBendingWork)
{
    const LinearHexahedron element(HexahedronStrain::Enhanced);
    const auto frame = unit_brick(element);
    ATV::cpu::linalg::RealVector u = xt::zeros<double>({24});
    for (int a = 0; a < 8; ++a)
    {
        const auto q = element.nodes()[a];
        u(3 * a) = -q.x() * (q.z() - 0.5);
        u(3 * a + 2) = q.x() * q.x() / 2;
    }
    // Unit curvature and EI = 12/12 give unit work u^T K u for unit length.
    const auto force = stiffness(frame, element, Elasticity(12, 0)).multiply(u);
    EXPECT_NEAR(std::inner_product(u.begin(), u.end(), force.begin(), 0.), 1., 1e-13);
}

TEST(Assembly, StiffnessSupportsStandardHexahedronConduction)
{
    const LinearHexahedron element;
    EXPECT_EQ(stiffness(unit_brick(element), element, Conduction(1)).size(), 8);
}

TEST(Assembly, StiffnessRejectsNonelasticFormsForEnhancedHexahedron)
{
    const LinearHexahedron element(HexahedronStrain::Enhanced);
    const auto frame = unit_brick(element);
    EXPECT_THROW(stiffness(frame, element, Conduction(1)), std::invalid_argument);
    EXPECT_THROW(stiffness(frame, element, AxialBar(1)), std::invalid_argument);
}
