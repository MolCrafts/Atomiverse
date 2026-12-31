/// @file tests/cpu/finite_element/test_assembly.cpp
/// @brief Unit tests of cpu/finite_element/assembly.h: the energy of a uniform
///        strain and the mass of a cube.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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

TEST(Assembly, StiffnessCouplesOppositeApicesByNodalPressure)
{
    using namespace ATV;
    cpu::Frame frame;
    frame.blocks.emplace("nodes", cpu::Block(5));
    frame.blocks.emplace("elements", cpu::Block(2));
    const std::array<Vec3, 5> points{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, -2}}};
    for (int d = 0; d < 3; ++d)
    {
        frame.block("nodes").insert(kNodePosition[d].key, {.dtype = ColDType::Acc});
        for (int n = 0; n < 5; ++n)
            frame.span(kNodePosition[d])[n] = points[n][d];
    }
    frame.block("elements").insert(kElementNodes.key, {.dtype = ColDType::Int, .cols = 4});
    const auto nodes = frame.span(kElementNodes);
    const std::array<int, 4> second{0, 2, 1, 4};
    for (int i = 0; i < 4; ++i)
    {
        nodes(0, i) = i;
        nodes(1, i) = second[i];
    }

    // Volumes 1/6 and 1/3. For the two apex z DOFs each shared vertex
    // has W=1/8, q=(1,-1)/24. Private weights are 1/24 and 1/12.
    // Add diag(2/9,1/9) from μ=1 to B Σ qᵀq/W, B=1499/3.
    const auto k = stiffness(frame, LinearTetrahedron{}, Elasticity(2.998, 0.499, VolumetricStrain::Nodal));
    const auto entry = [](const SparseMatrix& matrix, int row, int column) {
        double result = 0;
        matrix.for_row(row, [&](int c, double value) {
            if (c == column)
                result = value;
        });
        return result;
    };
    EXPECT_NEAR(entry(k, 11, 11), 1507.0 / 36, 1e-12 * (1507.0 / 36));
    EXPECT_NEAR(entry(k, 14, 14), 4513.0 / 144, 1e-12 * (4513.0 / 144));
    EXPECT_NEAR(entry(k, 11, 14), -1499.0 / 72, 1e-12 * (1499.0 / 72));
    EXPECT_EQ(entry(k, 14, 11), entry(k, 11, 14));
    const auto local = stiffness(frame, LinearTetrahedron{}, Elasticity(2.998, 0.499));
    EXPECT_EQ(entry(local, 11, 14), 0);
}

TEST(Assembly, StiffnessPreservesMixedAffineEnergy)
{
    const LinearTetrahedron element;
    const auto frame = fem_test::cube(element, Elasticity::kUnknowns);
    const auto k = stiffness(frame, element, Elasticity(2.998, 0.499, VolumetricStrain::Nodal));
    const auto x = frame.span(kNodePosition[0]);
    const auto y = frame.span(kNodePosition[1]);
    const auto z = frame.span(kNodePosition[2]);
    const auto u = [&](int row) {
        const int n = row / 3;
        return 0.001 * std::array{x[n] + y[n], 2 * y[n], -z[n]}[row % 3];
    };
    double energy = 0;
    for (int r = 0; r < k.size(); ++r)
        k.for_row(r, [&](int c, double value) { energy += 0.5 * u(r) * value * u(c); });
    // μ ε:ε + λ tr(ε)²/2 = (6.5 + 2 × 499) × 10⁻⁶ on the unit cube.
    EXPECT_NEAR(energy, 0.0010045, 1e-8 * 0.0010045);
}

TEST(Assembly, StiffnessAnnihilatesRigidMotion)
{
    const LinearTetrahedron element;
    const auto frame = fem_test::cube(element, Elasticity::kUnknowns);
    const auto k = stiffness(frame, element, Elasticity(2.998, 0.499, VolumetricStrain::Nodal));
    // Translation plus infinitesimal rotation about z has zero strain.
    const auto u = [&](int row) {
        const int n = row / 3;
        return std::array{1 - frame.span(kNodePosition[1])[n], 2 + frame.span(kNodePosition[0])[n], 3.0}[row % 3];
    };
    for (int r = 0; r < k.size(); ++r)
    {
        double force = 0;
        k.for_row(r, [&](int c, double value) { force += value * u(c); });
        EXPECT_NEAR(force, 0, 1e-12 * 499);
    }
}

TEST(Assembly, StiffnessIsSymmetricWithNodalStrain)
{
    const LinearTetrahedron element;
    const auto frame = fem_test::cube(element, Elasticity::kUnknowns);
    const auto k = stiffness(frame, element, Elasticity(2.998, 0.499, VolumetricStrain::Nodal));
    std::vector<double> dense(static_cast<std::size_t>(k.size()) * k.size());
    for (int r = 0; r < k.size(); ++r)
        k.for_row(r, [&](int c, double value) { dense[r * k.size() + c] = value; });
    for (int r = 0; r < k.size(); ++r)
        k.for_row(r, [&](int c, double value) { EXPECT_DOUBLE_EQ(value, dense[c * k.size() + r]); });
}

TEST(Assembly, StiffnessRejectsNodalStrainOnQuadraticTetrahedra)
{
    const QuadraticTetrahedron element;
    const auto frame = fem_test::cube(element, Elasticity::kUnknowns);
    const Elasticity material(2.998, 0.499, VolumetricStrain::Nodal);
    EXPECT_THROW(stiffness(frame, element, material), std::invalid_argument);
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

TEST(Assembly, LumpedMassPreservesTaperedBrickFirstMoments)
{
    // x = (1+w)u, y = (1+w)v, z = w on the unit cube. With det J = (1+w)^2,
    // each bottom corner integrates (1-w)(1+w)^2 / 4, each top corner w(1+w)^2 / 4.
    for (const auto strain : {HexahedronStrain::Standard, HexahedronStrain::Enhanced})
    {
        const LinearHexahedron element(strain);
        auto frame = unit_brick(element);
        for (int a = 4; a < 8; ++a)
        {
            frame.span(kNodePosition[0])[a] *= 2;
            frame.span(kNodePosition[1])[a] *= 2;
        }
        const auto mass = lumped_mass(frame, element, 3);
        std::array<double, 3> moment{};
        for (int a = 0; a < 8; ++a)
        {
            EXPECT_NEAR(mass[a], a < 4 ? 11.0 / 16 : 17.0 / 16, 2e-14);
            for (int d = 0; d < 3; ++d)
                moment[d] += mass[a] * frame.span(kNodePosition[d])[a];
        }
        EXPECT_NEAR(std::accumulate(mass.begin(), mass.end(), 0.0), 7.0, 2e-14);
        EXPECT_NEAR(moment[0], 45.0 / 8, 2e-14);
        EXPECT_NEAR(moment[1], 45.0 / 8, 2e-14);
        EXPECT_NEAR(moment[2], 17.0 / 4, 2e-14);
    }
}

TEST(Assembly, LumpedMassSharesAWedgeGivenAsABrickWithRepeatedNodes)
{
    // Corner (1,1) moves onto (0,1), so det J = 1 - v. Each corner of the triangle
    // then integrates N det J to 1/6, and each of the two layers takes half.
    const LinearHexahedron element;
    auto frame = unit_brick(element);
    frame.span(kElementNodes)(0, 2) = 3;
    frame.span(kElementNodes)(0, 6) = 7;
    const auto mass = lumped_mass(frame, element, 1);
    for (int a = 0; a < 8; ++a)
        EXPECT_NEAR(mass[a], a % 4 == 2 ? 0 : 1.0 / 12, 1e-15);
}

TEST(Assembly, LumpedMassIsInvariantUnderLargeBrickTranslations)
{
    const LinearHexahedron element;
    auto frame = unit_brick(element);
    frame.span(kNodePosition[0])[6] += 0.25;
    const auto reference = lumped_mass(frame, element, 1);
    for (int a = 0; a < 8; ++a)
    {
        for (const auto& axis : kNodePosition)
            frame.span(axis)[a] += 0x1p32;
    }
    EXPECT_EQ(lumped_mass(frame, element, 1), reference);
}

TEST(Assembly, LumpedMassRejectsBrickInvertedOnlyNearACorner)
{
    // det J = 1 - 9uv/8 is positive at every two-point Gauss sample.
    const LinearHexahedron element;
    auto frame = unit_brick(element);
    frame.span(kNodePosition[2])[6] = -0.125;
    EXPECT_THROW(lumped_mass(frame, element, 1), std::invalid_argument);
}

TEST(Assembly, LumpedMassRejectsFoldBetweenCornerAndStiffnessPoints)
{
    // det J = (w - 1/16)(w - 5/32). Only the lower plane of the
    // three-point rule falls inside the reversed interval.
    const LinearHexahedron element;
    auto frame = unit_brick(element);
    for (int a = 0; a < 8; ++a)
    {
        const double w = element.nodes()[a][2];
        frame.span(kNodePosition[0])[a] *= w - 1.0 / 16;
        frame.span(kNodePosition[1])[a] *= w - 5.0 / 32;
    }
    EXPECT_THROW(lumped_mass(frame, element, 1), std::invalid_argument);
}

TEST(Assembly, LumpedMassRejectsUnrepresentableBrickShares)
{
    const LinearHexahedron element;
    auto frame = unit_brick(element);
    for (int a = 0; a < 8; ++a)
    {
        frame.span(kNodePosition[0])[a] *= 0x1p-357;
        frame.span(kNodePosition[1])[a] *= 0x1p-357;
        frame.span(kNodePosition[2])[a] *= 0x1p-358;
    }
    EXPECT_THROW(lumped_mass(frame, element, 1), std::invalid_argument);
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

TEST(Assembly, StiffnessRejectsNodalStrainOnEnhancedHexahedra)
{
    const LinearHexahedron element(HexahedronStrain::Enhanced);
    const Elasticity material(2.998, 0.499, VolumetricStrain::Nodal);
    EXPECT_THROW(stiffness(unit_brick(element), element, material), std::invalid_argument);
}

TEST(Assembly, StiffnessRejectsNonelasticFormsForEnhancedHexahedron)
{
    const LinearHexahedron element(HexahedronStrain::Enhanced);
    const auto frame = unit_brick(element);
    EXPECT_THROW(stiffness(frame, element, Conduction(1)), std::invalid_argument);
    EXPECT_THROW(stiffness(frame, element, AxialBar(1)), std::invalid_argument);
}
