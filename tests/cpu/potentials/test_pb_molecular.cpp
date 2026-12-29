#include "atomiverse/cpu/potentials/internal/pb_grid.h"
#include "atomiverse/cpu/potentials/pb_molecular.h"

#include <gtest/gtest.h>
#include <limits>
#include <numeric>

using ATV::cpu::PbMolecular;
namespace pb = ATV::cpu::internal;

TEST(PbMolecular, ConstructorDeclaresOnlyWholeFrameEnergy)
{
    const PbMolecular term({1.5}, {31, 31, 31}, {-16, -16, -16}, 1, 2, 78.5, 1.4, 2, 0);
    EXPECT_TRUE(term.provides_energy());
    EXPECT_FALSE(term.provides_force());
    EXPECT_TRUE(term.requires_full_frame());
}

TEST(PbMolecular, ConstructorRejectsInvalidGeometry)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(PbMolecular({}, {7, 7, 7}, {}, 1, 1, 2, 0, 0, 0), std::invalid_argument);
    EXPECT_THROW(PbMolecular({0}, {7, 7, 7}, {}, 1, 1, 2, 0, 0, 0), std::invalid_argument);
    EXPECT_THROW(PbMolecular({1}, {7, 0, 7}, {}, 1, 1, 2, 0, 0, 0), std::invalid_argument);
    EXPECT_THROW(PbMolecular({1}, {7, 7, std::numeric_limits<int>::max()}, {}, 1, 1, 2, 0, 0, 0),
                 std::invalid_argument);
    EXPECT_THROW(PbMolecular({1}, {7, 7, 7}, {nan, 0, 0}, 1, 1, 2, 0, 0, 0), std::invalid_argument);
    EXPECT_THROW(PbMolecular({1}, {7, 7, 7}, {}, 0, 1, 2, 0, 0, 0), std::invalid_argument);
}

TEST(PbMolecular, ConstructorRejectsInvalidMedium)
{
    EXPECT_THROW(PbMolecular({1}, {7, 7, 7}, {}, 1, 0, 2, 0, 0, 0), std::invalid_argument);
    EXPECT_THROW(PbMolecular({1}, {7, 7, 7}, {}, 1, 1, 2, 2, 1, 0), std::invalid_argument);
    EXPECT_THROW(PbMolecular({1}, {7, 7, 7}, {}, 1, 1, 2, 0, 0, -1), std::invalid_argument);
}

TEST(PbMolecular, PbWeightsConserveChargeAndInterpolateAffineFields)
{
    const auto w = pb::pb_weights(.25, .5, .75);
    EXPECT_DOUBLE_EQ(std::accumulate(w.begin(), w.end(), 0.), 1.);
    // Deposit -2 and contract with V = x + 2 y + 4 z. Its transpose
    // samples the exact affine potential at the atom.
    const std::array<double, 8> v{0, 1, 2, 3, 4, 5, 6, 7};
    EXPECT_DOUBLE_EQ(-2 * std::inner_product(w.begin(), w.end(), v.begin(), 0.), -8.5);
}

TEST(PbMolecular, PbEdgePreservesNormalDisplacement)
{
    // Voltage drops 4 and 1 across two half cells of permittivity 2 and 8.
    EXPECT_DOUBLE_EQ(5 * pb::pb_edge(2, 8), 16);
    EXPECT_DOUBLE_EQ(pb::pb_edge(8, 8), 8);
}

TEST(PbMolecular, PbScreeningAddsOnlyAccessibleDiagonal)
{
    EXPECT_DOUBLE_EQ(pb::pb_screening(80, .25, true), 5);
    EXPECT_DOUBLE_EQ(pb::pb_screening(80, .25, false), 0);
}

TEST(PbMolecular, PbFaceAddsSignedExteriorPotential)
{
    EXPECT_DOUBLE_EQ(pb::pb_face(-2, 4, 0), -.5);
    EXPECT_DOUBLE_EQ(pb::pb_face(2, 4, std::log(2.) / 4), .25);
}

TEST(PbMolecular, PbFluxHasZeroResidualForManufacturedPotential)
{
    // u = 3 - x² - y² - z² on a unit lattice. At the origin,
    // -2 Laplacian u + 5u = 12 + 15. Each axial neighbor has u = 2.
    std::vector<double> u(27, 2.);
    u[13] = 3;
    std::array<std::vector<double>, 3> edges;
    for (auto& edge : edges)
        edge.assign(27, 2.);
    EXPECT_DOUBLE_EQ(27 - pb::pb_flux(edges, u, 17, 13, 3, 9), 0.);
}
