#include "atomiverse/cpu/potentials/internal/pb_grid.h"
#include "atomiverse/cpu/potentials/pb_molecular.h"

#include <gtest/gtest.h>
#include <limits>
#include <numeric>

using ATV::cpu::PbMolecular;
namespace pb = ATV::cpu::internal;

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
