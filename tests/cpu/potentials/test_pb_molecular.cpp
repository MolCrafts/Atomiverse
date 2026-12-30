#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/potentials/internal/pb_grid.h"
#include "atomiverse/cpu/potentials/pb_molecular.h"
#include "atomiverse/cpu/units/frame.h"

#include <gtest/gtest.h>
#include <limits>
#include <numeric>

using namespace ATV;
using cpu::PbMolecular;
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

namespace
{
// AmberTools 26.0 internal constants, 150 mM at 300 K, inverse Å.
constexpr double eps0 = 8.8542e-12 * 1.6606e-27 * 1e24 / (1.6022e-19 * 1.6022e-19 * 1e30);
constexpr double kb = 1.3807e-23 / 1.6606e-27 * 1e-4;
const double kappa = std::sqrt(2 * 6.0220e-7 * 150 / (78.5 * eps0 * kb * 300));
constexpr double metal = 8.9875517923e9 * 1.602176634e-19 * 1e10;
constexpr double kcal = metal * 1.602176634e-19 * 6.02214076e23 / 4184;
using Boundary = PbMolecular::Boundary;
} // namespace

TEST(PbMolecular, CalcEnergyMatchesPolarWork)
{
    // AmberTools 26.0, tleap ff14SB ACE ALA NME, mbondi2. Coordinates in Å
    // to 0.001, charges +1 at site 1, net - 1 at site 22, zero elsewhere.
    constexpr std::array<std::array<double, 3>, 22> xyz{{{2, 1, 0},
                                                         {2, 2.09, 0},
                                                         {1.486, 2.454, .89},
                                                         {1.486, 2.454, -.89},
                                                         {3.427, 2.641, 0},
                                                         {4.391, 1.877, 0},
                                                         {3.555, 3.97, 0},
                                                         {2.733, 4.556, 0},
                                                         {4.853, 4.614, 0},
                                                         {5.408, 4.316, .89},
                                                         {5.661, 4.221, -1.232},
                                                         {5.123, 4.521, -2.131},
                                                         {6.63, 4.719, -1.206},
                                                         {5.809, 3.141, -1.241},
                                                         {4.713, 6.129, 0},
                                                         {3.601, 6.653, 0},
                                                         {5.846, 6.835, 0},
                                                         {6.737, 6.359, 0},
                                                         {5.846, 8.284, 0},
                                                         {4.819, 8.648, 0},
                                                         {6.36, 8.648, .89},
                                                         {6.36, 8.648, -.89}}};
    const std::vector<double> radii{1.2, 1.7, 1.2, 1.2, 1.7, 1.5,  1.55, 1.3, 1.7, 1.2, 1.7,
                                    1.2, 1.2, 1.2, 1.7, 1.5, 1.55, 1.3,  1.7, 1.2, 1.2, 1.2};
    cpu::Frame frame(xyz.size());
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_type)[i] = i;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
        frame.span(kAtom_charge)[i] = 0;
        frame.span(kAtom_fx)[i] = i;
    }
    frame.span(kAtom_charge)[0] = 1;
    // Sander 26.0, igb=10 ipb=1 inp=0 npbopt=0 solvopt=2 nfocus=1 accept=1e-12
    // radiopt=0 sasopt=1 smoothopt=0 intopt=1 eneopt=1 dprob=1.4 iprob=2
    // epsin=2 epsout=78.5 istrng=0/150 pbtemp=300. Half the trilinear charge
    // contraction of phiform=1 potentials minus the matching epsout=2, istrng=0
    // grid. Joint scaling of permittivities and salt bounds printed rounding.
    // Columns: fillratio=3, space=0.5, bcopt=1 and 4, then fillratio=4,
    // space=1, bcopt=4. At 0.5 Å the exported bcopt=4 field contains half
    // the Debye contribution, so E = E1 + 2 (E4 - E1). At 1 Å use E4 as is.
    struct Pin
    {
        int net;
        bool salt;
        double grounded, screened, coarse;
    };
    constexpr Pin pins[] = {
        {0, false, -32.77545049893139, -33.58661497193603, -36.14266632924233},
        {0, true, -32.838920189573514, -33.66802591126796, -36.24773510325707},
        {1, false, -20.15263863456829, -23.068979820738434, -26.766677750021103},
        {1, true, -20.201039813834825, -23.18477713066312, -26.94913784373503},
    };
    for (const auto& pin : pins)
    {
        frame.span(kAtom_charge)[21] = pin.net - 1;
        const auto check = [&](double h, Boundary boundary, double expected) {
            const bool fine = h == 0.5;
            const bool real = fine && pin.net == 1;
            units::annotate(frame, real ? "real" : "metal");
            const auto shape = fine ? std::array{47, 63, 47} : std::array{31, 47, 31};
            const auto origin = fine ? std::array{-8., -11., -12.5} : std::array{-12., -19., -17.};
            PbMolecular method(radii, shape, origin, h, 2, 78.5, 1.4, 2, pin.salt ? kappa : 0, boundary);
            method.calc_energy(frame);
            const double scaled = frame.meta.get(kEnergy) * 18.2223 * 18.2223 / (real ? kcal : metal);
            EXPECT_NEAR(scaled, expected, 1e-8 * std::abs(expected));
            EXPECT_GT(method.iterations(), 0);
            EXPECT_LE(method.iterations(), 500);
            EXPECT_GE(method.residual(), 0.);
            EXPECT_LE(method.residual(), 1e-12);
            for (int i = 0; i < frame.nlocal(); ++i)
                EXPECT_EQ(frame.span(kAtom_fx)[i], i);
        };
        check(0.5, Boundary::Grounded, pin.grounded);
        check(0.5, Boundary::Screened, 2 * pin.screened - pin.grounded);
        check(1, Boundary::Screened, pin.coarse);
    }
}

TEST(PbMolecular, CalcEnergySeparatesSphereMeshAndBoundaryErrors)
{
    // Match radial potential and normal displacement at the surface for q=1.
    constexpr double a = 2.8;
    const double exact = metal * (1 / (78.5 * (1 + kappa * a)) - 0.5) / (2 * a);
    cpu::Frame frame(1);
    units::annotate(frame, "metal");
    frame.span(kAtom_charge)[0] = 1;
    frame.span(kAtom_type)[0] = 0;
    frame.span(kAtom_x)[0] = 0;
    frame.span(kAtom_y)[0] = 0;
    frame.span(kAtom_z)[0] = 0;
    const auto error = [&](double h, double width, Boundary boundary) {
        const int n = static_cast<int>(2 * width / h) - 1;
        PbMolecular method({1.4}, {n, n, n}, {-width, -width, -width}, h, 2, 78.5, 1.4, 1.4, kappa, boundary);
        method.calc_energy(frame);
        return std::abs(frame.meta.get(kEnergy) - exact);
    };
    const double fine = error(.375, 12, Boundary::Screened);
    EXPECT_LT(fine, error(1.5, 12, Boundary::Screened));
    EXPECT_LT(fine, .04 * std::abs(exact));
    EXPECT_LT(error(.5, 12, Boundary::Grounded), error(.5, 6, Boundary::Grounded));
}

TEST(PbMolecular, LaunchPreservesGridAlignedExclusionsAcrossAxesAndUnits)
{
    // A radius of six mesh steps includes the entire squared-distance shell 36. Adding
    // 0.02 steps reaches no other shell. With salt only the ion surface
    // is aligned, and the solvent radius stays below sqrt(34) steps.
    for (const auto& [probe, screening] : {std::pair{1.5, 0.}, std::pair{1.4, .125}})
    {
        const auto energy = [&](auto axis, double radius, double divisor) {
            cpu::Frame frame(2);
            units::annotate(frame, "real");
            frame.span(kAtom_type)[0] = 0;
            frame.span(kAtom_type)[1] = 1;
            frame.span(kAtom_charge)[0] = 1;
            frame.span(kAtom_charge)[1] = -1;
            for (auto coordinate : {kAtom_x, kAtom_y, kAtom_z})
            {
                frame.span(coordinate)[0] = 0;
                frame.span(coordinate)[1] = 0;
            }
            frame.span(axis)[1] = 4;
            cpu::Context ctx;
            ctx.units = units::from_style(divisor == 1 ? "real" : "nano");
            auto work = units::convert(std::move(frame), ctx.units.name());
            const double origin = -16 / divisor;
            PbMolecular method({radius / divisor, radius / divisor}, {63, 63, 63}, {origin, origin, origin},
                               .5 / divisor, 2, 78.5, probe / divisor, 1.5 / divisor, screening * divisor);
            method.build({ctx, work});
            method.launch({ctx, work, 0, 0});
            return units::convert(std::move(work), "real").meta.get(kEnergy);
        };
        const double expected = energy(kAtom_x, 1.51, 1);
        for (auto axis : {kAtom_x, kAtom_y, kAtom_z})
        {
            EXPECT_NEAR(energy(axis, 1.51, 1), expected, 1e-10 * std::abs(expected));
            EXPECT_NEAR(energy(axis, 1.5, 1), expected, 1e-10 * std::abs(expected));
            EXPECT_NEAR(energy(axis, 1.5, 10), expected, 1e-10 * std::abs(expected));
        }
    }
}
