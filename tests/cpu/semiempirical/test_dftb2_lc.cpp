/// @file tests/cpu/semiempirical/test_dftb2_lc.cpp
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;

struct Site
{
    int number;
    double x, y, z = 0.;
};

// DFTB+ 26.1, parser 8, TypesAndCoordinates [Bohr], OB2 1-1 base,
// H=s, C/N/O=p, restricted 0 K, RangeSeparated=LC { Screening=MatrixBased {} },
// Broyden, 250 cycles, SCC 1e-10 e. detailed.out Total energy and Energy Fock
// [Ha, 10 decimals], Atomic gross charges [e, 8 decimals], results.tag frontier
// eigenvalues [Ha]. Multiply the sites below [Angstrom] by 1.8897261245650618
// to match the length conversion exactly. The fixed absolute limits cover
// output rounding and the matched SCC tolerance.
void check(DFTB2& model, const std::vector<Site>& sites, double total, double exchange, double homo, double lumo,
           const std::vector<double>& charges)
{
    ASSERT_EQ(sites.size(), charges.size());
    cpu::Frame frame(static_cast<int>(sites.size()));
    frame.box = cpu::Box::cubic(30.);
    for (std::size_t i = 0; i < sites.size(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = sites[i].number;
        frame.span(kAtom_x)[i] = sites[i].x;
        frame.span(kAtom_y)[i] = sites[i].y;
        frame.span(kAtom_z)[i] = sites[i].z;
    }
    model.calc_energy(frame);
    EXPECT_LT(model.last_scc_residual(), 1e-10);
    EXPECT_NEAR(model.last_energy(), total * units::kHartreeInEv, 1e-5);
    EXPECT_NEAR(model.last_e_exchange(), exchange * units::kHartreeInEv, 1e-5);
    const auto gap = model.last_homo_lumo_gap();
    ASSERT_TRUE(gap.has_value());
    EXPECT_NEAR(*gap, (lumo - homo) * units::kHartreeInEv, 1e-5);
    ASSERT_EQ(model.last_charges().size(), charges.size());
    for (std::size_t i = 0; i < charges.size(); ++i)
        EXPECT_NEAR(model.last_charges()[i], charges[i], 1e-5);
}

TEST(DFTB2, CalcEnergyRangeSeparatedPolyenes)
{
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_range_separation(.3);
    model.set_convergence(1e-10);
    model.set_max_iter(250);
    std::vector<Site> sites{{7, -1.238416, .715},
                            {1, -2.1131, .21},
                            {1, -1.238416, 1.725},
                            {6, 0, 0},
                            {1, 0, -1.09},
                            {6, 1.16047404107115, .67},
                            {1, 1.16047404107115, 1.76},
                            {6, 2.42487113059643, -.06},
                            {7, 3.42946059898638, -.64}};
    check(model, sites, -13.7227390031, -.5331591040, -.304917339261625, .0437112553617958,
          {-.40405151, .21851122, .22416310, .13365462, .07569907, -.21024882, .09114587, .21089433, -.33976788});
    sites.pop_back();
    sites.insert(sites.end(), {{1, 2.42487113059643, -1.15},
                               {6, 3.58534517166758, .61},
                               {1, 3.58534517166758, 1.7},
                               {6, 4.84974226119286, -.12},
                               {7, 5.85433172958281, -.7}});
    check(model, sites, -18.7790315617, -.7561105193, -.287057006371982, .00354747050949522,
          {-.39850939, .21625915, .22376569, .12292455, .06867254, -.22573661, .07937037, -.01276389, .07404569,
           -.11272779, .08789671, .20659116, -.32978818});
}

TEST(DFTB2, CalcEnergyRangeSeparatedAmmoniaFormaldehyde)
{
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_range_separation(.3);
    model.set_convergence(1e-10);
    model.set_max_iter(250);
    std::vector<Site> sites{{7, 0, 0}, {1, -.38, .94}, {1, -.38, -.47, .81}, {1, -.38, -.47, -.81},
                            {6, 5, 0}, {8, 6.21, 0},   {1, 4.44, .94},       {1, 4.44, -.94}};
    check(model, sites, -11.0229333951, -.3016130977, -.317721334666099, .0388682792168479,
          {-.59157656, .19711933, .19722863, .19722863, .30274021, -.36172750, .02949247, .02949479});
    for (int a = 4; a < 8; ++a)
        sites[a].x += 4.;
    check(model, sites, -11.0223380325, -.3017242216, -.321020050542466, .035503683798531,
          {-.58818640, .19599119, .19609761, .19609761, .30109240, -.35826611, .02858692, .02858678});
}

TEST(DFTB2, SetRangeSeparationRequiresMatchedTablesAndRestrictedCluster)
{
    DFTB2 lattice{DftbSkSet::MioSketch};
    DFTB2 three{DftbSkSet::ThreeOb, DftbBoundary::cluster};
    DFTB2 spin{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 3};
    for (auto* model : {&lattice, &three, &spin})
        EXPECT_THROW(model->set_range_separation(.3), std::invalid_argument);
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    EXPECT_THROW(model.set_range_separation(.2), std::invalid_argument);
    model.set_range_separation(.3);
    EXPECT_FALSE(model.provides_force());
    EXPECT_FALSE(model.provides_system_stress());
    EXPECT_THROW(model.set_predictor(1), std::invalid_argument);
    EXPECT_THROW(model.set_shell_resolved_scc(true), std::invalid_argument);
    EXPECT_THROW(model.set_electric_field({0.1, 0., 0.}), std::invalid_argument);
    EXPECT_THROW(model.set_dispersion(DftbD4{}), std::invalid_argument);
    const GBSA solvent{78., {{1, 1.2}}, 0.};
    EXPECT_THROW(model.set_solvation(solvent), std::invalid_argument);
    model.set_range_separation(std::nullopt);
    model.set_solvation(solvent);
    EXPECT_THROW(model.set_range_separation(.3), std::invalid_argument);
    EXPECT_TRUE(model.provides_force());
}

TEST(DFTB2, LaunchRangeSeparatedRequiresEveryPartner)
{
    auto frame = atv_test::semiempirical::make_water();
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_range_separation(.3);
    ASSERT_EQ(model.as_neighbor_consumer(), &model);
    cpu::Context missing;
    EXPECT_THROW(model.launch({missing, frame, 0, 0, false, false}), std::invalid_argument);
    cpu::FramePairs short_list(frame, 1., cpu::NeighborListMode::Full);
    EXPECT_THROW(model.launch({short_list.context().runtime, frame, 0, 0, false, false}), std::runtime_error);
    cpu::FramePairs full(frame, 2., cpu::NeighborListMode::Full);
    model.launch({full.context().runtime, frame, 0, 0, false, false});
    EXPECT_TRUE(model.converged());
}
} // namespace
