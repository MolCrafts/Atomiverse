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

// DFTB+ 26.1, parser 8, GenFormat cluster [Angstrom], OB2 1-1 base,
// H=s, C/N/O=p, restricted 0 K, RangeSeparated=LC { Screening=MatrixBased {} },
// Broyden, 250 cycles, SCC 1e-10 e. detailed.out Total energy and Energy Fock
// [Ha, 10 decimals], Atomic gross charges [e, 8 decimals], results.tag frontier
// eigenvalues [Ha]. Fixed absolute limits include output rounding and the
// conversion of the input coordinates to Bohr.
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
    ASSERT_TRUE(model.last_homo_lumo_gap());
    EXPECT_NEAR(*model.last_homo_lumo_gap(), (lumo - homo) * units::kHartreeInEv, 1e-5);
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
    check(model, sites, -13.7227390116, -.5331591154, -.304917338374756, .0437112990058283,
          {-.40405148, .21851122, .22416309, .13365462, .07569906, -.21024884, .09114587, .21089435, -.33976790});
    sites.pop_back();
    sites.insert(sites.end(), {{1, 2.42487113059643, -1.15},
                               {6, 3.58534517166758, .61},
                               {1, 3.58534517166758, 1.7},
                               {6, 4.84974226119286, -.12},
                               {7, 5.85433172958281, -.7}});
    check(model, sites, -18.7790315620, -.7561105389, -.287057003889327, .00354750429191264,
          {-.39850936, .21625915, .22376568, .12292456, .06867254, -.22573663, .07937037, -.01276389, .07404569,
           -.11272780, .08789670, .20659119, -.32978820});
}

TEST(DFTB2, CalcEnergyRangeSeparatedAmmoniaFormaldehyde)
{
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_range_separation(.3);
    model.set_convergence(1e-10);
    model.set_max_iter(250);
    std::vector<Site> sites{{7, 0, 0}, {1, -.38, .94}, {1, -.38, -.47, .81}, {1, -.38, -.47, -.81},
                            {6, 5, 0}, {8, 6.21, 0},   {1, 4.44, .94},       {1, 4.44, -.94}};
    check(model, sites, -11.0229333911, -.3016131006, -.317721321537666, .0388683249045515,
          {-.59157658, .19711933, .19722863, .19722863, .30274022, -.36172748, .02949246, .02949478});
    for (int a = 4; a < 8; ++a)
        sites[a].x += 4.;
    check(model, sites, -11.0223380285, -.3017242244, -.321020037732911, .0355037292030023,
          {-.58818642, .19599119, .19609761, .19609761, .30109240, -.35826609, .02858691, .02858677});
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
    model.set_range_separation(std::nullopt);
    EXPECT_TRUE(model.provides_force());
}

TEST(DFTB2, LaunchRangeSeparatedRequiresEveryPartner)
{
    auto frame = atv_test::semiempirical::make_water();
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_range_separation(.3);
    ASSERT_EQ(model.as_neighbor_consumer(), &model);
    cpu::Context missing;
    EXPECT_THROW(model.launch({missing, frame, 0, 0, false, false}), std::runtime_error);
    cpu::FramePairs short_list(frame, 1., cpu::NeighborListMode::Full);
    EXPECT_THROW(model.launch({short_list.context().runtime, frame, 0, 0, false, false}), std::runtime_error);
    cpu::FramePairs full(frame, 2., cpu::NeighborListMode::Full);
    model.launch({full.context().runtime, frame, 0, 0, false, false});
    EXPECT_TRUE(model.converged());
}
} // namespace
