/// @file tests/cpu/semiempirical/test_dftb2_lc.cpp
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include <array>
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

TEST(DFTB2, CalcForcesRangeSeparatedAmmoniaFormaldehyde)
{
    // DFTB+ 26.1, same OB2 input and SCC 1e-10 e as above. Analysis {
    // CalculateForces = Yes }, results.tag forces [Ha/Bohr], atom order below.
    // Compare signed components at 3 and 9 Angstrom within 1e-4 eV/Angstrom.
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_range_separation(.3);
    model.set_convergence(1e-10);
    model.set_max_iter(250);
    const auto check_forces = [&](double r, const double (&expected)[8][3]) {
        const Site sites[]{{7, 0, 0}, {1, -.38, .94},   {1, -.38, -.47, .81}, {1, -.38, -.47, -.81},
                           {6, r, 0}, {8, r + 1.21, 0}, {1, r - .56, .94},    {1, r - .56, -.94}};
        cpu::Frame frame(8);
        frame.box = cpu::Box::cubic(30.);
        for (int i = 0; i < 8; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = sites[i].number;
            frame.span(kAtom_x)[i] = sites[i].x;
            frame.span(kAtom_y)[i] = sites[i].y;
            frame.span(kAtom_z)[i] = sites[i].z;
        }
        model.calc_forces(frame);
        const std::array f{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
        for (int k = 0; k < 3; ++k)
        {
            double net = 0.;
            for (int i = 0; i < 8; ++i)
            {
                EXPECT_NEAR(f[k][i], expected[i][k] * units::kHartreePerBohrInEvPerAngstrom, 1e-4)
                    << "R = " << r << " atom " << i << " component " << k;
                net += f[k][i];
            }
            EXPECT_NEAR(net, 0., 1e-10);
        }
    };
    check_forces(3., {{0.965025559177740E-003, 0.227200519047658E-002, -0.716347690882056E-016},
                      {-0.444664819873763E-003, 0.802424436046223E-003, 0.117144725253236E-015},
                      {-0.134057044839203E-002, -0.153222980922207E-002, 0.351911854729653E-002},
                      {-0.134057044839182E-002, -0.153222980922205E-002, -0.351911854729661E-002},
                      {0.180232279401542E-001, -0.144997322737553E-004, -0.593531054446586E-016},
                      {0.297901174361515E-003, 0.579551403089810E-006, 0.511237278656430E-016},
                      {-0.808762093110068E-002, 0.793024608681796E-002, -0.673692800875186E-017},
                      {-0.807272802593498E-002, -0.792629591402595E-002, 0.122694095743709E-016}});
    check_forces(9., {{0.177887096981824E-002, 0.228383710108237E-002, 0.424278803279679E-016},
                      {0.304160702942757E-004, 0.618177989686663E-003, -0.448995224680560E-016},
                      {-0.892847403031999E-003, -0.145100869044530E-002, 0.336107335716068E-002},
                      {-0.892847403032040E-003, -0.145100869044525E-002, -0.336107335716068E-002},
                      {0.192792809766842E-001, 0.326282922970841E-007, -0.813966969065041E-016},
                      {-0.233123625299053E-002, -0.135614109780966E-007, 0.116084327810091E-015},
                      {-0.848581616260994E-002, 0.822165781154570E-002, 0.435767424837217E-017},
                      {-0.848582079513231E-002, -0.822167458830551E-002, -0.390491166998099E-016}});
    auto water = atv_test::semiempirical::make_water();
    EXPECT_THROW(model.calc_stress(water), std::invalid_argument);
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
    EXPECT_TRUE(model.provides_force());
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

TEST(DFTB2, BuildOnPreparesRangeSeparatedForces)
{
    auto frame = atv_test::semiempirical::make_water();
    Plan<cpu::Component> outer;
    cpu::Runtime runtime;
    runtime.init();
    runtime.load(outer);
    runtime.set_frame(frame);
    runtime.build_components();
    cpu::FramePairs full(frame, 2., cpu::NeighborListMode::Full);
    const auto& rows = full.context().runtime.md;
    runtime.context().md.full_pair_list = rows.full_pair_list;
    runtime.context().md.image_owner = rows.image_owner;
    runtime.context().md.image_owner_rows = rows.image_owner_rows;
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_range_separation(.3);
    model.build_on(runtime);
    frame.begin_resolution_window(cpu::kResolveBudgetPerLaunch);
    model.launch({runtime.context(), frame, 0, 0, true, false});
    EXPECT_NO_THROW(frame.end_resolution_window("dftb2"));
    EXPECT_NE(frame.span(kAtom_fx)[1], 0.);
    model.destroy_on(runtime);
    runtime.destroy_components();
}

TEST(DFTB2, LaunchRangeSeparatedRequiresEveryPartner)
{
    auto frame = atv_test::semiempirical::make_water();
    DFTB2 model{DftbSkSet::MioSketch, DftbBoundary::cluster};
    model.set_range_separation(.3);
    ASSERT_EQ(model.as_neighbor_consumer(), &model);
    cpu::Context missing;
    EXPECT_THROW(model.launch({missing, frame, 0, 0, false, false}), std::invalid_argument);
    EXPECT_THROW(model.launch({missing, frame, 0, 0, true, false}), std::invalid_argument);
    cpu::FramePairs short_list(frame, 1., cpu::NeighborListMode::Full);
    EXPECT_THROW(model.launch({short_list.context().runtime, frame, 0, 0, false, false}), std::invalid_argument);
    EXPECT_THROW(model.launch({short_list.context().runtime, frame, 0, 0, true, false}), std::invalid_argument);
    cpu::FramePairs full(frame, 2., cpu::NeighborListMode::Full);
    model.launch({full.context().runtime, frame, 0, 0, false, false});
    EXPECT_TRUE(model.converged());
    model.launch({full.context().runtime, frame, 0, 0, true, false});
    EXPECT_TRUE(model.converged());
    EXPECT_NE(frame.span(kAtom_fx)[1], 0.);
    EXPECT_THROW(model.launch({full.context().runtime, frame, 0, 0, true, true}), std::invalid_argument);
}
} // namespace
