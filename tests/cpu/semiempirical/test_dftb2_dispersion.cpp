/// @file tests/cpu/semiempirical/test_dftb2_dispersion.cpp
/// @brief Unit tests of the D3 and D4 terms of DFTB2 (src/cpu/semiempirical/dftb2_dispersion.cpp).

#include "../../../src/cpu/semiempirical/dftb2_dispersion.h"
#include "../../../src/cpu/semiempirical/dftb_molecular_rows.h"
#include <array>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

TEST(DFTB2, SetDispersionTakesEffectOnAPreparedMethod)
{
    auto f = qm::make_water();
    cpu::Context ctx;
    DFTB2 d{DftbSkSet::MioSketch, DftbBoundary::cluster};
    const ATV::cpu::semiempirical::internal::MolecularRows molecule(true, f, nullptr);
    ctx.md.full_pair_list = molecule.list();
    d.build({ctx, f});
    d.launch({ctx, f, 0, 0});
    EXPECT_EQ(d.last_e_disp(), 0);
    d.set_dispersion(DftbD3{.three_body = true});
    d.launch({ctx, f, 0, 0});
    const double three_body = d.last_e_disp();
    EXPECT_NE(three_body, 0);
    d.set_dispersion(DftbD3{});
    d.launch({ctx, f, 0, 0});
    EXPECT_NE(d.last_e_disp(), three_body);
    d.set_dispersion(std::nullopt);
    d.launch({ctx, f, 0, 0});
    EXPECT_EQ(d.last_e_disp(), 0);
}

TEST(DFTB2, LaunchPeriodicDispersionUsesRegisteredImages)
{
    auto f = qm::make_h2();
    auto cell = Mat3::diagonal(5.1, 5.45, 5.8);
    cell(0, 1) = .77;
    f.box.set_cell(cell);
    constexpr double cutoff = 22 * units::kBohrInAngstrom;
    cpu::FramePairs images(f, cutoff + .1, cpu::NeighborListMode::Full);
    auto ctx = images.context();
    auto species = ctx.frame.span(kAtom_atomic_number);
    std::copy_n(f.span(kAtom_atomic_number).data(), 2, species.data());
    for (bool atm : {false, true})
    {
        DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::lattice);
        method.set_convergence(1e-10);
        method.set_max_iter(1);
        method.set_ewald(10., 1e-11);
        method.set_dispersion(DftbD3{.periodic = true, .three_body = atm, .cutoff = cutoff});
        (void)method.calc_energy(f);
        const double expected = method.last_e_disp();
        EXPECT_LT(expected, 0.);
        method.build({ctx.runtime, ctx.frame});
        method.launch(ctx);
        EXPECT_NEAR(method.last_e_disp(), expected, 1e-12);
        ASSERT_GT(ctx.frame.nghost(), 0);
        const auto* owners = ctx.runtime.md.image_owner;
        ctx.runtime.md.image_owner = nullptr;
        EXPECT_THROW(method.launch(ctx), std::runtime_error);
        ctx.runtime.md.image_owner = owners;
        method.destroy({ctx.runtime, ctx.frame});
    }
}

TEST(DFTB2, LaunchRejectsMissingOrShortPeriodicDispersionList)
{
    auto f = qm::make_h2();
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster);
    EXPECT_EQ(method.as_neighbor_consumer(), &method);
    method.set_dispersion(DftbD3{.periodic = true, .cutoff = 5.});
    const auto* consumer = method.as_neighbor_consumer();
    ASSERT_NE(consumer, nullptr);
    EXPECT_EQ(consumer->neighbor_list_mode(), cpu::NeighborListMode::Full);
    cpu::Context ctx;
    method.build({ctx, f});
    EXPECT_EQ(consumer->neighbor_cutoff(), 5.);
    EXPECT_THROW(method.launch({ctx, f, 0, 0}), std::runtime_error);
    cpu::PairList list;
    list.inum = list.n_rows = 2;
    list.cutoff = 4.;
    ctx.md.full_pair_list = &list;
    EXPECT_THROW(method.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(DFTB2, CalcEnergyRejectsOpenDispersionAxis)
{
    auto f = qm::make_water();
    f.box = cpu::Box(Mat3::diagonal(10, 10, 10), {true, true, false});
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster);
    method.set_dispersion(DftbD3{.periodic = true});
    auto valid = qm::make_h2();
    method.calc_energy(valid);
    ASSERT_GT(method.last_electron_count(), 0.);
    // Dispersion validates the box before the SCC loop starts.
    EXPECT_THROW((void)method.calc_energy(f), std::invalid_argument);
    EXPECT_EQ(method.last_electron_count(), 0.);
}

TEST(DFTB2, SetDispersionReplacesD3WithD4AndRemovesIt)
{
    auto frame = qm::make_h2();
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster);
    method.set_max_iter(1);
    method.calc_forces(frame);
    const double plain = method.last_energy();
    const double fx = frame.span(kAtom_fx)[0];
    const double charge = frame.span(kAtom_charge)[0];
    method.set_dispersion(DftbD3{.periodic = true, .cutoff = 5.});
    EXPECT_GT(method.neighbor_cutoff(), 0.);
    method.calc_forces(frame);
    EXPECT_LT(method.last_e_disp(), 0.);
    // A zero-scale D4 must remove both the D3 energy and the D3 forces.
    method.set_dispersion(DftbD4{.s6 = 0., .s8 = 0.});
    EXPECT_EQ(method.neighbor_cutoff(), 0.);
    method.calc_forces(frame);
    EXPECT_EQ(method.last_e_disp(), 0.);
    EXPECT_NEAR(method.last_energy(), plain, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], fx, 1e-12);
    method.set_dispersion(DftbD4{});
    method.calc_forces(frame);
    EXPECT_LT(method.last_e_disp(), 0.);
    EXPECT_NEAR(method.last_energy() - plain, method.last_e_disp(), 1e-12);
    EXPECT_NE(frame.span(kAtom_fx)[0], fx);
    EXPECT_NEAR(frame.span(kAtom_charge)[0], charge, 1e-12);
    method.set_dispersion(std::nullopt);
    EXPECT_EQ(method.as_neighbor_consumer(), &method);
    method.calc_forces(frame);
    EXPECT_EQ(method.last_e_disp(), 0.);
    EXPECT_NEAR(method.last_energy(), plain, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], fx, 1e-12);
}

TEST(DFTB2, LaunchD4RequiresFullMolecularList)
{
    auto frame = qm::make_h2();
    DFTB2 method(DftbSkSet::ThreeOb, DftbBoundary::cluster);
    method.set_max_iter(1);
    method.set_dispersion(DftbD4{});
    ASSERT_NE(method.as_neighbor_consumer(), nullptr);
    cpu::Context ctx;
    method.build({ctx, frame});
    EXPECT_THROW(method.launch({ctx, frame}), std::runtime_error);
    cpu::FramePairs short_list(frame, .5, cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = short_list.context().runtime.md.full_pair_list;
    EXPECT_THROW(method.launch({ctx, frame}), std::runtime_error);
    cpu::FramePairs full(frame, 1., cpu::NeighborListMode::Full);
    ctx.md.full_pair_list = full.context().runtime.md.full_pair_list;
    method.launch({ctx, frame});
    EXPECT_LT(method.last_e_disp(), 0.);
}

namespace
{
using Triple = std::array<double, 3>;

// DFTB+ 26.1, mio-1-1 H(s) O(sp), SCC 1e-10 e, 0 K, DftD4 with EEQ.
// results.tag Mermin energy [eV] and forces [eV/Å] minus the same run
// without dispersion. Positions [Å] times 1.8897261245650618 for Bohr,
// 27.211386245988 eV/Ha. Both gross_atomic_charges increments were zero.
// The SCC tolerance and output precision resolve 1e-5 eV and 1e-4 eV/Å.
void check_d4_dimer(int charge, bool atm, double energy, const std::vector<Triple>& expected)
{
    constexpr Triple xyz[]{{0., 0., 0.},     {.96, .03, .01},    {-.24, .93, .05},
                           {2.76, .29, .11}, {3.03, 1.18, -.05}, {3.04, -.17, .91}};
    const int n = 6 + charge;
    ASSERT_EQ(expected.size(), static_cast<std::size_t>(n));
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(3.);
    std::array<std::vector<AccReal>, 3> forces;
    for (auto& column : forces)
        column.assign(n, 0.);
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i % 3 == 0 ? 8 : 1;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::cluster, charge);
    method.set_dispersion(DftbD4{.three_body = atm});
    std::array<double, 6> stress{};
    const ATV::cpu::semiempirical::internal::MolecularRows molecule(true, frame, nullptr);
    EXPECT_NEAR(ATV::cpu::semiempirical::internal::dftb2::add_d4(method, frame, molecule.list(), &forces, &stress),
                energy, 1e-5);
    for (int i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(forces[d][i], expected[i][d], 1e-4);
    }
    // Mechanical stress from the independent force increments, eV/Å³.
    constexpr int axes[][2]{{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
    for (std::size_t k = 0; k < stress.size(); ++k)
    {
        const auto [a, b] = axes[k];
        double virial = 0.;
        for (int i = 0; i < n; ++i)
            virial += expected[i][a] * xyz[i][b];
        EXPECT_NEAR(stress[k], virial / frame.box.volume(), 1e-5);
    }
}
} // namespace

TEST(DFTB2, AddD4WaterDimer)
{
    // s6=1, s8=1.1948145, a1=0.6074567, a2=4.9336133 Bohr, s9=0.
    check_d4_dimer(0, false, -0.012574686744,
                   {{.000929098541, -.000489679573, .000064535261},
                    {.000518665354, .000157814839, .000036972749},
                    {.000453707869, .000452067281, .000058929888},
                    {-.001288003206, -.000228180684, -.000354022886},
                    {-.000317594450, .000195644976, -.000008011355},
                    {-.000295874108, -.000087666840, .000201596343}});
}

TEST(DFTB2, AddD4HydratedHydroxideWithTriples)
{
    // s6=1, s8=1.2916225, a1=0.5965326, a2=4.8778602 Bohr, s9=1.
    check_d4_dimer(-1, true, -0.015040230607,
                   {{.001224765646, -.001441037543, -.000043763417},
                    {.000766048027, .000283856398, -.000000531168},
                    {.000353819789, .001452973278, .000082000387},
                    {-.001954795075, -.001102205865, .000132390655},
                    {-.000389838388, .000806413732, -.000170096457}});
}
