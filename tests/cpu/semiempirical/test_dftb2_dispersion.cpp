/// @file tests/cpu/semiempirical/test_dftb2_dispersion.cpp
/// @brief Unit tests of the D3 term of DFTB2 (src/cpu/semiempirical/dftb2_dispersion.cpp).

#include <optional>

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
    EXPECT_EQ(method.as_neighbor_consumer(), nullptr);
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
    EXPECT_THROW((void)method.calc_energy(f), std::invalid_argument);
}
