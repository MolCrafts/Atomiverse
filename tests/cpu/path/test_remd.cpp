/// @file tests/cpu/path/test_remd.cpp
/// @brief Unit tests of `cpu::path::Remd` (cpu/path/remd.h): constructor
///        and `run()` argument guards, and the exchange bookkeeping of a short
///        run on two Lennard-Jones atoms.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <stdexcept>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/internal/remd_exchange.h"
#include "atomiverse/cpu/path/remd.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include "replica_helpers.h"

using namespace ATV;

namespace
{
void build_lj(cpu::md::MD& md, double /*T*/, void* /*unused*/)
{
    md.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 8.5});
    md.set_neighbor(cpu::NeighborList<>{8.5, 0.3});
}

/// Argon-ish simple-cubic block, dense enough that the pair energy is real.
cpu::Frame lj_block(int side, double spacing)
{
    const int n = side * side * side;
    cpu::Frame f(n);
    int row = 0;
    for (int i = 0; i < side; ++i)
    {
        for (int j = 0; j < side; ++j)
        {
            for (int k = 0; k < side; ++k)
            {
                f.span(kAtom_x)[row] = (i + 0.5) * spacing;
                f.span(kAtom_y)[row] = (j + 0.5) * spacing;
                f.span(kAtom_z)[row] = (k + 0.5) * spacing;
                f.span(kAtom_mass)[row] = 39.948;
                f.span(kAtom_type)[row] = 0;
                f.span(kAtom_tag)[row] = row + 1;
                ++row;
            }
        }
    }
    f.box = cpu::Box::cubic(side * spacing);
    f.rebuild_tag_index(0, n);
    return f;
}
} // namespace

TEST(Remd, RunAttemptsExchangesEachRound)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 4.0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = 39.948;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(20.0);

    cpu::path::Remd remd({100.0, 200.0, 300.0, 400.0}, 1.0, 5, 42);
    remd.set_program_builder(&build_lj, nullptr);
    remd.run(f, /*n_exchanges=*/4);
    EXPECT_EQ(remd.exchange_attempts(), 6);
    // Accepts may be 0 for short run; still a valid outcome.
    EXPECT_GE(remd.exchange_accepts(), 0);
    EXPECT_LE(remd.exchange_accepts(), remd.exchange_attempts());
    EXPECT_EQ(f.nlocal(), 2);
}

TEST(Remd, ConstructorRejectsNonMonotoneTemperatures)
{
    EXPECT_THROW(cpu::path::Remd({300.0, 200.0}, 1.0, 1, 1), std::invalid_argument);
}

TEST(Remd, SetThermostatTauRejectsNonPositiveTimeAndLateCalls)
{
    cpu::Frame f = lj_block(2, 4.0);
    cpu::path::Remd remd({100.0, 200.0}, 1.0, 1, 1);
    remd.set_program_builder(&build_lj, nullptr);
    EXPECT_THROW(remd.set_thermostat_tau(-1.0), std::invalid_argument);
    EXPECT_EQ(remd.thermostat_tau(), 100.0);
    remd.run(f, 1);
    EXPECT_THROW(remd.set_thermostat_tau(50.0), std::logic_error);
    EXPECT_THROW(remd.set_units("metal"), std::logic_error);
}

namespace exchange = cpu::path::internal;

TEST(Remd, ExchangeProbabilityMatchesSugitaOkamotoPins)
{
    const double kb = units::from_style("metal").boltzmann_constant();
    EXPECT_NEAR(exchange::exchange_probability(kb, 200, 600, 0.1, 0), 1, 1e-12);
    EXPECT_NEAR(exchange::exchange_probability(kb, 200, 600, 0, 0), 1, 1e-12);
    EXPECT_NEAR(exchange::exchange_probability(kb, 200, 600, 0, 0.03), 0.3133445760074662, 1e-12);
    EXPECT_EQ(exchange::exchange_probability(kb, 200, 600, 0, 100), 0);
}

TEST(Remd, SwapReplicasPairsByTagAndRescalesVelocities)
{
    auto a = lj_block(2, 4);
    auto b = a;
    std::swap(b.span(kAtom_tag)[0], b.span(kAtom_tag)[1]);
    a.span(kAtom_x)[0] = 3;
    b.span(kAtom_x)[1] = 11;
    a.span(kAtom_vx)[0] = 7;
    b.span(kAtom_vx)[1] = 4;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        a.span(key)[0] = 11;
        b.span(key)[1] = -7;
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        a.span(kAtom_image)(0, axis) = 2 + axis;
        b.span(kAtom_image)(1, axis) = -1 - axis;
    }
    a.meta.get(kEnergy) = 2;
    b.meta.get(kEnergy) = 9;
    a.meta.get(kEnergyBond) = 2;
    b.meta.get(kEnergyBond) = 9;
    a.meta.get(kKinetic) = 3;
    b.meta.get(kKinetic) = 8;
    a.meta.get(kStressKinetic)[0] = 6;
    b.meta.get(kStressKinetic)[0] = 16;
    a.meta.get(kThermostatEnergy) = 1;
    b.meta.get(kThermostatEnergy) = -2;
    exchange::swap_replicas(a, b, 100, 400);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        EXPECT_EQ(a.span(key)[0], -7);
        EXPECT_EQ(b.span(key)[1], 11);
    }
    for (int axis = 0; axis < 3; ++axis)
    {
        EXPECT_EQ(a.span(kAtom_image)(0, axis), -1 - axis);
        EXPECT_EQ(b.span(kAtom_image)(1, axis), 2 + axis);
    }
    EXPECT_EQ(a.meta.get(kKinetic), 2);
    EXPECT_EQ(b.meta.get(kKinetic), 12);
    EXPECT_EQ(a.meta.get(kStressKinetic)[0], 4);
    EXPECT_EQ(b.meta.get(kStressKinetic)[0], 24);
    EXPECT_EQ(a.meta.get(kConserved), 12);
    EXPECT_EQ(b.meta.get(kConserved), 12);
    EXPECT_EQ(a.span(kAtom_x)[0], 11);
    EXPECT_EQ(b.span(kAtom_x)[1], 3);
    EXPECT_EQ(a.span(kAtom_vx)[0], 2);
    EXPECT_EQ(b.span(kAtom_vx)[1], 14);
    EXPECT_EQ(a.meta.get(kEnergy), 9);
    EXPECT_EQ(b.meta.get(kEnergy), 2);
    EXPECT_EQ(a.meta.get(kEnergyBond), 9);
    EXPECT_EQ(b.meta.get(kEnergyBond), 2);
}

TEST(Remd, CollapseColdRestoresInputOrderAndRejectsUnknownTags)
{
    auto frame = lj_block(2, 4);
    cpu::IdentityReplication ladder({200, 600});
    cpu::ReplicaSet band(frame, ladder);
    auto& cold = band.frame(0);
    std::swap(cold.span(kAtom_tag)[0], cold.span(kAtom_tag)[1]);
    cold.span(kAtom_x)[1] = 12;
    cold.meta.get(kEnergy) = 17;
    exchange::collapse_cold(band, ladder, frame);
    EXPECT_EQ(frame.span(kAtom_x)[0], 12);
    EXPECT_EQ(frame.meta.get(kEnergy), 17);
    EXPECT_EQ(cold.span(kAtom_tag)[0], 2);
    EXPECT_EQ(cold.span(kAtom_x)[1], 12);
    cold.span(kAtom_tag)[0] = 99;
    EXPECT_THROW(exchange::collapse_cold(band, ladder, frame), std::invalid_argument);
}

TEST(Remd, RunRefreshesIndependentListsAcrossAcceptedCutoffCrossing)
{
    // Free drift from r=2.52. At seed 12 only the hot dimer enters r<2.5,
    // so U_cold=0 > U_hot and the first proposal must be accepted. The normal
    // numbers depend on the standard library: 12 holds for libstdc++ and libc++.
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12.);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_x)[i] = 6 + (i == 0 ? -1.26 : 1.26);
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 6;
    }
    cpu::NeighborList<> cold(2.5, .01);
    cpu::NeighborList<> hot(2.5, .01);
    std::array lists{&cold, &hot};
    constexpr double dt = .02;
    cpu::path::Remd driver({1, 2}, dt, 1, 12);
    driver.set_thermostat_tau(1e30);
    driver.set_program_builder(
        [](cpu::md::MD& md, double t, void* data) {
            const auto& providers = *static_cast<decltype(lists)*>(data);
            md.set_neighbor_ref(*providers[t == 1 ? 0 : 1]);
            md.set_evaluator(cpu::PairLJCut{1., 1., 2.5});
        },
        &lists);
    EXPECT_THROW((void)driver.replica(0), std::out_of_range);
    EXPECT_EQ(driver.assignment(), (std::vector<int>{0, 1}));
    driver.run(f, 1);
    EXPECT_EQ(driver.assignment(), (std::vector<int>{1, 0}));
    ASSERT_EQ(driver.exchange_accepts(), 1);
    ASSERT_GE(cold.n_rebuilds(), 2);
    ASSERT_GE(hot.n_rebuilds(), 2);
    const auto old_cold = cold.n_rebuilds();
    const auto old_hot = hot.n_rebuilds();
    const auto slot = driver.replica(0);
    const auto other = driver.replica(1);
    EXPECT_EQ(other.meta.get(kEnergyPair), 0.);
    EXPECT_EQ(other.span(kAtom_fx)[0], 0.);
    const double dx = slot.span(kAtom_x)[0] - slot.span(kAtom_x)[1];
    const double dy = slot.span(kAtom_y)[0] - slot.span(kAtom_y)[1];
    const double dz = slot.span(kAtom_z)[0] - slot.span(kAtom_z)[1];
    const double r2 = dx * dx + dy * dy + dz * dz;
    ASSERT_LT(r2, 2.5 * 2.5);
    const double q = 1. / (r2 * r2 * r2);
    const double fx = 24 * q * (2 * q - 1) * dx / r2;
    EXPECT_NEAR(slot.span(kAtom_fx)[0], fx, 1e-12);
    const double x = slot.span(kAtom_x)[0] + dt * (slot.span(kAtom_vx)[0] + .5 * dt * fx);
    EXPECT_THROW(driver.set_program_builder(&build_lj), std::logic_error);
    EXPECT_THROW((void)driver.replica(2), std::out_of_range);
    auto changed = f;
    changed.span(kAtom_tag)[0] = 3;
    EXPECT_THROW(driver.run(changed, 1), std::invalid_argument);
    cpu::Frame wrong_size(3);
    EXPECT_THROW(driver.run(wrong_size, 1), std::invalid_argument);
    driver.run(f, 1);
    EXPECT_EQ(driver.exchange_attempts(), 1);
    EXPECT_NEAR(f.span(kAtom_x)[0], x, 1e-12);
    EXPECT_EQ(driver.assignment(), (std::vector<int>{1, 0}));
    EXPECT_NEAR(slot.span(kAtom_fx)[0], fx, 1e-12);
    EXPECT_GT(cold.n_rebuilds(), old_cold);
    EXPECT_GT(hot.n_rebuilds(), old_hot);
}

TEST(Remd, ExchangeRoundKeepsRejectedConfigurations)
{
    auto frame = lj_block(2, 4);
    cpu::IdentityReplication ladder({1, 2});
    cpu::ReplicaSet band(frame, ladder);
    auto& cold = band.frame(0);
    auto& hot = band.frame(1);
    cold.meta.get(kEnergy) = 0;
    hot.meta.get(kEnergy) = 2;
    cold.span(kAtom_fx)[0] = 1;
    hot.span(kAtom_fx)[0] = -1;
    hot.span(kAtom_x)[0] = 3;
    BigInt attempts = 0;
    BigInt accepts = 0;
    std::vector<int> assignment{1, 0};
    // exp(-1) < .5
    exchange::exchange_round(band, 1, true, [](int) { return .5; }, attempts, accepts, assignment);
    EXPECT_EQ(assignment, (std::vector<int>{1, 0}));
    EXPECT_EQ(attempts, 1);
    EXPECT_EQ(accepts, 0);
    EXPECT_EQ(cold.span(kAtom_fx)[0], 1);
    EXPECT_EQ(hot.span(kAtom_fx)[0], -1);
    EXPECT_EQ(cold.span(kAtom_x)[0], 2);
    EXPECT_EQ(hot.span(kAtom_x)[0], 3);
}

namespace
{
constexpr atv_test::replica::Ladder slots{{{1, 1}, {1, 2}, {1, 3}, {1, 4}}};

void configure_spring(cpu::path::Remd& driver, double tau)
{
    driver.set_units("lj");
    driver.set_thermostat_tau(tau);
    driver.set_program_builder([](cpu::md::MD& md, double, void*) { md.set_evaluator(cpu::BondHarmonic{{1.}, {2.}}); });
}
} // namespace

TEST(Remd, ReplicaTracksFrozenSpringWalkers)
{
    for (auto delta : {std::array{1., 2., 2.}, std::array{3., 0., 0.}})
    {
        SCOPED_TRACE(delta[0]);
        cpu::path::Remd driver({1, 4, 9, 16}, 1e-20, 1, 11);
        configure_spring(driver, 1.);
        atv_test::replica::check_frozen(driver, slots, delta);
    }
}

TEST(Remd, ReplicaReportsVerletMotionAndSlotTensors)
{
    cpu::path::Remd driver({1, 4, 9, 16}, 0.001, 1, 11);
    configure_spring(driver, 1e20);
    atv_test::replica::check_verlet(driver, slots);
}

TEST(Remd, RunContinuesAfterEditingReplicaCopy)
{
    cpu::path::Remd split({1, 4, 9, 16}, 0.001, 1, 11);
    cpu::path::Remd whole({1, 4, 9, 16}, 0.001, 1, 11);
    configure_spring(split, 0.1);
    configure_spring(whole, 0.1);
    atv_test::replica::check_continuation(split, whole);
}
