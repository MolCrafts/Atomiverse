/// @file tests/cpu/path/test_remd.cpp
/// @brief Unit tests of `cpu::path::Remd` (cpu/path/remd.h): constructor
///        and `run()` argument guards, and the exchange bookkeeping of a short
///        run on two Lennard-Jones atoms.
#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/internal/remd_exchange.h"
#include "atomiverse/cpu/path/remd.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

using namespace ATV;

namespace {
void build_lj(cpu::md::MD& md, double /*T*/, void*) {
    md.set_evaluator(cpu::PairLJCut{0.0104, 3.4, 8.5});
    md.set_neighbor(cpu::md::NeighborList<>{8.5, 0.3});
}

/// Argon-ish simple-cubic block, dense enough that the pair energy is real.
cpu::Frame lj_block(int side, double spacing) {
    const int n = side * side * side;
    cpu::Frame f(n);
    int row = 0;
    for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j)
            for (int k = 0; k < side; ++k) {
                f.span(kAtom_x)[row] = (i + 0.5) * spacing;
                f.span(kAtom_y)[row] = (j + 0.5) * spacing;
                f.span(kAtom_z)[row] = (k + 0.5) * spacing;
                f.span(kAtom_mass)[row] = 39.948;
                f.span(kAtom_type)[row] = 0;
                f.span(kAtom_tag)[row] = row + 1;
                ++row;
            }
    f.box = cpu::Box::cubic(side * spacing);
    f.rebuild_tag_index(0, n);
    return f;
}
} // namespace

TEST(Remd, RunAttemptsExchangesEachRound) {
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = 4.0;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    for (int i = 0; i < 2; ++i) {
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

TEST(Remd, ConstructorRejectsNonMonotoneTemperatures) {
    EXPECT_THROW(cpu::path::Remd({300.0, 200.0}, 1.0, 1, 1),
                 std::invalid_argument);
}

TEST(Remd, RunRejectsNonPositiveThermostatTau) {
    cpu::Frame f = lj_block(2, 4.0);
    cpu::path::Remd remd({100.0, 200.0}, 1.0, 1, 1);
    remd.set_program_builder(&build_lj, nullptr);
    remd.thermostat_tau = -1.0;
    EXPECT_THROW(remd.run(f, 1), std::invalid_argument);
}

namespace exchange = cpu::path::internal;

TEST(Remd, ExchangeProbabilityMatchesSugitaOkamotoPins) {
    const double kb = units::from_style("metal").boltzmann_constant();
    EXPECT_NEAR(exchange::exchange_probability(kb, 200, 600, 0.1, 0), 1, 1e-12);
    EXPECT_NEAR(exchange::exchange_probability(kb, 200, 600, 0, 0), 1, 1e-12);
    EXPECT_NEAR(exchange::exchange_probability(kb, 200, 600, 0, 0.03),
                0.3133445760074662, 1e-12);
    EXPECT_EQ(exchange::exchange_probability(kb, 200, 600, 0, 100), 0);
}

TEST(Remd, ExchangeRoundUsesStrictDrawsAndAlternatesEdges) {
    auto frame = lj_block(2, 4);
    const double kb = units::from_style("metal").boltzmann_constant();
    cpu::IdentityReplication ladder({200, 600, 1800, 5400, 16200});
    cpu::ReplicaSet band(frame, ladder);
    int attempts = 0, accepts = 0;
    std::vector<int> edges;
    const double boundary =
        exchange::exchange_probability(kb, 200, 600, 0, 0.03);
    for (double draw : {0.2, 0.5, boundary, 0.0}) {
        band.frame(0).meta.get(kEnergy) = 0;
        band.frame(1).meta.get(kEnergy) = draw == 0 ? 100 : 0.03;
        exchange::exchange_round(
            band, kb, true,
            [&](int i) {
                edges.push_back(i);
                return i == 0 ? draw : 0.4;
            },
            attempts, accepts);
    }
    EXPECT_EQ(attempts, 8);
    EXPECT_EQ(accepts, 5);
    exchange::exchange_round(
        band, kb, false,
        [&](int i) {
            edges.push_back(i);
            return 0.99;
        },
        attempts, accepts);
    EXPECT_EQ(edges, (std::vector<int>{0, 2, 0, 2, 0, 2, 0, 2, 1, 3}));
    EXPECT_EQ(attempts, 10);
    EXPECT_EQ(accepts, 7);
    cpu::IdentityReplication pair({200, 600});
    cpu::ReplicaSet two(frame, pair);
    exchange::exchange_round(
        two, kb, false,
        [](int) {
            ADD_FAILURE();
            return 0.;
        },
        attempts, accepts);
    EXPECT_EQ(attempts, 10);
}

TEST(Remd, SwapReplicasPairsByTagAndRescalesVelocities) {
    auto a = lj_block(2, 4), b = a;
    std::swap(b.span(kAtom_tag)[0], b.span(kAtom_tag)[1]);
    a.span(kAtom_x)[0] = 3;
    b.span(kAtom_x)[1] = 11;
    a.span(kAtom_vx)[0] = 7;
    b.span(kAtom_vx)[1] = 4;
    a.meta.get(kEnergy) = 2;
    b.meta.get(kEnergy) = 9;
    a.meta.get(kEnergyBond) = 2;
    b.meta.get(kEnergyBond) = 9;
    exchange::swap_replicas(a, b, 100, 400);
    EXPECT_EQ(a.span(kAtom_x)[0], 11);
    EXPECT_EQ(b.span(kAtom_x)[1], 3);
    EXPECT_EQ(a.span(kAtom_vx)[0], 2);
    EXPECT_EQ(b.span(kAtom_vx)[1], 14);
    EXPECT_EQ(a.meta.get(kEnergy), 9);
    EXPECT_EQ(b.meta.get(kEnergy), 2);
    EXPECT_EQ(a.meta.get(kEnergyBond), 9);
    EXPECT_EQ(b.meta.get(kEnergyBond), 2);
}

TEST(Remd, CollapseColdRestoresInputOrderAndRejectsUnknownTags) {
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
    cold.span(kAtom_tag)[0] = 99;
    EXPECT_THROW(exchange::collapse_cold(band, ladder, frame),
                 std::runtime_error);
}
