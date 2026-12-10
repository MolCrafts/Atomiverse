/// @file tests/cpu/path/test_remd.cpp
/// @brief Unit tests of `cpu::path::Remd` (cpu/path/remd.h): constructor
///        and `run()` argument guards, and the exchange bookkeeping of a short
///        run on two Lennard-Jones atoms.
#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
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
    EXPECT_GT(remd.exchange_attempts(), 0);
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
