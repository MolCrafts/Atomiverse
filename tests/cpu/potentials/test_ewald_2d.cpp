#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/ewald_2d.h"
#include "cpu/potentials/ghost_charge_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;

TEST(Ewald2D, ConstructorRejectsInvalidSplit) {
    EXPECT_THROW(cpu::Ewald2D(0, 4), std::invalid_argument);
    EXPECT_THROW(cpu::Ewald2D(1, INFINITY), std::invalid_argument);
    EXPECT_THROW(cpu::Ewald2D(1, 4, NAN), std::invalid_argument);
}

TEST(Ewald2D, BuildRejectsInvalidSlabAndMultipleRanks) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    cpu::Context runtime;
    cpu::Ewald2D solver(1.4, 4.5);
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_charge)[1] = 0;
    EXPECT_THROW(solver.build({runtime, f}), std::invalid_argument);
    f.span(kAtom_charge)[1] = -1;
    const auto cell = f.box.cell();
    f.box = cpu::Box(cell, {false, true, true});
    EXPECT_THROW(solver.build({runtime, f}), std::invalid_argument);
    f.box = cpu::Box(cell, {true, false, true});
    EXPECT_THROW(solver.build({runtime, f}), std::invalid_argument);
    f.box = cpu::Box::cubic(9);
    EXPECT_THROW(solver.build({runtime, f}), std::invalid_argument);
    f.box = cpu::Box::cubic(10);
    runtime.mpi_size = 2;
    EXPECT_THROW(solver.build({runtime, f}), std::invalid_argument);
}

TEST(Ewald2D, LaunchAccumulatesSheetForceAndExtensiveVirial) {
    cpu::Frame f(2);
    f.box = cpu::Box::orthorhombic(10, 10, 100);
    cpu::Context runtime;
    cpu::md::PairList list;
    list.inum = 2;
    list.ilist = {0, 1};
    list.numneigh = {0, 0};
    list.firstneigh = {0, 0};
    list.version = 1;
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_charge)[i] = i ? -1 : 1;
        f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = 1;
        f.span(kAtom_z)[i] = 1 + 80 * i;
        f.span(kAtom_fz)[i] = 2;
    }
    f.meta.get(kEnergy) = 1;
    f.meta.get(kEnergyPair) = 0;
    f.meta.get(kStress)[2] = 3;
    cpu::Ewald2D solver(.4, 4.5);
    solver.build({runtime, f});
    EXPECT_THROW(solver.launch({runtime, f, 0, 0}), std::runtime_error);
    runtime.md.pair_list = &list;
    solver.launch({runtime, f, 0, 0});
    const double field = 2 * units::pi / 100;
    EXPECT_NEAR(f.span(kAtom_fz)[0], 2 + field, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fz)[1], 2 - field, 1e-12);
    EXPECT_NEAR(f.meta.get(kStress)[2], 3 - 80 * field, 1e-12);
    EXPECT_NEAR(f.meta.get(kEnergy), 1 + f.meta.get(kEnergyPair), 1e-13);

    // Translate both ions by 20. Only the second crosses the storage cell.
    f.span(kAtom_z)[0] = 21;
    f.span(kAtom_z)[1] = 1;
    f.span(kAtom_image)(1, 2) = 1;
    solver.launch({runtime, f, 0, 0});
    EXPECT_NEAR(f.span(kAtom_fz)[0], 2 + 2 * field, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fz)[1], 2 - 2 * field, 1e-12);
    EXPECT_NEAR(f.meta.get(kStress)[2], 3 - 160 * field, 1e-12);
}

TEST(Ewald2D, DeclareGhostsRequestsStableCharge) {
    atv_test::potentials::expect_declares_ghost_charge_read_at_stable_freshness(
        cpu::Ewald2D{1.35, 4.7});
}
