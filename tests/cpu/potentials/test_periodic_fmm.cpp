#include "atomiverse/cpu/potentials/periodic_fmm.h"
#include <gtest/gtest.h>
using namespace ATV;
TEST(PeriodicFMM, ConstructorRejectsInvalidTruncation)
{
    EXPECT_THROW(cpu::PeriodicFMM(0), std::invalid_argument);
    EXPECT_THROW(cpu::PeriodicFMM(32, 1), std::invalid_argument);
}
TEST(PeriodicFMM, LaunchMatchesCesiumChlorideMadelungEnergy)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(2);
    cpu::Context runtime;
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = i + .25;
        f.span(kAtom_charge)[i] = i ? -1 : 1;
    }
    f.meta.get(kEnergy) = 0;
    cpu::PeriodicFMM solver;
    solver.build({runtime, f});
    solver.launch({runtime, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergy), -1.76267477307099 / std::sqrt(3.), 1e-10);
}

TEST(PeriodicFMM, BuildRejectsUnsupportedBoundaries)
{
    cpu::Context runtime;
    cpu::Frame f(2);
    cpu::PeriodicFMM solver;
    f.box = cpu::Box::orthorhombic(1, 1, 2);
    EXPECT_THROW(solver.build({runtime, f}), std::invalid_argument);
    f.box = cpu::Box(cpu::Box::cubic(1).cell(), {true, false, true});
    EXPECT_THROW(solver.build({runtime, f}), std::invalid_argument);
    f.box = cpu::Box::cubic(1);
    runtime.mpi_size = 2;
    EXPECT_THROW(solver.build({runtime, f}), std::invalid_argument);
}
TEST(PeriodicFMM, LaunchRejectsNetChargeOrCellChange)
{
    cpu::Context runtime;
    cpu::Frame f(2);
    cpu::PeriodicFMM solver(8);
    f.box = cpu::Box::cubic(2);
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_charge)[1] = 0;
    solver.build({runtime, f});
    EXPECT_THROW(solver.launch({runtime, f, 0, 0}), std::invalid_argument);
    f.box = cpu::Box::cubic(3);
    EXPECT_THROW(solver.launch({runtime, f, 0, 0}), std::runtime_error);
}
