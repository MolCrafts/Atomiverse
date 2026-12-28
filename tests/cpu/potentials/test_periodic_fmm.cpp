#include "atomiverse/cpu/potentials/periodic_fmm.h"
#include <gtest/gtest.h>
using namespace ATV;
TEST(PeriodicFMM, ConstructorRejectsInvalidTruncation) {
    EXPECT_THROW(cpu::PeriodicFMM(0), std::invalid_argument);
    EXPECT_THROW(cpu::PeriodicFMM(32, 1), std::invalid_argument);
}
TEST(PeriodicFMM, LaunchMatchesCesiumChlorideMadelungEnergy) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(2);
    cpu::Context runtime;
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = i + .25;
        f.span(kAtom_charge)[i] = i ? -1 : 1;
    }
    f.meta.get(kEnergy) = 0;
    cpu::PeriodicFMM solver;
    solver.build({runtime, f});
    solver.launch({runtime, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergy), -1.76267477307099 / std::sqrt(3.), 1e-10);
}
