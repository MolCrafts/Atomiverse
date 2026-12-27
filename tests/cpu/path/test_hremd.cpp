#include "atomiverse/cpu/path/hremd.h"
#include <gtest/gtest.h>

using namespace ATV;

TEST(HRemd, RunRejectsNonPositiveThermostatTau) {
    cpu::Frame f(2);
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 39.948;
    cpu::path::HRemd h({0., 1.});
    h.thermostat_tau = 50.;
    EXPECT_DOUBLE_EQ(h.thermostat_tau, 50.);
    h.thermostat_tau = 0.;
    h.set_program_builder([](cpu::md::MD&, double, void*) { FAIL(); });
    h.set_energy_fn([](const cpu::Frame&, double, void*) { return 0.; });
    EXPECT_THROW(h.run(f, 1), std::invalid_argument);
}
