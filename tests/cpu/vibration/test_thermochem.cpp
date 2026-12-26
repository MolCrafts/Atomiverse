#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cpu/vibration/thermochem.h"

using namespace ATV;
using namespace ATV::cpu::vib;

TEST(Thermochem, LaunchUsesOnlyPositiveModesAndPreservesImaginaryCount) {
    cpu::Context context;
    context.units = units::from_style("metal");
    cpu::Frame frame(3);
    HessianWorkspace ws;
    ws.allocate(3);
    ws.mass_amu = {12., 12., 12.};
    ws.r0 = {0., 0., 0., 1., 0., 0., 0., 1., 0.};
    // At theta/T = ln(2) the mean occupation is exactly one.
    const double t = 350.;
    const double rt = nist::BOLTZMANN * t / nist::HARTREE2J;
    const double frequency = std::log(2.) * nist::BOLTZMANN * t
                             / (100 * nist::LIGHT_SPEED_SI * nist::PLANCK);
    ws.frequencies = {-frequency, 0., frequency};
    ws.n_imaginary = 1;
    Thermochem thermo(&ws, t, 2., 3, 1);
    thermo.launch({context, frame, 0, 18});
    ASSERT_TRUE(ws.thermo_ready);
    EXPECT_EQ(ws.n_imaginary, 1);
    EXPECT_NEAR(ws.zpe, 0.5 * rt * std::log(2.), 1e-16);
    EXPECT_NEAR(ws.s_vib, 2 * rt / t * std::log(2.), 1e-18);
    EXPECT_NEAR(ws.u_tot, rt * (3 + 1.5 * std::log(2.)), 1e-16);
    EXPECT_NEAR(ws.s_elec, rt / t * std::log(3.), 1e-18);
}

TEST(Thermochem, LaunchDefersUntilFinalize) {
    cpu::Context context;
    cpu::Frame frame(1);
    HessianWorkspace ws;
    ws.allocate(1);
    Thermochem(&ws).launch({context, frame, 0, 5});
    EXPECT_FALSE(ws.thermo_ready);
}
