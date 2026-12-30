#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/vibration/hessian_result.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cpu/vibration/thermochem.h"

using namespace ATV;
using namespace ATV::cpu::vib;

TEST(Thermochem, LaunchUsesOnlyPositiveModesAndPreservesImaginaryCount)
{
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
    const double frequency = std::numbers::ln2 * nist::BOLTZMANN * t / (100 * nist::LIGHT_SPEED_SI * nist::PLANCK);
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

TEST(Thermochem, HeatCapacitiesDifferentiateOnlyPositiveModes)
{
    // x = ln(2) gives exp(-x) = 1/2 and Cv/kB = 2 ln(2)^2.
    constexpr double kb = nist::BOLTZMANN / nist::HARTREE2J;
    constexpr double t = 350;
    constexpr double frequency = std::numbers::ln2 * nist::BOLTZMANN * t / (100 * nist::LIGHT_SPEED_SI * nist::PLANCK);
    HessianResult result;
    result.n_atoms = 3;
    result.frequencies = {-frequency, 0., frequency};
    result.n_imaginary = 1;
    const auto [cv, cp] = Thermochem::heat_capacities(result, t);
    EXPECT_NEAR(cv, kb * (3 + 2 * std::numbers::ln2 * std::numbers::ln2), 1e-19);
    EXPECT_NEAR(cp - cv, kb, 1e-20);
    EXPECT_EQ(result.n_imaginary, 1);
    EXPECT_EQ(result.frequencies(0), -frequency);
    EXPECT_EQ(result.frequencies(1), 0.);
    EXPECT_EQ(result.frequencies(2), frequency);
}

TEST(Thermochem, HeatCapacitiesRecoverAtomicAndLinearLimits)
{
    constexpr double kb = nist::BOLTZMANN / nist::HARTREE2J;
    HessianResult result;
    result.n_atoms = 1;
    EXPECT_DOUBLE_EQ(Thermochem::heat_capacities(result, 300).first, 1.5 * kb);
    result.n_atoms = 2;
    result.is_linear = true;
    result.frequencies = {1e-30};
    EXPECT_DOUBLE_EQ(Thermochem::heat_capacities(result, 300).first, 3.5 * kb);
    result.frequencies = {3000.};
    EXPECT_DOUBLE_EQ(Thermochem::heat_capacities(result, 1).first, 2.5 * kb);
}

TEST(Thermochem, HeatCapacitiesRejectInvalidTemperatureOrSpectrum)
{
    HessianResult result;
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)Thermochem::heat_capacities(result, 300), std::invalid_argument);
    result.n_atoms = 1;
    for (double temperature : {-1., 0., inf, nan})
        EXPECT_THROW((void)Thermochem::heat_capacities(result, temperature), std::invalid_argument);
    result.n_atoms = 2;
    EXPECT_THROW((void)Thermochem::heat_capacities(result, 300), std::invalid_argument);
    result.is_linear = true;
    EXPECT_THROW((void)Thermochem::heat_capacities(result, 300), std::invalid_argument);
    for (double frequency : {-inf, inf, nan})
    {
        result.frequencies = {frequency};
        EXPECT_THROW((void)Thermochem::heat_capacities(result, 300), std::invalid_argument);
    }
}

TEST(Thermochem, LaunchDefersUntilFinalize)
{
    cpu::Context context;
    cpu::Frame frame(1);
    HessianWorkspace ws;
    ws.allocate(1);
    Thermochem(&ws).launch({context, frame, 0, 5});
    EXPECT_FALSE(ws.thermo_ready);
}
