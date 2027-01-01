/// @file tests/cpu/electronic/test_cpmd.cpp
/// @brief Unit tests of `cpu::electronic::Cpmd` (cpu/electronic/cpmd.h).

#include "atomiverse/cpu/electronic/cpmd.h"

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

using ATV::cpu::electronic::Cpmd;
using ATV::cpu::electronic::ElectronicThermostat;
using ATV::cpu::linalg::RealMatrix;

// One free electron (H = 0, S = 1): RATTLE keeps |C| = 1, so only the velocity
// normal to C survives and only the thermostat can change its norm.
TEST(Cpmd, AdvanceCoolsElectronsAboveTheThermostatTarget)
{
    RealMatrix identity = xt::eye<double>(2);
    RealMatrix zero = xt::zeros<double>({2, 2});
    RealMatrix c{{1.0}, {0.0}};
    RealMatrix velocity{{0.0}, {1e-3}};

    Cpmd free;
    Cpmd cooled;
    cooled.set_thermostat(ElectronicThermostat{1e-6, 0.5});
    for (auto* cp : {&free, &cooled})
    {
        cp->seed(c, velocity);
        EXPECT_DOUBLE_EQ(cp->kinetic_ha(), 0.5 * cp->mu() * 1e-6);
        for (int step = 0; step < 20; ++step)
            cp->advance(zero, identity, 0.02);
    }
    EXPECT_NEAR(free.kinetic_ha(), 2e-4, 1e-10);
    EXPECT_EQ(free.xi(), 0);
    EXPECT_LT(cooled.kinetic_ha(), free.kinetic_ha());
    EXPECT_GT(cooled.xi(), 0);
}

// One step that turns the orbital by more than the constraint can follow is an
// error, not a silently re-orthonormalized orbital.
TEST(Cpmd, AdvanceRefusesAStepThatTheConstraintCannotFollow)
{
    const RealMatrix identity = xt::eye<double>(2);
    const RealMatrix zero = xt::zeros<double>({2, 2});
    Cpmd cp;
    cp.seed(RealMatrix{{1.0}, {0.0}}, RealMatrix{{0.0}, {10.0}});
    EXPECT_THROW(cp.advance(zero, identity, 1.0), std::runtime_error);

    using ATV::cpu::linalg::CplxMatrix;
    ATV::cpu::electronic::CpmdCplx complex;
    complex.seed(CplxMatrix{{1.0}, {0.0}}, CplxMatrix{{0.0}, {10.0}});
    EXPECT_THROW(complex.advance(CplxMatrix(zero), CplxMatrix(identity), 1.0), std::runtime_error);
}
