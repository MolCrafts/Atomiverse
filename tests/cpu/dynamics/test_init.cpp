/// @file tests/cpu/dynamics/test_init.cpp
/// @brief Unit tests of `cpu::md::InitVelocity` (the mass check) and
///        `cpu::md::ZeroMomentum` (cpu/dynamics/init.h): the interval check and the LAMMPS `fix momentum N linear 1 1 1`
///        cadence, which keys on the MD step (`ntimestep % N`).
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/init.h"
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{

/// Two atoms of masses 1 and 3 whose total momentum is +4 along x.
ATV::cpu::Frame drifting_pair()
{
    ATV::cpu::Frame frame(2);
    frame.span(ATV::kAtom_mass)[0] = 1;
    frame.span(ATV::kAtom_mass)[1] = 3;
    frame.span(ATV::kAtom_vx)[0] = 1;
    frame.span(ATV::kAtom_vx)[1] = 1;
    return frame;
}

double momentum_x(ATV::cpu::Frame& frame)
{
    return frame.span(ATV::kAtom_mass)[0] * frame.span(ATV::kAtom_vx)[0] +
           frame.span(ATV::kAtom_mass)[1] * frame.span(ATV::kAtom_vx)[1];
}

} // namespace

TEST(ZeroMomentum, ConstructorRejectsNonPositiveInterval)
{
    EXPECT_THROW(ATV::cpu::md::ZeroMomentum{0}, std::invalid_argument);
    EXPECT_THROW(ATV::cpu::md::ZeroMomentum{-3}, std::invalid_argument);
}

TEST(ZeroMomentum, LaunchRemovesDriftOnlyOnStepsDivisibleByInterval)
{
    ATV::cpu::Context context;
    ATV::cpu::md::ZeroMomentum zero{4};
    const int slot = ATV::slot_of(ATV::md::Phase::end_of_step);
    for (const ATV::BigInt step : {1, 2, 3, 5, 6})
    {
        ATV::cpu::Frame frame = drifting_pair();
        zero.launch({context, frame, slot, step});
        EXPECT_DOUBLE_EQ(momentum_x(frame), 4) << "step " << step;
    }
    // The decision follows the step, not how often launch() ran before.
    for (const ATV::BigInt step : {0, 4, 8})
    {
        ATV::cpu::Frame frame = drifting_pair();
        zero.launch({context, frame, slot, step});
        EXPECT_NEAR(momentum_x(frame), 0, 1e-15) << "step " << step;
    }
}

TEST(InitVelocity, BuildLeavesOnlyADeclaredMasslessSiteAtRest)
{
    ATV::cpu::Frame frame(3);
    for (int i = 0; i < 3; ++i)
        frame.span(ATV::kAtom_tag)[i] = i + 1;
    frame.span(ATV::kAtom_mass)[0] = 1;
    frame.span(ATV::kAtom_mass)[1] = 3;
    ATV::cpu::Context context;
    context.md.n_dof_global = 3;
    ATV::cpu::md::InitVelocity init(1.5, 11);
    EXPECT_THROW(init.build({context, frame}), std::invalid_argument);
    context.md.n_massless_sites = 1;
    init.build({context, frame});
    EXPECT_NEAR(momentum_x(frame), 0, 1e-14);
    EXPECT_NE(frame.span(ATV::kAtom_vx)[0], 0);
    for (const auto& key : {ATV::kAtom_vx, ATV::kAtom_vy, ATV::kAtom_vz})
        EXPECT_EQ(frame.span(key)[2], 0);
}
