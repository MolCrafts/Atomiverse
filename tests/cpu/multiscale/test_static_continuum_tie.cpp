/// @file tests/cpu/multiscale/test_static_continuum_tie.cpp
/// @brief Equilibrium of an axial bar with a spring at its free end.
#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <stdexcept>

#include "atomiverse/cpu/multiscale/static_continuum_tie.h"
#include "solid_helpers.h"

namespace
{
using namespace ATV;
using cpu::StaticContinuumTie;
using solid_test::bar_with_atom;

constexpr auto ux = cpu::fem::AxialBar::kUnknowns[0];

cpu::fem::StaticProblem bar_problem()
{
    cpu::fem::StaticProblem problem;
    problem.set_element(std::make_shared<cpu::fem::LinearSegment>());
    problem.set_weak_form(std::make_shared<cpu::fem::AxialBar>(8));
    problem.set_linear_solver(std::make_shared<cpu::fem::BandCholesky>());
    return problem;
}

TEST(StaticContinuumTie, ConstructorRejectsInvalidSpringsAndConduction)
{
    auto problem = bar_problem();
    for (const double k :
         {0.0, -1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(StaticContinuumTie(problem, k), std::invalid_argument);
    problem.set_weak_form(std::make_shared<cpu::fem::Conduction>(1));
    EXPECT_THROW(StaticContinuumTie(problem, 12), std::invalid_argument);
}

TEST(StaticContinuumTie, CalcEnergyMinimizesSpringsInSeries)
{
    auto frame = bar_with_atom();
    // Hooke's law: EA/L = 4 and k = 12 give effective stiffness 3.
    // The atom is a quarter length unit from its point, one box away.
    frame.span(kAtom_x)[0] = 50.25;
    frame.span(ux.value)[0] = 9;
    const StaticContinuumTie tie(bar_problem(), 12);
    EXPECT_NEAR(tie.calc_energy(frame), 3.0 / 32, 1e-13);
    EXPECT_NEAR(frame.span(ux.value)[0], 3.0 / 16, 1e-13);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -0.75, 1e-13);
    EXPECT_NEAR(frame.span(cpu::kNodeTieForce[0])[0], 0.75, 1e-13);
    EXPECT_NEAR(frame.span(cpu::kNodeReaction[0])[1], -0.75, 1e-13);
}

TEST(StaticContinuumTie, CalcForcesRecoversRigidReactionsWithoutFreeEquations)
{
    auto frame = bar_with_atom();
    // The support cancels the full spring force k delta on every axis.
    frame.span(ux.held)[0] = 1;
    frame.span(kAtom_y)[0] = 0.25;
    const StaticContinuumTie tie(bar_problem(), 12);
    tie.calc_forces(frame);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], -3);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kNodeTieForce[1])[0], 3);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kNodeReaction[1])[0], -3);
    EXPECT_DOUBLE_EQ(frame.meta.get(cpu::kStoredEnergy), 0.375);
}

TEST(StaticContinuumTie, CalcForcesRejectsChangedImage)
{
    auto frame = bar_with_atom();
    frame.span(ux.held)[0] = 1;
    frame.span(ux.value)[0] = 26;
    EXPECT_THROW(StaticContinuumTie(bar_problem(), 12).calc_forces(frame), std::invalid_argument);
}

TEST(StaticContinuumTie, CalcEnergyRejectsGhostsAndInvalidAttachments)
{
    auto frame = bar_with_atom();
    const StaticContinuumTie tie(bar_problem(), 12);
    frame.span(cpu::kTieNodes)(0, 1) = 2;
    EXPECT_THROW(tie.calc_energy(frame), std::invalid_argument);
    frame = bar_with_atom();
    frame.span(cpu::kTieWeights)(0, 0) = 0.5;
    EXPECT_THROW(tie.calc_energy(frame), std::invalid_argument);
    frame = bar_with_atom();
    frame.span(cpu::kTieAtom)[0] = 1;
    EXPECT_THROW(tie.calc_energy(frame), std::invalid_argument);
    frame = bar_with_atom();
    frame.set_nlocal(0);
    frame.set_nghost(1);
    EXPECT_THROW(tie.calc_energy(frame), std::invalid_argument);
    frame = bar_with_atom();
    frame.blocks.erase("ties");
    EXPECT_THROW(tie.calc_energy(frame), std::invalid_argument);
}

} // namespace
