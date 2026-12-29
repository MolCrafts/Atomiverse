/// @file tests/cpu/multiscale/test_static_continuum_tie.cpp
/// @brief Spring assembly and force recovery for a tied axial bar.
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
using cpu::linalg::RealVector;
using solid_test::bar_with_atom;

constexpr auto ux = cpu::fem::AxialBar::kUnknowns[0];

cpu::fem::StaticProblem bar_problem()
{
    struct BarSolver final : cpu::fem::LinearSolver
    {
        [[nodiscard]] RealVector solve(const cpu::fem::SparseMatrix& matrix, const RealVector& load) const override
        {
            // (EA/L + k) u = k delta, with delta = 1/4 after wrapping.
            if (matrix.size() != 1 || load.size() != 1)
                throw std::logic_error("expected one free bar displacement");
            double stiffness = 0;
            matrix.for_row(0, [&](int column, double value) {
                EXPECT_EQ(column, 0);
                stiffness = value;
            });
            EXPECT_DOUBLE_EQ(stiffness, 16);
            EXPECT_DOUBLE_EQ(load(0), 3);
            return {3.0 / 16};
        }
    };

    cpu::fem::StaticProblem problem;
    problem.set_element(std::make_shared<cpu::fem::LinearSegment>());
    problem.set_weak_form(std::make_shared<cpu::fem::AxialBar>(8));
    problem.set_linear_solver(std::make_shared<BarSolver>());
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

TEST(StaticContinuumTie, CalcEnergyAssemblesPeriodicSpringAndRecoversForces)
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
    const auto revision = frame.row_revision();
    tie.calc_forces(frame);
    EXPECT_EQ(frame.row_revision(), revision);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], -3);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kNodeTieForce[1])[0], 3);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kNodeReaction[1])[0], -3);
    EXPECT_DOUBLE_EQ(frame.meta.get(cpu::kStoredEnergy), 0.375);
}

TEST(StaticContinuumTie, CalcForcesFollowsReorderedTags)
{
    auto frame = bar_with_atom();
    frame.span(ux.held)[0] = 1;
    frame.set_capacity(2);
    frame.set_nlocal(2);
    frame.span(kAtom_tag)[1] = 17;
    frame.span(kAtom_x)[1] = 0.25;
    const StaticContinuumTie tie(bar_problem(), 12);
    tie.calc_forces(frame);
    EXPECT_EQ(frame.meta.get(cpu::kTagIndex).at(17), 1);

    // Tag 0 now occupies row 1. Its rigid spring gives -k delta = -3.
    frame.span(kAtom_tag)[0] = 17;
    frame.span(kAtom_tag)[1] = 0;
    tie.calc_forces(frame);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 0);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], -3);
}

TEST(StaticContinuumTie, CalcForcesRejectsDuplicateTags)
{
    auto frame = bar_with_atom();
    frame.set_capacity(2);
    frame.set_nlocal(2);
    frame.span(kAtom_tag)[1] = 17;
    frame.rebuild_tag_index(1, 2);
    frame.span(kAtom_tag)[1] = 0;
    EXPECT_THROW(StaticContinuumTie(bar_problem(), 12).calc_forces(frame), std::invalid_argument);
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
