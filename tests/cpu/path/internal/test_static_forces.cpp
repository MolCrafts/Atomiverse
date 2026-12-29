/// @file tests/cpu/path/internal/test_static_forces.cpp
/// @brief Unit tests of `cpu::path::internal::StaticForces`
///        (cpu/path/internal/static_forces.h).
#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/internal/static_forces.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include "../../../support/model_surfaces.h"

namespace
{
using namespace ATV;
using atv_test::FrameFunction;
using cpu::path::internal::StaticForces;

cpu::Frame lj_pair(double x0, double x1)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    for (int i : {0, 1})
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = i ? x1 : x0;
    }
    return f;
}

/// Counts the calls and the live builds of one component.
class Counter final : public cpu::Potential
{
  public:
    int builds = 0, launches = 0, live = 0;
    [[nodiscard]] std::string name() const override { return "counter"; }
    void build(const cpu::BuildContext& /*ctx*/) override
    {
        ++builds;
        ++live;
    }
    void launch(const cpu::LaunchContext& /*ctx*/) override { ++launches; }
    void destroy(const cpu::DestroyContext& /*ctx*/) override { --live; }
};

TEST(StaticForces, EvaluateLeavesPositionsUnwrappedAtNeighborRebuild)
{
    StaticForces forces;
    forces.set_neighbor(cpu::NeighborList<>{2.5, .3});
    auto shifted = cpu::PairLJCut{1, 1, 2.5};
    shifted.set_energy_shift(false);
    forces.set_evaluator(std::move(shifted));
    auto f = lj_pair(9.4, 10.9);
    StaticForces::Session session(forces, f);
    // The second jump is far beyond the skin.
    for (double shift : {0., 37.})
    {
        f.span(kAtom_x)[0] = 9.4 + shift;
        f.span(kAtom_x)[1] = 10.9 + shift;
        forces.evaluate(f);
        const double s6 = std::pow(1.5, -6);
        EXPECT_EQ(f.span(kAtom_x)[1], 10.9 + shift);
        EXPECT_NEAR(f.meta.get(kEnergy), 4 * s6 * (s6 - 1), 1e-12);
        EXPECT_NEAR(f.meta.get(kEnergyPair), 4 * s6 * (s6 - 1), 1e-12);
        EXPECT_EQ(f.meta.get(kEnergyBond), 0);
        EXPECT_NEAR(f.span(kAtom_fx)[1], 24 * s6 * (2 * s6 - 1) / 1.5, 1e-12);
        EXPECT_EQ(f.span(kAtom_fx)[0], -f.span(kAtom_fx)[1]);
    }
    session.close();
}

TEST(StaticForces, EvaluateReusesNeighborsAfterTriclinicWrap)
{
    cpu::NeighborList<> neighbors{2.5, .3};
    StaticForces forces;
    forces.set_neighbor_ref(neighbors);
    forces.set_evaluator(cpu::PairLJCut{1, 1, 2.5});
    auto f = lj_pair(2, 5);
    auto h = Mat3::diagonal(10, 10, 10);
    h(0, 1) = 3;
    f.box = cpu::Box(h);
    f.span(kAtom_y)[0] = 1;
    f.span(kAtom_y)[1] = 12.5;
    StaticForces::Session session(forces, f);
    forces.evaluate(f);
    const int builds = neighbors.n_rebuilds();
    ASSERT_GT(builds, 0);
    // Removing lattice vector (3,10,0) leaves a pure y separation of 1.5.
    // Moving 0.125 stays below half the skin, moving 0.25 exceeds it.
    for (double dy : {.125, .25})
    {
        f.span(kAtom_y)[1] = 12.5 + dy;
        forces.evaluate(f);
        EXPECT_EQ(neighbors.n_rebuilds(), builds + (dy > .15));
        const double r = 1.5 + dy;
        const double s6 = std::pow(r, -6);
        EXPECT_NEAR(f.span(kAtom_fy)[1], 24 * s6 * (2 * s6 - 1) / r, 1e-12);
        EXPECT_DOUBLE_EQ(f.span(kAtom_y)[1], 12.5 + dy);
        EXPECT_EQ(f.span(kAtom_image)[4], 0);
    }
    session.close();
}

TEST(StaticForces, SessionKeepsComponentsAliveAndReleasesThemOnError)
{
    Counter counter;
    StaticForces forces;
    forces.set_evaluator_ref(counter);
    cpu::Frame f(1);
    {
        StaticForces::Session session(forces, f);
        forces.evaluate(f);
        forces.evaluate(f);
        EXPECT_EQ(counter.builds, 1);
        EXPECT_EQ(counter.launches, 2);
        session.close();
    }
    EXPECT_EQ(counter.live, 0);
    {
        StaticForces::Session session(forces, f);
        f.span(kAtom_x)[0] = NAN;
        EXPECT_THROW(forces.evaluate(f), std::domain_error);
        EXPECT_EQ(counter.live, 1);
    }
    EXPECT_EQ(counter.live, 0);
    f.span(kAtom_x)[0] = 0;
    StaticForces::Session session(forces, f);
    EXPECT_NO_THROW(forces.evaluate(f));
    session.close();
    EXPECT_EQ(counter.builds, 3);
}

TEST(StaticForces, EvaluateRejectsNonfiniteOutputAndChangedAtomCount)
{
    double energy = 0;
    double force = NAN;
    StaticForces forces;
    forces.set_evaluator(FrameFunction{[&](cpu::Frame& f) {
        f.meta.get(kEnergy) = energy;
        f.span(kAtom_fy)[0] = force;
    }});
    cpu::Frame f(1);
    cpu::Frame two(2);
    StaticForces::Session session(forces, f);
    EXPECT_THROW(forces.evaluate(f), std::domain_error);
    force = 0;
    energy = INFINITY;
    EXPECT_THROW(forces.evaluate(f), std::domain_error);
    EXPECT_THROW(forces.evaluate(two), std::invalid_argument);
}

TEST(StaticForces, MeasurePublishesFreeAtomsOnly)
{
    StaticForces forces;
    forces.set_evaluator(FrameFunction{[](cpu::Frame&) {}});
    cpu::Frame f(2);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    f.span(minimizer::kAtomFixed)[1] = 1;
    StaticForces::Session session(forces, f);
    f.span(kAtom_fx)[0] = 3;
    f.span(kAtom_fy)[0] = 4;
    f.span(kAtom_fx)[1] = 100;
    f.meta.get(kEnergy) = 2;
    forces.measure(f, true);
    EXPECT_FALSE(forces.metrics().has_displacement);
    EXPECT_DOUBLE_EQ(forces.metrics().max_force, 5);
    EXPECT_DOUBLE_EQ(forces.metrics().rms_force, 5 / std::sqrt(3.));
    f.span(kAtom_z)[0] = -2;
    f.meta.get(kEnergy) = 1.5;
    forces.measure(f, false);
    EXPECT_DOUBLE_EQ(forces.metrics().max_displacement, 2);
    EXPECT_DOUBLE_EQ(forces.metrics().energy_change, .5);
}

TEST(StaticForces, MeasureGroupsFreeAxesByAtomAndCountsOnlyTheirComponents)
{
    StaticForces forces;
    forces.set_evaluator(FrameFunction{[](cpu::Frame&) {}});
    cpu::Frame f(2);
    StaticForces::Session session(forces, f);
    const std::array<std::size_t, 3> axes{0, 2, 4};
    f.span(kAtom_fx)[0] = 3;
    f.span(kAtom_fy)[0] = 100;
    f.span(kAtom_fz)[0] = 4;
    f.span(kAtom_fy)[1] = -2;
    forces.measure(f, true, axes);
    EXPECT_DOUBLE_EQ(forces.metrics().max_force, 5);
    EXPECT_DOUBLE_EQ(forces.metrics().rms_force, std::sqrt(29. / 3));
    f.span(kAtom_x)[0] = -3;
    f.span(kAtom_z)[0] = 4;
    f.span(kAtom_x)[1] = 100;
    f.span(kAtom_y)[1] = 6;
    forces.measure(f, false, axes);
    EXPECT_DOUBLE_EQ(forces.metrics().max_displacement, 6);
    EXPECT_DOUBLE_EQ(forces.metrics().rms_displacement, std::sqrt(61. / 3));
}
} // namespace
