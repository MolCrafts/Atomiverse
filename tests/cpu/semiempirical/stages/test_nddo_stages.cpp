/// @file tests/cpu/semiempirical/stages/test_nddo_stages.cpp
/// @brief Unit tests of the NDDO stage components of
///        cpu/semiempirical/stages/nddo_stages.h: `NddoStep` (phase binding)
///        and the `NddoConverged` criterion (binding, name, verdict,
///        tolerance update).

#include <gtest/gtest.h>
#include <limits>

#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/stages/nddo_stages.h"

using ATV::cpu::semiempirical::NddoConverged;
using ATV::cpu::semiempirical::NddoStep;

namespace
{

struct LoopHarness
{
    ATV::cpu::Frame frame{1};
    ATV::cpu::Context ctx;
    ATV::ConvergenceMetrics metrics;

    [[nodiscard]] ATV::cpu::LoopState state() const { return ATV::cpu::LoopState{0, frame, ctx, metrics}; }
};

/// The single default binding of a stage component: SCF kind, returns its slot.
template <class C>
auto bound_slot(const C& c)
{
    auto b = c.default_bindings();
    EXPECT_EQ(b.size(), 1u);
    EXPECT_EQ(b[0].kind, ATV::PhaseKind::SCF);
    return b[0].phase;
}

} // namespace

TEST(NddoStep, DefaultBindingsBindEachStageToItsPhase)
{
    auto noop = [] {};
    NddoStep diagonalize(ATV::nddo::Phase::diagonalize, "nddo_diagonalize", noop);
    NddoStep density(ATV::nddo::Phase::density, "nddo_density", noop);
    NddoStep fock(ATV::nddo::Phase::fock, "nddo_fock", noop);
    NddoStep check(ATV::nddo::Phase::check, "nddo_check", noop);
    EXPECT_EQ(bound_slot(diagonalize), ATV::slot_of(ATV::nddo::Phase::diagonalize));
    EXPECT_EQ(bound_slot(density), ATV::slot_of(ATV::nddo::Phase::density));
    EXPECT_EQ(bound_slot(fock), ATV::slot_of(ATV::nddo::Phase::fock));
    EXPECT_EQ(bound_slot(check), ATV::slot_of(ATV::nddo::Phase::check));
}

TEST(NddoConverged, DefaultBindingsBindToCheckPhase)
{
    double density_residual = 1.0;
    double energy_residual = 1.0;
    NddoConverged crit(density_residual, energy_residual, 1e-8, 1e-10);
    EXPECT_EQ(bound_slot(crit), ATV::slot_of(ATV::nddo::Phase::check));
}

TEST(NddoConverged, NameIsNddoConverged)
{
    double density_residual = 1.0;
    double energy_residual = 1.0;
    NddoConverged crit(density_residual, energy_residual, 1e-8, 1e-10);
    EXPECT_EQ(crit.name(), "nddo_converged");
}

TEST(NddoConverged, VerdictRequiresBothResidualsAtTolerance)
{
    LoopHarness harness;
    // The criterion reads both through references. The first energy change is
    // infinite even with an exact density guess.
    struct
    {
        double density = 1e-8;
        double energy = std::numeric_limits<double>::infinity();
    } residual;
    NddoConverged criterion(residual.density, residual.energy, 1e-8, 1e-10);
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Continue);
    residual.energy = 1.0;
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Continue);
    residual.density = 2e-8;
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Continue);
    residual.energy = 1e-10;
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Continue);
    residual.density = 1e-8;
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Converged);
    residual.energy = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Continue);
    residual.energy = 0;
    residual.density = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Continue);
}

TEST(NddoConverged, SetTolerancesUpdatesWithoutRebindingResiduals)
{
    LoopHarness harness;
    struct
    {
        double density = 2.e-8;
        double energy = 2.e-10;
    } residual;
    NddoConverged criterion(residual.density, residual.energy, 1.e-8, 1.e-10);
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Continue);
    criterion.set_tolerances(2.e-8, 2.e-10);
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Converged);
    residual.energy = 3.e-10;
    EXPECT_EQ(criterion.verdict(harness.state()), ATV::Verdict::Continue);
}
