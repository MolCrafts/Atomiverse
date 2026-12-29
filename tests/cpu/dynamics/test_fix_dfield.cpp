/// @file tests/cpu/dynamics/test_fix_dfield.cpp
/// @brief Unit tests of `cpu::md::FixDfield` (cpu/dynamics/fix_dfield.h): one
///        `launch()` in the vacuum coupling (E ≡ D) and with the Zhang–Sprik
///        constant-D polarization feedback (E_z = D_z − 4πk_e P_z).
#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/dynamics/fix_dfield.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

constexpr double kFourPiK = 4.0 * units::pi * units::UnitSystem::lj().coulomb_constant();

/// ±1 e pair on the z axis: +1 at z=6, −1 at z=4, L=10 (V=1000).
cpu::Frame charge_pair()
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_x)[i] = 5.0;
        f.span(kAtom_y)[i] = 5.0;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0.0;
        for (int d = 0; d < 3; ++d)
            f.span(kAtom_image)[3 * i + d] = 0;
    }
    f.span(kAtom_z)[0] = 6.0;
    f.span(kAtom_z)[1] = 4.0;
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_charge)[1] = -1.0;
    f.box = cpu::Box::cubic(10.0);
    f.meta.get(kEnergy) = 0.0;
    return f;
}

double launch_once(cpu::md::FixDfield& d, cpu::Frame& f)
{
    cpu::Context ctx;
    d.launch({ctx, f, /*stage=*/0, /*step=*/0});
    return d.last_energy();
}

} // namespace

TEST(FixDfield, LaunchFootholdForceIsQTimesD)
{
    auto f = charge_pair();
    cpu::md::FixDfield d(0.1, -0.05, 0.2);
    launch_once(d, f);
    EXPECT_NEAR(double(f.span(kAtom_fx)[0]), 0.1, 1e-15);
    EXPECT_NEAR(double(f.span(kAtom_fy)[0]), -0.05, 1e-15);
    EXPECT_NEAR(double(f.span(kAtom_fz)[0]), 0.2, 1e-15);
    EXPECT_NEAR(double(f.span(kAtom_fz)[1]), -0.2, 1e-15);
}

TEST(FixDfield, LaunchSwitchesOnlyAxialForceWithFeedback)
{
    auto f = charge_pair();
    cpu::md::FixDfield field(.25, -.5, .75);
    launch_once(field, f);
    field.set_polarization_feedback(true);
    launch_once(field, f);
    // Both launches add to the same force. Only the second sees Pz = 2/V.
    for (int i = 0; i < 2; ++i)
    {
        const double q = f.span(kAtom_charge)[i];
        EXPECT_EQ(f.span(kAtom_fx)[i], q * .5);
        EXPECT_EQ(f.span(kAtom_fy)[i], -q);
        EXPECT_NEAR(f.span(kAtom_fz)[i], q * (1.5 - kFourPiK * .002), 1e-14);
    }
}

TEST(FixDfield, LaunchFootholdEnergyIsMinusQDDotR)
{
    auto f = charge_pair();
    cpu::md::FixDfield d(0.0, 0.0, 0.5);
    const double U = launch_once(d, f);
    // U = -q0 D z0 - q1 D z1 = -0.5*6 + 0.5*4 = -1.0
    EXPECT_NEAR(U, -1.0, 1e-14);
    EXPECT_NEAR(f.meta.get(kEnergy), -1.0, 1e-14);
}

TEST(FixDfield, LaunchFootholdKeepsFieldAtD)
{
    auto f = charge_pair();
    cpu::md::FixDfield d(0.0, 0.0, 0.5);
    launch_once(d, f);
    EXPECT_EQ(d.last_Ez(), 0.5);
}

TEST(FixDfield, LaunchFeedbackPolarizationIsQdOverV)
{
    auto f = charge_pair();
    cpu::md::FixDfield d(0.0, 0.0, 0.5);
    d.set_polarization_feedback(true);
    launch_once(d, f);
    EXPECT_NEAR(d.last_Pz(), 2.0e-3, 1e-18); // q*d/V = 1*2/1000
}

TEST(FixDfield, LaunchFeedbackFieldIsDMinusFourPiKP)
{
    auto f = charge_pair();
    cpu::md::FixDfield d(0.0, 0.0, 0.5);
    d.set_polarization_feedback(true);
    launch_once(d, f);
    EXPECT_NEAR(d.last_Ez(), 0.5 - kFourPiK * 2.0e-3, 1e-15);
}

TEST(FixDfield, LaunchFeedbackForceIsQTimesE)
{
    auto f = charge_pair();
    cpu::md::FixDfield d(0.0, 0.0, 0.5);
    d.set_polarization_feedback(true);
    launch_once(d, f);
    const double Ez = d.last_Ez();
    EXPECT_NEAR(double(f.span(kAtom_fz)[0]), Ez, 1e-15);
    EXPECT_NEAR(double(f.span(kAtom_fz)[1]), -Ez, 1e-15);
    EXPECT_NEAR(double(f.span(kAtom_fx)[0]), 0.0, 1e-15);
}

TEST(FixDfield, LaunchFeedbackEnergyIsElectricEnthalpy)
{
    auto f = charge_pair();
    cpu::md::FixDfield d(0.0, 0.0, 0.5);
    d.set_polarization_feedback(true);
    const double U = launch_once(d, f);
    const double Ez = 0.5 - kFourPiK * 2.0e-3;
    const double U_want = 1000.0 * Ez * Ez / (8.0 * units::pi * units::UnitSystem::lj().coulomb_constant());
    EXPECT_NEAR(U, U_want, 1e-14);
}

TEST(FixDfield, LaunchFeedbackForceIsMinusEnergyGradient)
{
    // Central FD of the reported energy vs the applied force on atom 0.
    const double h = 1e-5;
    auto fp = charge_pair();
    auto fm = charge_pair();
    fp.span(kAtom_z)[0] = 6.0 + h;
    fm.span(kAtom_z)[0] = 6.0 - h;
    cpu::md::FixDfield dp(0.0, 0.0, 0.5);
    cpu::md::FixDfield dm(0.0, 0.0, 0.5);
    cpu::md::FixDfield d0(0.0, 0.0, 0.5);
    for (auto* d : {&dp, &dm, &d0})
        d->set_polarization_feedback(true);
    const double Up = launch_once(dp, fp);
    const double Um = launch_once(dm, fm);
    auto f0 = charge_pair();
    launch_once(d0, f0);
    const double fd = -(Up - Um) / (2.0 * h);
    EXPECT_NEAR(double(f0.span(kAtom_fz)[0]), fd, 1e-8);
}

TEST(FixDfield, LaunchFeedbackUsesUnwrappedZ)
{
    auto f = charge_pair();
    f.span(kAtom_image)[3 * 0 + 2] = 1; // +q one box up: z^u = 16
    cpu::md::FixDfield d(0.0, 0.0, 0.0);
    d.set_polarization_feedback(true);
    launch_once(d, f);
    EXPECT_NEAR(d.last_Pz(), (16.0 - 4.0) / 1000.0, 1e-16);
}

TEST(FixDfield, LaunchFeedbackRejectsZeroVolume)
{
    cpu::Frame f(1);
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_charge)[0] = 1.0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = f.span(kAtom_fz)[0] = 0.0;
    for (int d = 0; d < 3; ++d)
        f.span(kAtom_image)[d] = 0;
    f.meta.get(kEnergy) = 0.0; // box left default: V = 0
    cpu::md::FixDfield d(0.0, 0.0, 0.5);
    d.set_polarization_feedback(true);
    cpu::Context ctx;
    EXPECT_THROW(d.launch({ctx, f, 0, 0}), std::runtime_error);
}

TEST(FixDfield, InitializeForcesAddsRealUnitFeedbackAndPreservesVirial)
{
    auto f = charge_pair();
    f.span(kAtom_image)(1, 2) = 1;
    f.span(kAtom_fx)[0] = 2;
    f.span(kAtom_fz)[1] = 3;
    f.meta.get(kEnergy) = 4;
    for (int k = 0; k < 6; ++k)
        f.meta.get(kStress)[k] = k + 1;

    cpu::Context ctx;
    ctx.units = units::from_style(units::Style::real);
    cpu::md::FixDfield field(.25, 0, .5);
    field.set_polarization_feedback(true);
    field.initialize_forces({ctx, f, 0, 0});

    const double scale = ctx.units.electric_field(1);
    const double coupling = 4 * units::pi * ctx.units.coulomb_constant();
    const double ez = .5 * scale + coupling * .008;
    const double energy = 500 * ez * ez / coupling;
    EXPECT_NEAR(field.last_Pz(), -.008, 1e-16);
    EXPECT_NEAR(field.last_Ez(), ez / scale, 1e-14);
    EXPECT_NEAR(field.last_energy(), energy, 1e-12);
    EXPECT_NEAR(f.meta.get(kEnergy), 4 + energy, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 2 + .25 * scale, 1e-13);
    EXPECT_NEAR(f.span(kAtom_fz)[1], 3 - ez, 1e-13);
    for (int k = 0; k < 6; ++k)
        EXPECT_EQ(f.meta.get(kStress)[k], k + 1);
}

TEST(FixDfield, LaunchRejectsTiltedCell)
{
    auto f = charge_pair();
    auto cell = Mat3::diagonal(10, 10, 10);
    cell(0, 1) = 1;
    f.box.set_cell(cell);
    cpu::md::FixDfield field(0, 0, .5);
    EXPECT_THROW(launch_once(field, f), std::runtime_error);
}

TEST(FixDfield, ForceRevisionInvalidatesCachedKickWhenRestoringVacuum)
{
    cpu::md::FixDfield field(0, 0, 0);
    const auto vacuum = field.force_revision();
    field.set_polarization_feedback(true);
    const auto feedback = field.force_revision();
    EXPECT_NE(feedback, vacuum);
    field.set_field(0, 0, .375);
    const auto displaced = field.force_revision();
    EXPECT_NE(displaced, feedback);
    EXPECT_EQ(field.force_revision(), displaced);
    field.set_field(0, 0, 0);
    field.set_polarization_feedback(false);
    EXPECT_NE(field.force_revision(), displaced);
}

TEST(FixDfield, ForceRevisionTracksAssignmentToBorrowedField)
{
    cpu::md::FixDfield field(1, 0, 0);
    const auto initial = field.force_revision();
    field = cpu::md::FixDfield(2, 0, 0);
    const auto changed = field.force_revision();
    EXPECT_GT(changed, initial);
    const auto same = field;
    field = same;
    EXPECT_EQ(field.force_revision(), changed);
    auto feedback = same;
    feedback.set_polarization_feedback(true);
    field = feedback;
    EXPECT_GT(field.force_revision(), changed);
}

TEST(FixDfield, SetFieldRejectsNonfiniteComponents)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    cpu::md::FixDfield field(1, 2, 3);
    EXPECT_THROW(field.set_field(0, 0, nan), std::invalid_argument);
    EXPECT_THROW(cpu::md::FixDfield(nan, 0, 0), std::invalid_argument);
    EXPECT_EQ(field.Dz(), 3);
}
