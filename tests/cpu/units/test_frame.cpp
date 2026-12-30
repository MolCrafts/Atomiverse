/// @file tests/cpu/units/test_frame.cpp
/// @brief Unit tests of the free functions of cpu/units/frame.h: the unit
///        annotation of a Frame (`annotate`, `frame_style`,
///        `require_frame_units`), the conversion between unit profiles
///        (`convert`, `reduced_reference`) and the solver boundary
///        `evaluate_in` that publishes results back into the parent Frame.

#include <gtest/gtest.h>

#include <stdexcept>

#include "atomiverse/core/physical_units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/point_dipole.h"
#include "atomiverse/cpu/units/frame.h"
#ifdef ATV_HAS_POTENTIALS
#include "atomiverse/cpu/longrange/ewald_columns.h"
#endif

using namespace ATV;

namespace
{

/// Two atoms in `real` units; atom 0 carries position, velocity, force,
/// charge, image flag, and the frame 1 eV of energy and stress.
cpu::Frame physical_frame()
{
    cpu::Frame f(2);
    ATV::units::annotate(f, "real");
    f.box = cpu::Box::orthorhombic(10., 20., 30.);
    f.span(kAtom_x)[0] = 2.;
    f.span(kAtom_vx)[0] = .5;
    f.span(kAtom_fx)[0] = 2.;
    f.span(kAtom_mass)[0] = 12.;
    f.span(kAtom_charge)[0] = -1.;
    f.span(kAtom_image)(0, 0) = 2;
    f.meta.get(kEnergy) = 23.060547830619;
    f.meta.get(kStress)[0] = 23.060547830619;
    f.meta.get(kStressKinetic)[1] = 23.060547830619;
    return f;
}

} // namespace

// ── annotate / frame_style / require_frame_units ──────────────────────────

TEST(Frame, FrameStyleRejectsUnannotatedFrame)
{
    ATV::cpu::Frame frame(1);
    EXPECT_THROW(ATV::units::frame_style(frame), std::invalid_argument);
}

TEST(Frame, AnnotateSetsStyleThatSurvivesCopiesAndStructureClones)
{
    ATV::cpu::Frame frame(1);
    ATV::units::annotate(frame, "real");
    EXPECT_EQ(ATV::units::frame_style(frame), ATV::units::Style::real);
    auto copy = frame;
    auto clone = frame.clone_structure(3);
    EXPECT_EQ(ATV::units::frame_style(copy), ATV::units::Style::real);
    EXPECT_EQ(ATV::units::frame_style(clone), ATV::units::Style::real);
    ATV::units::annotate(frame, "metal");
    EXPECT_EQ(ATV::units::frame_style(frame), ATV::units::Style::metal);
    EXPECT_EQ(ATV::units::frame_style(copy), ATV::units::Style::real);
}

TEST(Frame, AnnotateRejectsUnknownProfileAndKeepsStyle)
{
    ATV::cpu::Frame frame(1);
    ATV::units::annotate(frame, "real");
    EXPECT_THROW(ATV::units::annotate(frame, "unknown"), std::invalid_argument);
    EXPECT_EQ(ATV::units::frame_style(frame), ATV::units::Style::real);
}

TEST(Frame, RequireFrameUnitsRejectsOtherStyle)
{
    ATV::cpu::Frame frame(1);
    ATV::units::annotate(frame, "real");
    EXPECT_NO_THROW(ATV::units::require_frame_units(frame, ATV::units::Style::real));
    EXPECT_THROW(ATV::units::require_frame_units(frame, ATV::units::Style::metal), std::invalid_argument);
}

// ── convert ───────────────────────────────────────────────────────────────

/// real -> metal scales velocity, energy, force and extensive stress, leaves
/// positions and image flags, and does not touch the source.
TEST(Frame, ConvertScalesRealToMetal)
{
    auto original = physical_frame();
    auto metal = ATV::units::convert(original, "metal");
    EXPECT_EQ(ATV::units::frame_profile(metal), "metal");
    EXPECT_DOUBLE_EQ(metal.span(kAtom_x)[0], 2.);
    EXPECT_NEAR(metal.span(kAtom_vx)[0], 500., 1e-12);
    EXPECT_NEAR(metal.meta.get(kEnergy), 1., 1e-12);
    EXPECT_NEAR(metal.meta.get(kStress)[0], 1., 1e-12);
    EXPECT_NEAR(metal.meta.get(kStressKinetic)[1], 1., 1e-12);
    EXPECT_NEAR(metal.span(kAtom_fx)[0], 2. / 23.060547830619, 1e-14);
    EXPECT_EQ(metal.span(kAtom_image)(0, 0), 2);
    EXPECT_DOUBLE_EQ(original.span(kAtom_vx)[0], .5);
}

TEST(Frame, ConvertScalesPointMomentsAsChargeTimesLengthAndTorquesAsEnergy)
{
    auto f = physical_frame();
    for (auto key : cpu::kPointMoments)
    {
        f.block("atoms").insert(key.key, cpu::kMomentColumn);
        f.span(key)[0] = 1;
    }
    for (auto key : cpu::kPointTorques)
    {
        f.block("atoms").insert(key.key, cpu::kTorqueColumn);
        f.span(key)[0] = 23.060547830619;
    }
    for (auto key : kPointEnergies)
        f.meta.insert(key, 23.060547830619);
    auto si = units::convert(f, "si");
    // The elementary charge in coulombs times one angstrom in metres.
    EXPECT_NEAR(si.span(cpu::kPointMoments[0])[0], 1.602176634e-29, 1e-39);
    auto metal = units::convert(f, "metal");
    for (auto key : cpu::kPointTorques)
        EXPECT_NEAR(metal.span(key)[0], 1., 1e-12);
    for (auto key : kPointEnergies)
        EXPECT_NEAR(metal.meta.get(key), 1., 1e-12);
}

TEST(Frame, ConvertRoundTripsEveryPhysicalStyleThroughSi)
{
    const auto original = physical_frame();
    for (const auto* style : {"real", "metal", "si", "cgs", "electron", "micro", "nano", "electronic"})
    {
        auto converted = ATV::units::convert(original, style);
        auto restored = ATV::units::convert(ATV::units::convert(converted, "si"), "real");
        EXPECT_NEAR(restored.span(kAtom_x)[0], 2., 1e-13) << style;
        EXPECT_NEAR(restored.span(kAtom_vx)[0], .5, 1e-13) << style;
        EXPECT_NEAR(restored.span(kAtom_fx)[0], 2., 1e-13) << style;
        EXPECT_NEAR(restored.span(kAtom_charge)[0], -1., 1e-13) << style;
        EXPECT_NEAR(restored.meta.get(kEnergy), 23.060547830619, 1e-12) << style;
        EXPECT_NEAR(restored.box.cell()(2, 2), 30., 1e-12) << style;
    }
}

/// The `electronic` profile (fs, eV, Å) is not LAMMPS `electron`.
TEST(Frame, ConvertDistinguishesElectronicFromElectron)
{
    auto f = ATV::units::convert(physical_frame(), "electronic");
    EXPECT_NEAR(f.span(kAtom_vx)[0], .5, 1e-14); // fs, not metal ps
    EXPECT_NEAR(f.meta.get(kEnergy), 1., 1e-12); // eV, not electron Hartree
    auto electron = ATV::units::convert(f, "electron");
    EXPECT_NEAR(electron.span(kAtom_x)[0], 2. * units::kAngstromInBohr, 1e-12);
    EXPECT_NEAR(electron.meta.get(kEnergy), 1. / units::kHartreeInEv, 1e-12);
}

// Å stays the length unit from `real` to `metal`; nano lengths are in nm.
TEST(Frame, ConvertScalesMomentsOfTheElectronicMethods)
{
    auto original = physical_frame();
    original.meta.insert(kScfDipole, {1., 2., 3.});
    original.meta.insert(kScfQuadrupoleRaw, {1., 0., 0., 0., 2., 0., 0., 0., 3.});
    const auto metal = ATV::units::convert(original, "metal");
    EXPECT_NEAR(metal.meta.get(kScfDipole)[2], 3., 1e-14);
    const auto nano = ATV::units::convert(original, "nano");
    EXPECT_NEAR(nano.meta.get(kScfDipole)[1], .2, 1e-14);
    EXPECT_NEAR(nano.meta.get(kScfQuadrupoleRaw)[8], .03, 1e-14);
}

#ifdef ATV_HAS_POTENTIALS
TEST(Frame, ConvertScalesOnlyKnownEwaldColumnsAsEnergy)
{
    auto f = physical_frame();
    for (const auto& key : cpu::kAtomEwald)
    {
        f.block(key.block).insert(key.key, cpu::kEwaldColumn);
        f.span(key)[0] = 23.060547830619; // kcal/mol per eV
    }
    const auto metal = units::convert(f, "metal");
    for (const auto& key : cpu::kAtomEwald)
        EXPECT_NEAR(metal.span(key)[0], 1., 1e-12);
    f.block("atoms").insert("ewald_virial_unknown", cpu::kEwaldColumn);
    EXPECT_THROW(units::convert(f, "metal"), std::invalid_argument);
}
#endif

TEST(Frame, ConvertRejectsUnknownFloatingFieldsWithoutChangingSource)
{
    auto f = physical_frame();
    f.meta.insert(MetaKey<double>{"unknown_observable", true}, 4.);
    EXPECT_THROW(ATV::units::convert(f, "metal"), std::invalid_argument);
    EXPECT_EQ(ATV::units::frame_profile(f), "real");
    EXPECT_DOUBLE_EQ(f.span(kAtom_vx)[0], .5);
    auto extra = physical_frame();
    extra.block("atoms").insert("custom_float", cpu::ColumnSpec{});
    EXPECT_THROW(ATV::units::convert(extra, "si"), std::invalid_argument);
}

TEST(Frame, ConvertRejectsMissingUnitsOrLjReference)
{
    cpu::Frame f(1);
    EXPECT_THROW(ATV::units::convert(f, "metal"), std::invalid_argument);
    ATV::units::annotate(f, "lj");
    EXPECT_THROW(ATV::units::convert(f, "metal"), std::invalid_argument);
    EXPECT_NO_THROW(ATV::units::convert(f, "lj"));
    EXPECT_THROW(ATV::units::convert(physical_frame(), "lj"), std::invalid_argument);
}

/// The reduced reference defines lj time and charge, persists on the frame
/// (`reduced_reference`), can be replaced, and an invalid one is rejected.
TEST(Frame, ConvertToLjUsesAndStoresReducedReference)
{
    auto physical = physical_frame();
    units::ReducedReference argon{"argon", 6.6335209e-26, 3.4e-10, 1.654017e-21};
    auto reduced = ATV::units::convert(physical, "lj", argon);
    const auto stored = ATV::units::reduced_reference(reduced);
    ASSERT_TRUE(stored);
    EXPECT_EQ(stored->identity, "argon");
    auto restored = ATV::units::convert(reduced, "real");
    EXPECT_NEAR(restored.span(kAtom_vx)[0], .5, 1e-13);
    EXPECT_NEAR(restored.span(kAtom_charge)[0], -1., 1e-13);
    auto other = argon;
    other.identity = "other";
    other.length_m *= 2;
    auto changed = ATV::units::convert(reduced, "lj", other);
    EXPECT_NEAR(changed.span(kAtom_x)[0], reduced.span(kAtom_x)[0] / 2, 1e-14);
    const auto replaced = ATV::units::reduced_reference(changed);
    ASSERT_TRUE(replaced);
    EXPECT_EQ(replaced->identity, "other");
    auto invalid = argon;
    invalid.mass_kg = -1;
    EXPECT_THROW(ATV::units::convert(physical, "lj", invalid), std::invalid_argument);
}

/// The thermostat energy converts; the kMC clock stays in ps.
TEST(Frame, ConvertHandlesThermostatEnergyAndKmcMeta)
{
    auto f = physical_frame();
    auto put = [&f]<class T>(const MetaKey<T>& key, T value) {
        if (f.meta.contains(key.key))
        {
            f.meta.set(key, value);
        }
        else
        {
            f.meta.insert(key, value);
        }
    };
    put(kThermostatEnergy, 23.060547830619);
    // The KMC clock stays in ps, whatever the run's time unit.
    const MetaKey<double> clock{"kmc_time_ps", true};
    const MetaKey<double> waiting{"kmc_waiting_time_ps", true};
    const MetaKey<MetaF64x3> displacement{"kmc_displacement", true};
    put(clock, 2.5);
    put(waiting, .25);
    put(displacement, MetaF64x3{1., 2., 3.});
    const auto out = ATV::units::convert(f, "nano");
    const auto metal = ATV::units::convert(f, "metal");
    EXPECT_NEAR(metal.meta.get(kThermostatEnergy), 1., 1e-12);
    EXPECT_DOUBLE_EQ(out.meta.get(clock), 2.5);
    EXPECT_DOUBLE_EQ(out.meta.get(waiting), .25);
    EXPECT_NEAR(out.meta.get(displacement)[2], .3, 1e-14);
}

// ── evaluate_in ───────────────────────────────────────────────────────────

/// Forces, charges and energy are published back into the parent buffers
/// (same data pointers); geometry is left alone.
TEST(Frame, EvaluateInPublishesResultsIntoParentBuffers)
{
    auto frame = physical_frame();
    auto* const position = frame.span(kAtom_x).data();
    auto* const force = frame.span(kAtom_fx).data();
    auto* const charge = frame.span(kAtom_charge).data();
    units::evaluate_in(frame, "electronic", [](cpu::Frame& native) {
        native.span(kAtom_fx)[0] = 3.;
        native.span(kAtom_charge)[0] = -.25;
        native.meta.get(kEnergy) = 2.;
    });
    EXPECT_EQ(position, frame.span(kAtom_x).data());
    EXPECT_EQ(force, frame.span(kAtom_fx).data());
    EXPECT_EQ(charge, frame.span(kAtom_charge).data());
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 2.);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], 3. * 23.060547830619, 1.e-11);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_charge)[0], -.25);
    EXPECT_NEAR(frame.meta.get(kEnergy), 2. * 23.060547830619, 1.e-11);
}

TEST(Frame, EvaluateInPublishesNothingOnSolverFailure)
{
    auto frame = physical_frame();
    EXPECT_THROW(units::evaluate_in(frame, "electronic",
                                    [](cpu::Frame& native) {
                                        native.span(kAtom_fx)[0] = 123.;
                                        native.meta.get(kEnergy) = 456.;
                                        throw std::runtime_error("failed solve");
                                    }),
                 std::runtime_error);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 2.);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 23.060547830619);
}
