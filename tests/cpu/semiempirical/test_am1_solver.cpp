/// @file tests/cpu/semiempirical/test_am1_solver.cpp
/// @brief Unit tests of `cpu::semiempirical::AM1`
///        (cpu/semiempirical/am1_solver.h): `build()` and `forces()` normalise
///        the frame geometry to the electronic unit style before validation,
///        so every unit style gives the native energy and forces.
///        The shared NDDO driver behaviour is in test_nddo_method.cpp.

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/am1_solver.h"
#include "atomiverse/cpu/units/frame.h"

using namespace ATV;

namespace {

/// H2 at 0.74 in the electronic unit style.
cpu::Frame make_native_h2() {
    cpu::Frame native(2);
    units::annotate(native, "electronic");
    native.span(kAtom_x)[1] = .74;
    native.span(kAtom_atomic_number)[0] = native.span(kAtom_atomic_number)[1] =
        1;
    native.box = cpu::Box::cubic(20.);
    return native;
}

} // namespace

TEST(AM1, BuildAcceptsNonElectronicUnits) {
    const cpu::Frame native = make_native_h2();
    for (const auto* style : {"real", "si", "electron"}) {
        SCOPED_TRACE(style);
        auto work = units::convert(native, style);
        cpu::semiempirical::AM1 method;
        EXPECT_NO_THROW(method.build(work));
    }
}

TEST(AM1, BuildRejectsElementsWithoutSqmOverlap) {
    auto frame = make_native_h2();
    frame.span(kAtom_atomic_number)[0] = 9;
    cpu::semiempirical::AM1 method(0, 1, 200, 1e-8, 1e-10, true);
    EXPECT_THROW(method.build(frame), std::invalid_argument);
}

TEST(AM1, ForcesMatchAcrossUnitStyles) {
    cpu::Frame native = make_native_h2();
    cpu::semiempirical::AM1 reference;
    reference.forces(native);
    for (const auto* style : {"real", "si", "electron"}) {
        SCOPED_TRACE(style);
        auto work = units::convert(native, style);
        cpu::semiempirical::AM1 method;
        method.build(work);
        method.forces(work);
        auto result = units::convert(work, "electronic");
        EXPECT_NEAR(result.meta.get(kEnergy), native.meta.get(kEnergy), 1.e-8);
        EXPECT_NEAR(result.span(kAtom_fx)[0], native.span(kAtom_fx)[0], 1.e-7);
    }
}

TEST(AM1, RunNestedErasedRejectsStandaloneTriplet) {
    auto frame = make_native_h2();
    cpu::semiempirical::AM1 method(0, 3);
    cpu::Context ctx;
    EXPECT_THROW(method.run_nested_erased(ctx, frame, -1),
                 std::invalid_argument);
    EXPECT_FALSE(method.built());
}
