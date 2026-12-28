/// @file tests/cpu/planewave/test_pw_solver.cpp
/// @brief Unit tests of `cpu::pw::PW` (cpu/planewave/pw_solver.h) as a
///        Driver node: nested mounting on one Runtime and the quantities it
///        declares to provide. The only SCF runs stop after one iteration.

#include <limits>
#include <memory>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw_solver.h"
#include "internal/pw_test_helpers.h"

using ATV::cpu::pw::GthPseudopotential;
using ATV::cpu::pw::PW;

namespace {
constexpr double kEcutRy = 30.0; // [Ry]
constexpr int kKMesh = 4;        // Monkhorst-Pack points per dimension

PW hydrogen_method() {
    return PW{
        {std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
        kEcutRy,
        kKMesh};
}

/// H2 in a small cell and basis, stopped long before self-consistency.
PW unconverged_method() {
    PW method{
        {std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
        8.0, // [Ry]
        1};
    method.max_iter = 1;
    return method;
}

ATV::cpu::Frame hydrogen_molecule() {
    ATV::cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i) {
        frame.span(ATV::kAtom_atomic_number)[i] = 1;
        frame.span(ATV::kAtom_x)[i] = 0.74 * i;
        frame.span(ATV::kAtom_fx)[i] = 0.5;
    }
    frame.box = ATV::cpu::Box::cubic(4.0);
    frame.meta.get(ATV::kEnergy) = 3.25;
    return frame;
}
} // namespace

TEST(PW, RunReturnsUnconvergedResult) {
    PW method = unconverged_method();
    const auto frame = hydrogen_molecule();
    const auto& result = method.run(frame);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.iterations, 1);
}

TEST(PW, ForcesRejectUnconvergedStateBeforePublishing) {
    PW method = unconverged_method();
    auto frame = hydrogen_molecule();
    EXPECT_THROW(method.forces(frame), std::runtime_error);
    // The cached state of an earlier run() is refused as well.
    EXPECT_THROW(method.forces(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), 3.25);
    EXPECT_EQ(frame.span(ATV::kAtom_fx)[1], 0.5);
}

TEST(PW, StressRejectsUnconvergedState) {
    PW method = unconverged_method();
    auto frame = hydrogen_molecule();
    EXPECT_THROW(method.stress(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), 3.25);
}

TEST(PW, RunNestedErasedRejectsUnconvergedEnergy) {
    PW method = unconverged_method();
    auto frame = hydrogen_molecule();
    ATV::cpu::Context context;
    context.exec.forces_requested = false;
    EXPECT_THROW(method.run_nested_erased(context, frame, 1),
                 std::runtime_error);
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), 3.25);
}

TEST(PW, PwForcesFdRejectsUnconvergedDisplacement) {
    EXPECT_THROW(ATV::cpu::pw::pw_forces_fd(hydrogen_molecule(),
                                            unconverged_method(), 0.01),
                 std::runtime_error);
}

TEST(PW, ForcesAndStressRejectsEmptyFrameBeforePublishing) {
    PW method = hydrogen_method();
    ATV::cpu::Frame frame(0);
    frame.meta.get(ATV::kEnergy) = 3.25;
    frame.meta.get(ATV::kStress).fill(7.5);
    using ATV::cpu::pw::internal::Derivatives;
    EXPECT_THROW(Derivatives::evaluate(method, frame, Derivatives::both),
                 std::invalid_argument);
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), 3.25);
    for (double value : frame.meta.get(ATV::kStress))
        EXPECT_EQ(value, 7.5);
}

TEST(PW, BuildOnBindsNestedMethodToOneRuntimeUntilDestroyed) {
    PW method = hydrogen_method();
    ATV::cpu::Runtime runtime;
    ATV::cpu::Runtime other;
    ATV::cpu::DriverNode& node = method;
    // A nested PW attaches to its parent Runtime and refuses a second one.
    EXPECT_NO_THROW(node.build_on(runtime));
    EXPECT_THROW(node.build_on(other), std::logic_error);
    node.destroy_on(runtime);
    EXPECT_NO_THROW(node.build_on(other));
    node.destroy_on(other);
}

TEST(PW, ProvidesEnergyIsTrue) {
    const PW method = hydrogen_method();
    EXPECT_TRUE(method.provides_energy());
}

TEST(PW, ProvidesForceIsTrue) {
    const PW method = hydrogen_method();
    EXPECT_TRUE(method.provides_force());
}

TEST(PW, ConstructorRejectsD3WithoutPbe) {
    auto potentials = [] {
        return std::vector<
            std::shared_ptr<const ATV::electronic::NormConservingPotential>>{
            std::make_shared<GthPseudopotential>(molrs::Element::H,
                                                 "GTH-PBE-q1")};
    };
    const ATV::pw::D3 d3{ATV::pw::D3Damping::bj, false};
    EXPECT_THROW(PW(potentials(), kEcutRy, 1, ATV::cpu::xc::XCType::LSDA, d3),
                 std::invalid_argument);
    PW method(potentials(), kEcutRy, 1, ATV::cpu::xc::XCType::PBE, d3);
    EXPECT_TRUE(std::holds_alternative<ATV::pw::D3>(method.dispersion));
    EXPECT_TRUE(
        std::holds_alternative<std::monostate>(hydrogen_method().dispersion));
}

TEST(PW, ConstructorRejectsInvalidD2) {
    const auto potentials = hydrogen_method().potentials;
    const ATV::pw::D2 d2{
        ATV::pw::kD2PbeScale, ATV::pw::kD2DefaultCutoffBohr, {}};
    PW method(potentials, kEcutRy, 1, ATV::cpu::xc::XCType::LSDA, d2);
    EXPECT_TRUE(std::holds_alternative<ATV::pw::D2>(method.dispersion));
    EXPECT_THROW(PW(potentials, kEcutRy, 1, ATV::cpu::xc::XCType::PBE,
                    ATV::pw::D2{-1, 10, {}}),
                 std::invalid_argument);
}

TEST(PW, ConstructorRetainsExternalProvider) {
    atv_test::planewave::check_provider_lifetime<PW>();
}

TEST(PW, ConstructorRejectsEmptyOrNullProviders) {
    atv_test::planewave::check_invalid_providers<PW>();
}

TEST(PW, ConstructorResolvesDensityCutoff) {
    const PW method = hydrogen_method();
    EXPECT_EQ(method.ecutrho_ry, 4 * kEcutRy);
    for (double rho : {0., 119., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(
            PW(method.potentials, kEcutRy, kKMesh, method.xc, {}, false, rho),
            std::invalid_argument);
}
