/// @file tests/cpu/planewave/test_pw_solver.cpp
/// @brief Unit tests of `cpu::pw::PW` (cpu/planewave/pw_solver.h) as a
///        Driver node: nested mounting on one Runtime and the quantities it
///        declares to provide. No SCF is run.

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
} // namespace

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
    const ATV::pw::D2 d2{ATV::pw::kD2PbeScale, ATV::pw::kD2QeCutoffBohr, {}};
    PW method(potentials, kEcutRy, 1, ATV::cpu::xc::XCType::LSDA, d2);
    EXPECT_TRUE(std::holds_alternative<ATV::pw::D2>(method.dispersion));
    EXPECT_THROW(PW(potentials, kEcutRy, 1, ATV::cpu::xc::XCType::PBE,
                    ATV::pw::D2{-1, 10, {}}),
                 std::invalid_argument);
}

TEST(PW, ConstructorRetainsExternalProvider) {
    const auto provider =
        std::make_shared<const atv_test::planewave::SampledNc>();
    const PW method({provider}, kEcutRy, kKMesh);
    ASSERT_EQ(method.potentials.size(), 1u);
    EXPECT_EQ(method.potentials.front().get(), provider.get());
}

TEST(PW, ConstructorRejectsEmptyOrNullProviders) {
    EXPECT_THROW(PW({}, kEcutRy, kKMesh), std::invalid_argument);
    const auto provider =
        std::make_shared<const atv_test::planewave::SampledNc>();
    EXPECT_THROW(PW({provider, nullptr}, kEcutRy, kKMesh),
                 std::invalid_argument);
}
