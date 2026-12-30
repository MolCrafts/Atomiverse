/// @file tests/cpu/planewave/test_pw.cpp
/// @brief Unit tests of `cpu::pw::PW` (cpu/planewave/pw.h) as a
///        Driver node: nested mounting on one Runtime and constructor
///        refusals. The only SCF is H2 in a small basis.

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "internal/pw_test_helpers.h"

using ATV::cpu::pw::GthPseudopotential;
using ATV::cpu::pw::PW;

namespace
{
constexpr double kEcutRy = 30.0; // [Ry]

PW hydrogen_method() { return PW{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, kEcutRy}; }

/// H2 in a small cell and basis, stopped long before self-consistency.
PW unconverged_method()
{
    PW method{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 8.0}; // [Ry]
    method.set_max_iter(1);
    return method;
}

ATV::cpu::Frame hydrogen_molecule()
{
    ATV::cpu::Frame frame(2);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(ATV::kAtom_atomic_number)[i] = 1;
        frame.span(ATV::kAtom_x)[i] = 0.74 * i;
        frame.span(ATV::kAtom_fx)[i] = 0.5;
    }
    frame.box = ATV::cpu::Box::cubic(4.0);
    frame.meta.get(ATV::kEnergy) = 3.25;
    return frame;
}

/// Accepts every iterate.
class Observer final : public ATV::cpu::Criterion
{
  public:
    [[nodiscard]] std::string name() const override { return "observer"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    void launch(const ATV::cpu::LaunchContext& /*ctx*/) override {}
    ATV::Verdict verdict(const ATV::cpu::LoopState& /*state*/) override { return ATV::Verdict::Converged; }
};
} // namespace

TEST(PW, RunReturnsUnconvergedResult)
{
    PW method = unconverged_method();
    const auto frame = hydrogen_molecule();
    const auto& result = method.calc_energy(frame);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.iterations, 1);
}

TEST(PW, ForcesRejectUnconvergedStateBeforePublishing)
{
    PW method = unconverged_method();
    auto frame = hydrogen_molecule();
    EXPECT_THROW(method.calc_forces(frame), std::runtime_error);
    // The cached state of an earlier run() is refused as well.
    EXPECT_THROW(method.calc_forces(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), 3.25);
    EXPECT_EQ(frame.span(ATV::kAtom_fx)[1], 0.5);
}

TEST(PW, StressRejectsUnconvergedState)
{
    PW method = unconverged_method();
    auto frame = hydrogen_molecule();
    EXPECT_THROW(method.calc_stress(frame), std::runtime_error);
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), 3.25);
}

TEST(PW, RunNestedErasedRejectsUnconvergedEnergy)
{
    PW method = unconverged_method();
    auto frame = hydrogen_molecule();
    ATV::cpu::Context context;
    context.exec.forces_requested = false;
    EXPECT_THROW(method.run_nested_erased(context, frame, 1), std::runtime_error);
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), 3.25);
}

// ψ(−k) = ψ(k)*, so one point of each pair ±k gives the same density and
// energy derivatives. The mesh of eight points has no point that is its own −k.
TEST(PW, SetKPointsFoldsByTimeReversalWithoutChangingTheResult)
{
    const auto solve = [](bool folded, bool spin) {
        PW method{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 6.0};
        method.set_k_points({{2, 2, 2}, false, folded});
        method.set_convergence(1e-9);
        method.set_spin(spin, spin ? 3 : 1);
        auto frame = hydrogen_molecule();
        frame.box = ATV::cpu::Box::cubic(2.6);
        frame.span(ATV::kAtom_y)[1] = 0.1;
        const auto stress = method.calc_stress(frame);
        method.calc_forces(frame);
        const auto& result = method.last_result();
        EXPECT_EQ(result.n_kpts, folded ? 4 : 8);
        std::vector<double> values{result.energy, frame.span(ATV::kAtom_fx)[0], frame.span(ATV::kAtom_fy)[0]};
        values.insert(values.end(), stress.begin(), stress.end());
        return values;
    };
    for (const bool spin : {false, true})
    {
        const auto folded = solve(true, spin);
        const auto full = solve(false, spin);
        for (std::size_t i = 0; i < full.size(); ++i)
            EXPECT_NEAR(folded[i], full[i], 1e-7) << "spin " << spin << " value " << i;
    }
}

TEST(PW, SetKPointsForcesAnotherScf)
{
    PW method{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, 6.0};
    auto frame = hydrogen_molecule();
    method.calc_forces(frame);
    const double at_gamma = method.last_result().energy;
    method.set_k_points({{2, 1, 1}});
    method.calc_forces(frame);
    EXPECT_GT(std::abs(method.last_result().energy - at_gamma), 1e-4);
}

// A user criterion does not change the band tolerance of a sweep, so the run
// has the same energy after each number of iterations. Bands solved to the
// final tolerance from the first iteration on form another density.
TEST(PW, AddCriterionKeepsTheBandToleranceSchedule)
{
    for (const auto smearing : {ATV::electronic::Smearing::none, ATV::electronic::Smearing::fermi_dirac})
    {
        for (const bool spin : {false, true})
        {
            for (const int iterations : {2, 3, 60})
            {
                SCOPED_TRACE(::testing::Message() << "smearing " << static_cast<int>(smearing) << ", spin " << spin
                                                  << ", iterations " << iterations);
                PW plain = unconverged_method();
                PW observed = unconverged_method();
                observed.add_criterion(Observer{});
                for (PW* method : {&plain, &observed})
                {
                    method->set_smearing(smearing);
                    method->set_spin(spin);
                    method->set_max_iter(iterations);
                    method->calc_energy(hydrogen_molecule());
                }
                EXPECT_EQ(observed.last_result().energy_ha, plain.last_result().energy_ha);
                EXPECT_EQ(observed.last_result().iterations, plain.last_result().iterations);
                EXPECT_EQ(observed.last_result().converged, iterations == 60);
            }
        }
    }
}

TEST(PW, PwForcesFdRejectsUnconvergedDisplacement)
{
    EXPECT_THROW(ATV::cpu::pw::pw_forces_fd(hydrogen_molecule(), unconverged_method(), 0.01), std::runtime_error);
}

TEST(PW, ForcesAndStressRejectsEmptyFrameBeforePublishing)
{
    PW method = hydrogen_method();
    ATV::cpu::Frame frame(0);
    frame.meta.get(ATV::kEnergy) = 3.25;
    frame.meta.get(ATV::kStress).fill(7.5);
    using ATV::cpu::pw::internal::Derivatives;
    EXPECT_THROW(Derivatives::evaluate(method, frame, Derivatives::Request::both), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(ATV::kEnergy), 3.25);
    for (double value : frame.meta.get(ATV::kStress))
        EXPECT_EQ(value, 7.5);
}

TEST(PW, BuildOnBindsNestedMethodToOneRuntimeUntilDestroyed)
{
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

TEST(PW, ConstructorRejectsD3WithoutPbe)
{
    auto potentials = [] {
        return std::vector<std::shared_ptr<const ATV::electronic::NormConservingPotential>>{
            std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")};
    };
    const ATV::pw::D3 d3{ATV::pw::D3Damping::bj, false};
    EXPECT_THROW(PW(potentials(), kEcutRy, ATV::cpu::xc::XCType::LSDA, d3), std::invalid_argument);
    PW method(potentials(), kEcutRy, ATV::cpu::xc::XCType::PBE, d3);
    EXPECT_TRUE(std::holds_alternative<ATV::pw::D3>(method.dispersion()));
    EXPECT_TRUE(std::holds_alternative<std::monostate>(hydrogen_method().dispersion()));
}

TEST(PW, ConstructorRejectsInvalidD2)
{
    const auto potentials = hydrogen_method().potentials();
    const ATV::pw::D2 d2{ATV::pw::kD2PbeScale, ATV::pw::kD2DefaultCutoffBohr, {}};
    PW method(potentials, kEcutRy, ATV::cpu::xc::XCType::LSDA, d2);
    EXPECT_TRUE(std::holds_alternative<ATV::pw::D2>(method.dispersion()));
    EXPECT_THROW(PW(potentials, kEcutRy, ATV::cpu::xc::XCType::PBE, ATV::pw::D2{-1, 10, {}}), std::invalid_argument);
}

TEST(PW, ConstructorRetainsExternalProvider) { atv_test::planewave::check_provider_lifetime<PW>(); }

TEST(PW, ConstructorRejectsEmptyOrNullProviders) { atv_test::planewave::check_invalid_providers<PW>(); }

TEST(PW, ConstructorResolvesDensityCutoff)
{
    const PW method = hydrogen_method();
    EXPECT_EQ(method.ecutrho_ry(), 4 * kEcutRy);
    for (double rho : {0., 119., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(PW(method.potentials(), kEcutRy, method.xc(), {}, false, rho), std::invalid_argument);
}
