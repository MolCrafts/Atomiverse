/// @file tests/cpu/planewave/test_pw.cpp
/// @brief Unit tests of `cpu::pw::PW` (cpu/planewave/pw.h) covering nested
///        mounting, constructor refusals and derivatives on small cells.

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/planewave/norm_conserving_potential.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "internal/pw_test_helpers.h"
#include "support/data_path.h"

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

ATV::cpu::Frame silicon_pair(double half_cell, std::array<double, 3> second)
{
    ATV::cpu::Frame frame(2);
    ATV::Mat3 cell;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            cell(i, j) = i == j ? 0.0 : half_cell;
    }
    frame.box = ATV::cpu::Box(cell);
    frame.span(ATV::kAtom_atomic_number)[0] = frame.span(ATV::kAtom_atomic_number)[1] = 14;
    frame.span(ATV::kAtom_x)[1] = second[0];
    frame.span(ATV::kAtom_y)[1] = second[1];
    frame.span(ATV::kAtom_z)[1] = second[2];
    return frame;
}

// QE 7.6, Si_no_f.upf, PBE, 40/160 Ry, 48³ FFT, Fermi–Dirac width 0.02 Ry,
// nbnd=10, mixing_beta=0.5, conv_thr=1e-12 Ry, diago_thr_init=1e-10,
// diago_full_acc=true, nosym=true, noinv=false, K_POINTS automatic 2 2 3 + offsets.
// XML etot [Ha], forces [Ha/Bohr] and compression-positive stress [Ha/Bohr³
// converted to eV/Å³ in xx, yy, zz, xy, xz, yz order].
void check_offset_derivatives(std::array<int, 3> offsets, int count, double energy, std::array<double, 3> force,
                              std::array<double, 6> stress)
{
    constexpr double bohr = 0.529177210903; // Å in the reference geometry
    auto frame = silicon_pair(5.13 * bohr, {2.84 * bohr, 2.39 * bohr, 2.65 * bohr});
    const auto path = atv_test::data_path("pw/Si_no_f.upf");
    PW method{{std::make_shared<ATV::cpu::pw::UpfPseudopotential>(path.string())},
              40.0,
              ATV::cpu::xc::XCType::PBE,
              {},
              true,
              160.0};
    method.set_grid({48, 48, 48});
    method.set_smearing(ATV::electronic::Smearing::fermi_dirac, 0.02);
    method.set_extra_bands(6);
    method.set_mixing(0.5);
    method.set_max_iter(200);
    method.set_convergence(1e-10);
    method.set_k_points({{2, 2, 3}, false, true, offsets});
    const auto& result = method.calc_forces(frame);
    ASSERT_TRUE(result.converged);
    EXPECT_EQ(result.n_kpts, count);
    EXPECT_NEAR(result.energy_ha, energy, 1e-5);
    const std::array forces{frame.span(ATV::kAtom_fx), frame.span(ATV::kAtom_fy), frame.span(ATV::kAtom_fz)};
    for (std::size_t axis = 0; axis < force.size(); ++axis)
    {
        EXPECT_NEAR(forces[axis][0] * bohr / ATV::units::kHartreeInEv, force[axis], 1e-4) << axis;
        EXPECT_NEAR(forces[axis][1] * bohr / ATV::units::kHartreeInEv, -force[axis], 1e-4) << axis;
    }
    const auto actual = method.calc_stress(frame);
    for (std::size_t i = 0; i < stress.size(); ++i)
        EXPECT_NEAR(actual[i], stress[i], 2e-3) << i;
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

TEST(PW, CalcForcesAndStressAtExplicitZeroOffsets)
{
    check_offset_derivatives(
        {0, 0, 0}, 8, -7.822576448469448, {0.03477754181, -0.02493366262, 0.02111985696},
        {0.04998173373, 0.03707698501, 0.02799349059, -0.05089385355, 0.06718847500, -0.02262022394});
}

TEST(PW, CalcForcesAndStressAtIndependentHalfSteps)
{
    check_offset_derivatives(
        {1, 0, 1}, 6, -7.882889207127261, {0.04110495792, -0.02503083824, 0.02601786038},
        {0.01486538175, -0.01735728639, 0.04742907984, -0.01585155836, 0.04813168817, -0.05597829018});
}

TEST(PW, CalcStressRecomputesAfterOffsetChange)
{
    constexpr double a = 5.43; // Å
    auto frame = silicon_pair(a / 2, {a / 4 + 0.08, a / 4, a / 4});
    const auto potential = std::make_shared<GthPseudopotential>(molrs::Element::Si, "GTH-PBE-q4");
    PW method{{potential}, 8.0};
    method.set_convergence(1e-6);
    method.set_max_iter(40);
    for (const int shift : {0, 1, 0})
    {
        const ATV::electronic::MonkhorstPack mesh{{2, 2, 3}, false, true, std::array{shift, 0, shift}};
        PW fresh{{potential}, 8.0};
        fresh.set_convergence(method.tol());
        fresh.set_max_iter(method.max_iter());
        fresh.set_k_points(mesh);
        method.set_k_points(mesh);
        const auto expected = fresh.calc_stress(frame);
        const auto actual = method.calc_stress(frame);
        ASSERT_TRUE(method.last_result().converged);
        ASSERT_TRUE(fresh.last_result().converged);
        EXPECT_EQ(method.last_result().n_kpts, fresh.last_result().n_kpts);
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(actual[i], expected[i], 1e-10) << i;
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
