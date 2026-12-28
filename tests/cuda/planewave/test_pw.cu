/// @file tests/cuda/planewave/test_pw.cu
/// @brief Unit tests of `cuda::pw::PW` (cuda/planewave/pw.cuh): the
///        admission guards of the constructor, `calc_forces()` and
///        `calc_stress()`, the constructor default and the empty `last_result()` (no SCF, no
///        device work).
///
/// Every rejection here fires before the first CUDA call: the class must
/// reject a setting it cannot honour instead of silently computing a different
/// Hamiltonian.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/planewave/pw.cuh"

#include "cpu/planewave/internal/pw_test_helpers.h"

#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <string>

using namespace ATV;

namespace
{

/// @brief One H atom in a 6 Å cubic box. The potential comes from the
///        analytic GTH-PBE-q1 parameterization, so no UPF file is needed.
cpu::Frame make_h_atom()
{
    cpu::Frame f(1);
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_mass)[0] = 1.008;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.box = cpu::Box::cubic(6.0);
    return f;
}

/// Closed-shell H₂ (2× GTH-PBE-q1 → 2 valence e) in a cubic box.
cpu::Frame make_h2_cubic(double L)
{
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_mass)[i] = 1.008;
    }
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.75; // Å — short bond, nonzero stress
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    f.box = cpu::Box::cubic(L);
    return f;
}

/// @brief Method with every parameter on a supported setting (LSDA, restricted,
///        fixed occupations) so a test can flip exactly one of them.
/// @param xc Exchange–correlation functional.
/// @param ecut_ry Wavefunction cutoff [Ry].
/// @param k_mesh Monkhorst-Pack mesh per dimension (dimensionless).
cuda::pw::PW make_supported(cpu::xc::XCType xc = cpu::xc::XCType::LSDA, double ecut_ry = 6.0, int k_mesh = 1)
{
    // Real H potential, no file needed.
    return cuda::pw::PW{
        {std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, ecut_ry, k_mesh, xc};
}

/// @brief Cheap H GTH plane-wave settings of the stress admission tests.
/// @return LSDA method with ecut 5 Ry, Γ-only mesh, loose SCF tolerance.
cuda::pw::PW make_cheap_lsda()
{
    auto m = make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/5.0);
    m.set_convergence(1e-4);
    m.set_max_iter(12);
    m.set_mixing(0.5);
    return m;
}

/// @brief `calc_forces()` on an empty frame must reach the empty-frame gate,
///        i.e. the settings of `method` passed every earlier admission check.
/// @param wrong_reject Message fragment of the earlier reject that must not
///        fire for these settings.
void expect_forces_reaches_empty_frame_gate(cuda::pw::PW& method, const char* wrong_reject)
{
    cpu::Frame f(0);
    try
    {
        (void)method.calc_forces(f);
        FAIL() << "expected empty-frame throw";
    }
    catch (const std::invalid_argument& e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("nonempty"), std::string::npos) << "msg=" << msg;
        EXPECT_EQ(msg.find(wrong_reject), std::string::npos) << "msg=" << msg;
    }
}

/// Accepts every iterate; its presence makes the SCF host-stepped.
class Observer final : public cuda::Criterion
{
  public:
    [[nodiscard]] std::string name() const override { return "observer"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const cuda::LoopState& /*state*/) override { return Verdict::Converged; }
};

} // namespace

TEST(PW, ConstructorDefaultsXcToPbe)
{
    cuda::pw::PW pw{{std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
                    /*ecut_ry=*/30.0,
                    /*k_mesh=*/4};
    // The default deliberately matches cpu::pw::PW (PBE): identical user
    // code computes the same functional on both backends. PBE has a device
    // path, so the default is runnable — no throw to assert here.
    EXPECT_EQ(pw.xc(), cpu::xc::XCType::PBE);
}

TEST(PW, ConstructorRetainsExternalProvider) { atv_test::planewave::check_provider_lifetime<cuda::pw::PW>(); }

TEST(PW, ConstructorRejectsEmptyOrNullProviders) { atv_test::planewave::check_invalid_providers<cuda::pw::PW>(); }

TEST(PW, ConstructorRejectsD3WithoutPbe)
{
    auto potentials = [] {
        return std::vector<std::shared_ptr<const electronic::NormConservingPotential>>{
            std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")};
    };
    const pw::D3 d3{pw::D3Damping::zero, true};
    EXPECT_THROW(cuda::pw::PW(potentials(), 30.0, 1, cpu::xc::XCType::LSDA, d3), std::invalid_argument);
    cuda::pw::PW method(potentials(), 30.0, 1, cpu::xc::XCType::PBE, d3);
    cuda::pw::PW moved(std::move(method));
    EXPECT_TRUE(std::holds_alternative<pw::D3>(moved.dispersion()));
}

TEST(PW, BuildOnRejectsNestedTsBeforeBorrowingBackend)
{
    cuda::pw::PW method(make_supported().potentials(), 30, 1, cpu::xc::XCType::PBE, pw::TS{});
    cuda::Context ctx{};
    cuda::Frame frame{};
    try
    {
        method.build_on(ctx, frame);
        FAIL() << "nested TS accepted";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find("standalone"), std::string::npos);
    }
}

TEST(PW, ConstructorRejectsInvalidD2)
{
    const auto potentials = make_supported().potentials();
    const pw::D2 d2{pw::kD2PbeScale, pw::kD2DefaultCutoffBohr, {}};
    cuda::pw::PW method(potentials, 30.0, 1, cpu::xc::XCType::LSDA, d2);
    cuda::pw::PW moved(std::move(method));
    EXPECT_TRUE(std::holds_alternative<pw::D2>(moved.dispersion()));
    EXPECT_THROW(cuda::pw::PW(potentials, 30.0, 1, cpu::xc::XCType::PBE, pw::D2{0.75, 0, {}}), std::invalid_argument);
}

TEST(PW, ConstructorPreservesExplicitFftGridOnMove)
{
    auto method = make_supported();
    EXPECT_FALSE(method.fft_grid());
    const std::array<int, 3> grid{60, 64, 72};
    method.set_grid(grid);
    cuda::pw::PW moved(std::move(method));
    EXPECT_EQ(moved.fft_grid(), grid);
}

TEST(PW, LastResultIsEmptyBeforeFirstRun)
{
    auto pw = make_supported();
    EXPECT_EQ(pw.last_result().iterations, 0);
    EXPECT_FALSE(pw.last_result().converged);
}

TEST(PW, RunRejectsMissingSpeciesBeforeFramePublication)
{
    auto method = make_supported();
    auto frame = make_h2_cubic(6);
    frame.span(kAtom_atomic_number)[1] = 8;
    constexpr MetaF64x6 virial{1, 2, 3, 4, 5, 6};
    frame.meta.get(kStress) = virial;
    frame.meta.get(kEnergy) = 123;
    EXPECT_THROW(method.calc_energy(frame), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kEnergy), 123);
    EXPECT_EQ(frame.meta.get(kStress), virial);
}

TEST(PW, ConstructorAdmitsOnlyDeviceXc)
{
    for (const auto xc : {cpu::xc::XCType::LSDA, cpu::xc::XCType::PZ81, cpu::xc::XCType::PBE, cpu::xc::XCType::PBEsol,
                          cpu::xc::XCType::RevPBE, cpu::xc::XCType::RPBE, cpu::xc::XCType::PW86PBE})
        EXPECT_EQ(make_supported(xc).xc(), xc);
    // BLYP has no device kernel.
    EXPECT_THROW(make_supported(cpu::xc::XCType::BLYP), std::invalid_argument);
}

TEST(PW, ConstructorRejectsZeroKMeshAndNonPositiveEcut)
{
    EXPECT_THROW(make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/6.0, /*k_mesh=*/0), std::invalid_argument);
    EXPECT_THROW(make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/0.0), std::invalid_argument);
}

TEST(PW, RunRejectsIncompatibleMultiplicity)
{
    auto pw = make_supported();
    pw.set_spin(true, 3);
    EXPECT_THROW(pw.calc_energy(make_h_atom()), std::invalid_argument);
}

TEST(PW, ForcesRejectsEmptyFrame)
{
    cpu::Frame f(0);
    auto method = make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/4.0);
    method.set_convergence(1e-4);
    method.set_max_iter(4);
    EXPECT_THROW(method.calc_forces(f), std::invalid_argument);
}

// PBE (DeviceDensity + xc_pbe), spin-PBE (exchange_correlation_spin runs
// xc_pbe_spin_grid) and spin smearing are on the device force path: an empty
// frame still rejects before SCF, but not with an XC or smearing reject.
TEST(PW, ForcesAdmitsPbeSpinPbeAndSpinSmearingUpToEmptyFrameGate)
{
    {
        auto method = make_supported(cpu::xc::XCType::PBE, /*ecut_ry=*/4.0);
        method.set_convergence(1e-4);
        method.set_max_iter(4);
        SCOPED_TRACE("PBE");
        expect_forces_reaches_empty_frame_gate(method, "no device path");
    }
    {
        auto method = make_supported(cpu::xc::XCType::PBE, /*ecut_ry=*/30.0,
                                     /*k_mesh=*/4);
        method.set_spin(true, 2);
        SCOPED_TRACE("spin PBE");
        expect_forces_reaches_empty_frame_gate(method, "LSDA only");
    }
    {
        auto method = make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/30.0,
                                     /*k_mesh=*/4);
        method.set_spin(true, 2);
        method.set_smearing(::ATV::electronic::Smearing::fermi_dirac, 0.01);
        SCOPED_TRACE("spin smearing");
        expect_forces_reaches_empty_frame_gate(method, "no force path");
    }
}

// One iteration cannot converge. The energy reports it, a derivative refuses.
TEST(PW, ForcesAndStressRejectUnconvergedScf)
{
    auto frame = make_h2_cubic(6.0);
    frame.meta.get(kEnergy) = 123;
    for (const int k_mesh : {1, 2})
    {
        for (const bool smear : {false, true})
        {
            auto method = make_supported(cpu::xc::XCType::LSDA, 5.0, k_mesh);
            method.set_max_iter(1);
            if (smear)
                method.set_smearing(electronic::Smearing::fermi_dirac);
            EXPECT_THROW(method.calc_forces(frame), std::runtime_error);
            EXPECT_THROW(method.calc_stress(frame), std::runtime_error);
            EXPECT_FALSE(method.last_result().converged);
            EXPECT_EQ(method.last_result().iterations, 1);
            EXPECT_EQ(frame.meta.get(kEnergy), 123);
            EXPECT_NO_THROW(method.calc_energy(std::as_const(frame)));
        }
    }
}

// The host-stepped closed-shell loop follows the band tolerance of the resident
// graph, so both have the same energy after each number of iterations. Bands
// solved to the final tolerance from the first iteration on form another
// density, whose energy differs by more than the bound here.
TEST(PW, HostSteppedClosedShellFollowsTheResidentBandTolerance)
{
    const auto frame = make_h2_cubic(6.0);
    for (const int k_mesh : {1, 2})
    {
        for (const int iterations : {1, 2, 3})
        {
            SCOPED_TRACE(::testing::Message() << "k_mesh " << k_mesh << ", iterations " << iterations);
            auto resident = make_supported(cpu::xc::XCType::LSDA, 5.0, k_mesh);
            auto stepped = make_supported(cpu::xc::XCType::LSDA, 5.0, k_mesh);
            resident.set_max_iter(iterations);
            stepped.set_max_iter(iterations);
            stepped.add_criterion(Observer{});
            resident.calc_energy(frame);
            stepped.calc_energy(frame);
            EXPECT_NEAR(stepped.last_result().energy_ha, resident.last_result().energy_ha, 1e-11);
        }
    }
}

TEST(PW, ForcesAndStressRejectsEmptyFrameLikeCpu)
{
    cpu::Frame frame(0);
    frame.box = cpu::Box::cubic(6.0);
    auto gpu = make_cheap_lsda();
    cpu::pw::PW host{{std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")},
                     5.0,
                     1,
                     cpu::xc::XCType::LSDA};
    using cpu::pw::internal::Derivatives;
    EXPECT_THROW(Derivatives::evaluate(host, frame, Derivatives::Request::both), std::invalid_argument);
    EXPECT_THROW(Derivatives::evaluate(gpu, frame, Derivatives::Request::both), std::invalid_argument);
}

TEST(PW, StressRejectsEmptyFrame)
{
    cpu::Frame f(0);
    f.box = cpu::Box::cubic(6.0);
    auto method = make_cheap_lsda();
    EXPECT_THROW(method.calc_stress(f), std::invalid_argument);
}

TEST(PW, StressRejectsOddElectronCountWithFixedRestrictedOccupations)
{
    // Single H needs spin or smearing; this fixture requests fixed RKS.
    auto f = make_h_atom();
    auto method = make_cheap_lsda();
    method.build(f);
    EXPECT_THROW(method.calc_stress(f), std::invalid_argument);
}
