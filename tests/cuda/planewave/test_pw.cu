/// @file tests/cuda/planewave/test_pw.cu
/// @brief Unit tests of `cuda::pw::PW` (cuda/planewave/pw.cuh): the
///        admission guards of `calc_energy()`, `calc_forces()` and `calc_stress()`, the
///        constructor default and the empty `last_result()` (no SCF, no
///        device work).
///
/// Every rejection here fires before the first CUDA call: the class must
/// reject a member it cannot honour instead of silently computing a different
/// Hamiltonian.
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "atomiverse/cuda/planewave/pw.cuh"

#include "cpu/planewave/internal/pw_test_helpers.h"

#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

using namespace ATV;

namespace {

/// @brief One H atom in a 6 Å cubic box. The potential comes from the
///        analytic GTH-PBE-q1 parameterization, so no UPF file is needed.
cpu::Frame make_h_atom() {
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
cpu::Frame make_h2_cubic(double L) {
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i) {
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

/// @brief Method with every member on a supported setting (LSDA, restricted,
///        fixed occupations) so a test can flip exactly one of them.
/// @param xc Exchange–correlation functional.
/// @param ecut_ry Wavefunction cutoff [Ry].
/// @param k_mesh Monkhorst-Pack mesh per dimension (dimensionless).
cuda::pw::PW make_supported(cpu::xc::XCType xc = cpu::xc::XCType::LSDA,
                            double ecut_ry = 6.0, int k_mesh = 1) {
    // Real H potential, no file needed.
    return cuda::pw::PW{{std::make_shared<cpu::pw::GthPseudopotential>(
                            molrs::Element::H, "GTH-PBE-q1")},
                        ecut_ry,
                        k_mesh,
                        xc};
}

/// @brief Cheap H GTH plane-wave settings of the stress admission tests.
/// @return LSDA method with ecut 5 Ry, Γ-only mesh, loose SCF tolerance.
cuda::pw::PW make_cheap_lsda() {
    auto m = make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/5.0);
    m.tol = 1e-4;
    m.max_iter = 12;
    m.mix_beta = 0.5;
    return m;
}

/// @brief `calc_forces()` on an empty frame must reach the empty-frame gate,
///        i.e. the settings of `method` passed every earlier admission check.
/// @param wrong_reject Message fragment of the earlier reject that must not
///        fire for these settings.
void expect_forces_reaches_empty_frame_gate(cuda::pw::PW& method,
                                            const char* wrong_reject) {
    cpu::Frame f(0);
    try {
        (void)method.calc_forces(f);
        FAIL() << "expected empty-frame throw";
    } catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("nonempty"), std::string::npos) << "msg=" << msg;
        EXPECT_EQ(msg.find(wrong_reject), std::string::npos) << "msg=" << msg;
    }
}

} // namespace

TEST(PW, ConstructorDefaultsXcToPbe) {
    cuda::pw::PW pw{{std::make_shared<cpu::pw::GthPseudopotential>(
                        molrs::Element::H, "GTH-PBE-q1")},
                    /*ecut_ry=*/30.0,
                    /*k_mesh=*/4};
    // The default deliberately matches cpu::pw::PW (PBE): identical user
    // code computes the same functional on both backends. PBE has a device
    // path, so the default is runnable — no throw to assert here.
    EXPECT_EQ(pw.xc, cpu::xc::XCType::PBE);
}

TEST(PW, ConstructorRetainsExternalProvider) {
    atv_test::planewave::check_provider_lifetime<cuda::pw::PW>();
}

TEST(PW, ConstructorRejectsEmptyOrNullProviders) {
    atv_test::planewave::check_invalid_providers<cuda::pw::PW>();
}

TEST(PW, ConstructorRejectsD3WithoutPbe) {
    auto potentials = [] {
        return std::vector<
            std::shared_ptr<const electronic::NormConservingPotential>>{
            std::make_shared<cpu::pw::GthPseudopotential>(molrs::Element::H,
                                                          "GTH-PBE-q1")};
    };
    const pw::D3 d3{pw::D3Damping::zero, true};
    EXPECT_THROW(cuda::pw::PW(potentials(), 30.0, 1, cpu::xc::XCType::LSDA, d3),
                 std::invalid_argument);
    cuda::pw::PW method(potentials(), 30.0, 1, cpu::xc::XCType::PBE, d3);
    cuda::pw::PW moved(std::move(method));
    EXPECT_TRUE(std::holds_alternative<pw::D3>(moved.dispersion));
}

TEST(PW, BuildOnRejectsNestedTsBeforeBorrowingBackend) {
    cuda::pw::PW method(make_supported().potentials, 30, 1,
                        cpu::xc::XCType::PBE, pw::TS{});
    cuda::Context ctx{};
    cuda::Frame frame{};
    try {
        method.build_on(ctx, frame);
        FAIL() << "nested TS accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("standalone"),
                  std::string::npos);
    }
}

TEST(PW, ConstructorRejectsInvalidD2) {
    const auto potentials = make_supported().potentials;
    const pw::D2 d2{pw::kD2PbeScale, pw::kD2DefaultCutoffBohr, {}};
    cuda::pw::PW method(potentials, 30.0, 1, cpu::xc::XCType::LSDA, d2);
    cuda::pw::PW moved(std::move(method));
    EXPECT_TRUE(std::holds_alternative<pw::D2>(moved.dispersion));
    EXPECT_THROW(cuda::pw::PW(potentials, 30.0, 1, cpu::xc::XCType::PBE,
                              pw::D2{0.75, 0, {}}),
                 std::invalid_argument);
}

TEST(PW, ConstructorPreservesExplicitFftGridOnMove) {
    auto method = make_supported();
    EXPECT_EQ(method.fft_grid, (std::array<int, 3>{}));
    const std::array<int, 3> grid{60, 64, 72};
    method.fft_grid = grid;
    cuda::pw::PW moved(std::move(method));
    EXPECT_EQ(moved.fft_grid, grid);
}

TEST(PW, LastResultIsEmptyBeforeFirstRun) {
    auto pw = make_supported();
    EXPECT_EQ(pw.last_result().iterations, 0);
    EXPECT_FALSE(pw.last_result().converged);
}

TEST(PW, RunRejectsMissingSpeciesBeforeFramePublication) {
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

TEST(PW, RunRejectsUnsupportedXc) {
    auto frame = make_h_atom();
    // BLYP has no device kernel — LSDA and the PBE family do. The gate must throw
    // rather than silently compute a different functional.
    auto pw = make_supported(cpu::xc::XCType::BLYP);
    EXPECT_THROW(pw.calc_energy(frame), std::invalid_argument);
}

// Every supported functional passes the XC gate and reaches the numerical
// validation, restricted and collinear, without an SCF or device work.
TEST(PW, RunRejectsNonPositiveTolForEverySupportedXc) {
    auto frame = make_h_atom();
    for (const auto xc : {cpu::xc::XCType::LSDA, cpu::xc::XCType::PBE,
                          cpu::xc::XCType::PBEsol, cpu::xc::XCType::RevPBE,
                          cpu::xc::XCType::RPBE, cpu::xc::XCType::PW86PBE})
        for (const bool spin : {false, true}) {
            auto pw = make_supported(xc);
            pw.spin_polarized = spin;
            pw.multiplicity = spin ? 2 : 1;
            pw.tol = 0;
            try {
                pw.calc_energy(frame);
                FAIL() << "invalid tolerance accepted";
            } catch (const std::invalid_argument& error) {
                EXPECT_NE(std::string(error.what()).find("tol"),
                          std::string::npos)
                    << error.what();
            }
        }
}

TEST(PW, RunRejectsMultiplicityWithoutSpin) {
    auto frame = make_h_atom();
    auto pw = make_supported();
    pw.multiplicity = 2;
    EXPECT_THROW(pw.calc_energy(frame), std::invalid_argument);
}

TEST(PW, RunRejectsZeroDegaussWithSmearing) {
    auto frame = make_h_atom();
    for (const bool spin : {false, true}) {
        auto pw = make_supported();
        pw.spin_polarized = spin;
        pw.multiplicity = spin ? 2 : 1;
        pw.smearing = ::ATV::electronic::Smearing::fermi_dirac;
        pw.degauss = 0.0;
        EXPECT_THROW(pw.calc_energy(frame), std::invalid_argument)
            << "spin=" << spin;
    }
}

TEST(PW, RunRejectsZeroKMesh) {
    auto frame = make_h_atom();
    // generate_mp_mesh returns an empty grid for 0 without throwing, so an
    // ungated k_mesh = 0 reports a "converged" run with e_band == 0.
    auto pw = make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/6.0,
                             /*k_mesh=*/0);
    EXPECT_THROW(pw.calc_energy(frame), std::invalid_argument);
}

TEST(PW, RunRejectsNonPositiveEcut) {
    auto frame = make_h_atom();
    auto pw = make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/0.0);
    EXPECT_THROW(pw.calc_energy(frame), std::invalid_argument);
}

TEST(PW, RunRejectsZeroPulayDepth) {
    auto frame = make_h_atom();
    auto pw = make_supported();
    pw.pulay_depth = 0;
    EXPECT_THROW(pw.calc_energy(frame), std::invalid_argument);
}

TEST(PW, ForcesRejectsEmptyFrame) {
    cpu::Frame f(0);
    auto method = make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/4.0);
    method.tol = 1e-4;
    method.max_iter = 4;
    EXPECT_THROW(method.calc_forces(f), std::invalid_argument);
}

// PBE (DeviceDensity + xc_pbe), spin-PBE (exchange_correlation_spin runs
// xc_pbe_spin_grid) and spin smearing are on the device force path: an empty
// frame still rejects before SCF, but not with an XC or smearing reject.
TEST(PW, ForcesAdmitsPbeSpinPbeAndSpinSmearingUpToEmptyFrameGate) {
    {
        auto method = make_supported(cpu::xc::XCType::PBE, /*ecut_ry=*/4.0);
        method.tol = 1e-4;
        method.max_iter = 4;
        SCOPED_TRACE("PBE");
        expect_forces_reaches_empty_frame_gate(method, "no device path");
    }
    {
        auto method = make_supported(cpu::xc::XCType::PBE, /*ecut_ry=*/30.0,
                                     /*k_mesh=*/4);
        method.spin_polarized = true;
        method.multiplicity = 2;
        SCOPED_TRACE("spin PBE");
        expect_forces_reaches_empty_frame_gate(method, "LSDA only");
    }
    {
        auto method = make_supported(cpu::xc::XCType::LSDA, /*ecut_ry=*/30.0,
                                     /*k_mesh=*/4);
        method.spin_polarized = true;
        method.multiplicity = 2;
        method.smearing = ::ATV::electronic::Smearing::fermi_dirac;
        method.degauss = 0.01;
        SCOPED_TRACE("spin smearing");
        expect_forces_reaches_empty_frame_gate(method, "no force path");
    }
}

// One iteration cannot converge. The energy reports it, a derivative refuses.
TEST(PW, ForcesAndStressRejectUnconvergedScf) {
    auto frame = make_h2_cubic(6.0);
    frame.meta.get(kEnergy) = 123;
    for (const int k_mesh : {1, 2})
        for (const bool smear : {false, true}) {
            auto method = make_supported(cpu::xc::XCType::LSDA, 5.0, k_mesh);
            method.max_iter = 1;
            if (smear)
                method.smearing = electronic::Smearing::fermi_dirac;
            EXPECT_THROW(method.calc_forces(frame), std::runtime_error);
            EXPECT_THROW(method.calc_stress(frame), std::runtime_error);
            EXPECT_FALSE(method.last_result().converged);
            EXPECT_EQ(method.last_result().iterations, 1);
            EXPECT_EQ(frame.meta.get(kEnergy), 123);
            EXPECT_NO_THROW(method.calc_energy(std::as_const(frame)));
        }
}

TEST(PW, ForcesAndStressRejectsEmptyFrameLikeCpu) {
    cpu::Frame frame(0);
    frame.box = cpu::Box::cubic(6.0);
    auto gpu = make_cheap_lsda();
    cpu::pw::PW host{{std::make_shared<cpu::pw::GthPseudopotential>(
                         molrs::Element::H, "GTH-PBE-q1")},
                     5.0,
                     1,
                     cpu::xc::XCType::LSDA};
    using cpu::pw::internal::Derivatives;
    EXPECT_THROW(Derivatives::evaluate(host, frame, Derivatives::both),
                 std::invalid_argument);
    EXPECT_THROW(Derivatives::evaluate(gpu, frame, Derivatives::both),
                 std::invalid_argument);
}

TEST(PW, StressRejectsEmptyFrame) {
    cpu::Frame f(0);
    f.box = cpu::Box::cubic(6.0);
    auto method = make_cheap_lsda();
    EXPECT_THROW(method.calc_stress(f), std::invalid_argument);
}

TEST(PW, StressRejectsOddElectronCountWithFixedRestrictedOccupations) {
    // Single H needs spin or smearing; this fixture requests fixed RKS.
    auto f = make_h_atom();
    auto method = make_cheap_lsda();
    method.build(f);
    EXPECT_THROW(method.calc_stress(f), std::invalid_argument);
}

// Smeared stress is supported, but invalid thermal widths must still fail
// before CUDA setup, restricted and collinear.
TEST(PW, StressRejectsInvalidDegaussWithSmearing) {
    {
        auto frame = make_h2_cubic(6.0);
        auto method = make_cheap_lsda();
        method.smearing = ::ATV::electronic::Smearing::fermi_dirac;
        method.degauss = 0.0;
        method.build(frame);
        EXPECT_THROW(method.calc_stress(frame), std::invalid_argument);
    }
    auto frame = make_h_atom();
    for (const auto xc : {cpu::xc::XCType::LSDA, cpu::xc::XCType::PBE}) {
        auto pw = make_supported(xc);
        pw.spin_polarized = true;
        pw.multiplicity = 2;
        for (const auto smear :
             {::ATV::electronic::Smearing::fermi_dirac,
              ::ATV::electronic::Smearing::gaussian,
              ::ATV::electronic::Smearing::methfessel_paxton}) {
            pw.smearing = smear;
            pw.degauss = 0;
            EXPECT_THROW(pw.calc_stress(frame), std::invalid_argument);
            EXPECT_THROW(pw.calc_stress(frame), std::invalid_argument);
            pw.degauss = std::numeric_limits<double>::infinity();
            EXPECT_THROW(pw.calc_stress(frame), std::invalid_argument);
        }
        EXPECT_EQ(pw.last_result().iterations, 0);
        EXPECT_FALSE(pw.last_result().converged);
    }
}
