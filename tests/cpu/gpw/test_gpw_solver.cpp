/// @file tests/cpu/gpw/test_gpw_solver.cpp
/// @brief Unit tests of `cpu::gpw::GpwDft` (cpu/gpw/gpw_solver.h): constructor
///        defaults, the admission guards of `build()`, `run()`, `stress()`
///        and `build_on()`, and the identity of the Γ-real and k={Γ} paths.
///
/// Γ / k identity: at k = Γ the Bloch problem reduces exactly to the real Γ
/// problem, so at the SAME input density both paths must produce the same S,
/// the same H_KS = ∂E/∂P, and the same energy terms — to numerical precision,
/// not to a physics tolerance. A fixed-density evaluation (max_iter == 0)
/// probes the operators in one KS build with no SCF anywhere.
///
/// Regression guard for the pruned-CSR image-coalescing defect: duplicate
/// per-image (point, function) entries broke the KS-integrate triangle's
/// diagonal (cross-image χ_u^{T1}·χ_u^{T2} counted once, not twice), so the
/// Γ H_KS drifted ~5e-7 off the k={Γ} one and the two SCF fixed points —
/// and their analytic forces — diverged (~1e-5 Ha/Bohr on this system).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/driver/driver.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/gth_potential.h"

using namespace ATV::cpu::gpw;
using ATV::cpu::gpw::internal::GpwAtom;
using ATV::cpu::gpw::internal::GpwDftAccess;
using ATV::cpu::linalg::CplxMatrix;
using ATV::cpu::linalg::RealMatrix;

namespace {

TEST(GpwResult, FixedRksColumnsUsesAORowsAfterRankReduction) {
    GpwResult result;
    result.eps_k = {{-1, 0}};
    result.C_k.emplace_back(CplxMatrix::from_shape({3, 2}));
    result.C_occ_k.resize(1);
    result.C_occ_k.front().resize(3);
    EXPECT_EQ(result.fixed_rks_columns(), std::vector<std::size_t>{1});
    result.C_occ_k.front().resize(4);
    EXPECT_THROW(result.fixed_rks_columns(), std::logic_error);
    result.C_occ_k.front().resize(9);
    EXPECT_THROW(result.fixed_rks_columns(), std::logic_error);
    result.f_k = {{1.5, 0.5}};
    EXPECT_TRUE(result.fixed_rks_columns().empty());
}

// ── Frames for the admission guards ───────────────────────────────────────

ATV::cpu::Frame stress_guard_frame() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(8);
    frame.meta.get(kEnergy) = 17.5;
    frame.meta.get(kStress) = {1, 2, 3, 4, 5, 6};
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 3.5 + i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 4;
        frame.span(kAtom_fx)[i] = 3 + i;
        frame.span(kAtom_fy)[i] = 5 + i;
        frame.span(kAtom_fz)[i] = 7 + i;
    }
    return frame;
}

void expect_stress_frame_preserved(const ATV::cpu::Frame& frame) {
    using namespace ATV;
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 17.5);
    const MetaF64x6 virial = {1, 2, 3, 4, 5, 6};
    EXPECT_EQ(frame.meta.get(kStress), virial);
    for (int i = 0; i < 2; ++i) {
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[i], 3 + i);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[i], 5 + i);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[i], 7 + i);
    }
}

// ── Fixed-density Γ / k={Γ} comparison ────────────────────────────────────

std::vector<GpwAtom> h2_atoms() {
    const auto basis = GaussianBasis(molrs::Element::H, "DZV-GTH-PADE");
    const auto pot = GthPotential(molrs::Element::H, "GTH-PADE-q1");
    const double rA[3] = {5.5, 6.0, 6.0};
    const double rB[3] = {6.5, 6.0, 6.0};
    return {GpwAtom(rA, basis, pot, 1), GpwAtom(rB, basis, pot, 1)};
}

// The 12-Bohr cell with the DZV basis is the sharp configuration: the
// Gaussian tail radius at eps 1e-8 exceeds L/2, so basis functions reach
// the grid through more than one lattice image.
GpwDft fixed_density_cfg() {
    GpwDft m{std::vector<Kind>{}, /*cutoff_ry=*/100.0,
             ATV::cpu::xc::XCType::PADE};
    GpwDftAccess::set_cell(m, {12.0, 12.0, 12.0});
    m.n_alpha = 2;
    m.n_beta = 0;
    m.max_iter = 0; // fixed-density: one collocate→Poisson→XC→integrate
    m.nonperiodic = false;
    m.local_pp_on_grid = true;
    m.eps_default = 1e-8;
    return m;
}

// Synthetic symmetric trial density — any symmetric P probes the operator
// identity; no SCF is needed (or wanted) here.
RealMatrix trial_P(std::size_t nb, double scale) {
    RealMatrix P = xt::zeros<double>({nb, nb});
    for (std::size_t i = 0; i < nb; ++i) {
        P(i, i) = scale;
        for (std::size_t j = i + 1; j < nb; ++j)
            P(i, j) = P(j, i) = scale * 0.1 / static_cast<double>(1 + i + j);
    }
    return P;
}

CplxMatrix to_cplx(const RealMatrix& A) {
    CplxMatrix M = xt::zeros<std::complex<double>>({A.shape(0), A.shape(1)});
    for (std::size_t i = 0; i < A.shape(0); ++i)
        for (std::size_t j = 0; j < A.shape(1); ++j)
            M(i, j) = A(i, j);
    return M;
}

double max_abs_diff_rc(const RealMatrix& A, const CplxMatrix& B) {
    double m = 0.0;
    for (std::size_t i = 0; i < A.shape(0); ++i)
        for (std::size_t j = 0; j < A.shape(1); ++j)
            m = std::max(m, std::abs(A(i, j) - B(i, j).real()));
    return m;
}

double max_im(const CplxMatrix& B) {
    double m = 0.0;
    for (std::size_t i = 0; i < B.shape(0); ++i)
        for (std::size_t j = 0; j < B.shape(1); ++j)
            m = std::max(m, std::abs(B(i, j).imag()));
    return m;
}

} // namespace

// ── Constructor ───────────────────────────────────────────────────────────

TEST(GpwDft, ConstructorWithoutCutoffUsesCp2kMultigridDefaults) {
    using namespace ATV;
    const cpu::gpw::Kind hydrogen{
        molrs::Element::H,
        cpu::gpw::GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
        cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};
    cpu::gpw::GpwDft method{{hydrogen}, cpu::xc::XCType::PBE};
    EXPECT_DOUBLE_EQ(method.cutoff_ry, 280.0);
    EXPECT_EQ(method.ngrids, 4);
    EXPECT_DOUBLE_EQ(method.progression_factor, 3.0);
    EXPECT_DOUBLE_EQ(method.rel_cutoff, 40.0);
}

// ── build ─────────────────────────────────────────────────────────────────

TEST(GpwDft, BuildRejectsUnsupportedNetMullikenSelections) {
    auto method = fixed_density_cfg();
    const auto atoms = h2_atoms();
    const PlusU net{molrs::Element::H, 0, 1.0, PlusUProjector::NetMulliken};
    method.plus_u = {net};
    EXPECT_NO_THROW(GpwDftAccess::build(method, atoms));
    method.k_mesh[0] = 2;
    EXPECT_THROW(GpwDftAccess::build(method, atoms), std::invalid_argument);
    method.k_mesh[0] = 1;
    method.plus_u.push_back(net);
    EXPECT_THROW(GpwDftAccess::build(method, atoms), std::invalid_argument);
    method.plus_u = {net};
    method.plus_u.front().l = 1;
    EXPECT_THROW(GpwDftAccess::build(method, atoms), std::invalid_argument);
}

TEST(GpwDft, RunPublishesNetMullikenBlocksAfterOneUnconvergedStep) {
    auto frame = stress_guard_frame();
    const auto h = molrs::Element::H;
    GpwDft method{
        {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}},
        100.0,
        ATV::cpu::xc::XCType::PADE};
    method.n_alpha = method.n_beta = 1;
    method.max_iter = 1;
    method.plus_u.emplace_back(h, 0, 1.0, PlusUProjector::NetMulliken);
    method.build(frame);
    const auto& result = method.run(frame);
    EXPECT_FALSE(result.converged);
    ASSERT_EQ(result.plus_u_occupations.size(), 2u);
    for (const auto& q : result.plus_u_occupations) {
        // Two s contractions per H in DZV.
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                const int i = 2 * q.atom + a, j = 2 * q.atom + b;
                EXPECT_DOUBLE_EQ(q.alpha(a, b),
                                 result.P(i, j) * result.S(i, j));
                EXPECT_DOUBLE_EQ(q.beta(a, b),
                                 result.P_beta(i, j) * result.S(i, j));
            }
    }
}

// The parent asks for the energy alone, as a Monte Carlo step does.
TEST(GpwDft, RunNestedRejectsUnconvergedEnergyUnlessBudgetIsSmaller) {
    const auto h = molrs::Element::H;
    for (const int budget : {2, 1}) {
        auto frame = stress_guard_frame();
        GpwDft method{{{h, GaussianBasis(h, "DZV-GTH-PADE"),
                        GthPotential(h, "GTH-PADE-q1")}},
                      60.0,
                      ATV::cpu::xc::XCType::PADE};
        method.max_iter = 2;
        method.build(frame);
        ATV::cpu::Runtime runtime;
        runtime.init();
        runtime.set_frame(frame);
        method.build_on(runtime);
        auto& context = runtime.context();
        context.exec.forces_requested = false;
        if (budget == method.max_iter) {
            EXPECT_THROW(method.run_nested_erased(context, frame, budget),
                         std::runtime_error);
            expect_stress_frame_preserved(frame);
        } else {
            EXPECT_EQ(method.run_nested_erased(context, frame, budget), 1);
            EXPECT_NE(frame.meta.get(ATV::kEnergy), 17.5);
        }
    }
}

TEST(GpwDft, StressRejectsNetMullikenBeforeChangingFrame) {
    auto method = fixed_density_cfg();
    method.plus_u.emplace_back(molrs::Element::H, 0, 1.0,
                               PlusUProjector::NetMulliken);
    auto frame = stress_guard_frame();
    EXPECT_THROW(method.stress(frame), std::invalid_argument);
    expect_stress_frame_preserved(frame);
}

TEST(GpwDft, BuildRejectsNonfiniteRelCutoff) {
    using namespace ATV;
    const cpu::gpw::Kind hydrogen{
        molrs::Element::H,
        cpu::gpw::GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
        cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};
    cpu::gpw::GpwDft method{{hydrogen}, cpu::xc::XCType::PBE};
    auto frame = stress_guard_frame();
    // The default and every finite value (non-positive ones included) build.
    EXPECT_NO_THROW(method.build(frame));
    for (double cutoff : {0.0, -1.0}) {
        method.rel_cutoff = cutoff;
        EXPECT_NO_THROW(method.build(frame));
    }
    for (double cutoff : {std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity()}) {
        method.rel_cutoff = cutoff;
        EXPECT_THROW(method.build(frame), std::invalid_argument);
    }
}

// ── build_on (nested Born–Oppenheimer mount) ──────────────────────────────

TEST(GpwDft, BuildOnRejectsRuntimeWithoutBoundFrame) {
    GpwDft method{std::vector<ATV::cpu::gpw::Kind>{}, /*cutoff_ry=*/300.0,
                  ATV::cpu::xc::XCType::PADE};
    ATV::cpu::Runtime runtime;
    ATV::cpu::DriverNode& node = method;
    // No Frame bound on the parent: refuse with a how-to, never dereference.
    EXPECT_THROW(node.build_on(runtime), std::logic_error);
}

TEST(GpwDft, ProvidesEnergyIsTrue) {
    GpwDft method{std::vector<ATV::cpu::gpw::Kind>{}, /*cutoff_ry=*/300.0,
                  ATV::cpu::xc::XCType::PADE};
    EXPECT_TRUE(method.provides_energy());
}

TEST(GpwDft, ProvidesForceIsTrue) {
    GpwDft method{std::vector<ATV::cpu::gpw::Kind>{}, /*cutoff_ry=*/300.0,
                  ATV::cpu::xc::XCType::PADE};
    EXPECT_TRUE(method.provides_force());
}

TEST(GpwDft, NameIsGpw) {
    GpwDft method{std::vector<ATV::cpu::gpw::Kind>{}, /*cutoff_ry=*/300.0,
                  ATV::cpu::xc::XCType::PADE};
    EXPECT_EQ(method.name(), "gpw");
}

// ── stress ────────────────────────────────────────────────────────────────

TEST(GpwDft, StressRejectsInvalidStrainStepBeforeEvaluatingFrame) {
    auto frame = stress_guard_frame();
    ATV::cpu::gpw::GpwDft method{{}, 80, ATV::cpu::xc::XCType::PADE};
    // Keep the method unbuilt: a probe error must precede run/build checks,
    // so a regression fails quickly instead of entering any SCF.
    for (double h :
         {0.0, -1.0, 0.1, 0.2, std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::quiet_NaN()}) {
        method.stress_strain_h = h;
        EXPECT_THROW(method.stress(frame), std::invalid_argument) << "h=" << h;
        expect_stress_frame_preserved(frame);
    }
}

TEST(GpwDft, StressRejectsFullyMaskedAxesBeforeEvaluatingFrame) {
    auto frame = stress_guard_frame();
    ATV::cpu::gpw::GpwDft method{{}, 80, ATV::cpu::xc::XCType::PADE};
    method.stress_axes = {false, false, false};
    EXPECT_THROW(method.stress(frame), std::invalid_argument);
    expect_stress_frame_preserved(frame);
}

// ── run ───────────────────────────────────────────────────────────────────

TEST(GpwDft, RunRejectsInvalidResidualToleranceBeforeEvaluatingFrame) {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(8);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 3.5 + i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 4;
    }
    const cpu::gpw::Kind H{
        molrs::Element::H,
        cpu::gpw::GaussianBasis(molrs::Element::H, "DZVP-MOLOPT-GTH"),
        cpu::gpw::GthPotential(molrs::Element::H, "GTH-PADE-q1")};
    cpu::gpw::GpwDft method{{H}, 100, cpu::xc::XCType::PADE};
    method.build(frame);
    frame.meta.get(kEnergy) = 42;
    frame.span(kAtom_fx)[0] = 17;
    for (double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
        method.residual_tol = invalid;
        EXPECT_THROW(method.run(frame), std::invalid_argument);
        EXPECT_EQ(frame.meta.get(kEnergy), 42);
        EXPECT_EQ(frame.span(kAtom_fx)[0], 17);
    }
}

TEST(GpwDft, RunBuildsIdenticalOperatorsOnGammaAndSingleKPointPaths) {
    auto atoms = h2_atoms();
    std::size_t nb = 0;
    for (const auto& at : atoms)
        nb += at.basis.size();
    const RealMatrix Pa = trial_P(nb, 0.5);
    const RealMatrix Pb = trial_P(nb, 0.2);

    GpwDft fg = fixed_density_cfg();
    GpwDftAccess::build(fg, atoms);
    const GpwResult& eg = GpwDftAccess::run(fg, atoms, nullptr, &Pa, &Pb);

    GpwDft fk = fixed_density_cfg();
    fk.k_points = {{0.0, 0.0, 0.0}};
    fk.k_point_weights = {1.0};
    GpwDftAccess::build(fk, atoms);
    std::vector<CplxMatrix> Pk_a = {to_cplx(Pa)};
    std::vector<CplxMatrix> Pk_b = {to_cplx(Pb)};
    const GpwResult& ek =
        GpwDftAccess::run(fk, atoms, nullptr, nullptr, nullptr, &Pk_a, &Pk_b);

    // Same functional: every energy term identical.
    EXPECT_NEAR(eg.e_total, ek.e_total, 1e-12);
    EXPECT_NEAR(eg.e_kinetic, ek.e_kinetic, 1e-12);
    EXPECT_NEAR(eg.e_loc_sr, ek.e_loc_sr, 1e-12);
    EXPECT_NEAR(eg.e_es, ek.e_es, 1e-12);
    EXPECT_NEAR(eg.e_xc, ek.e_xc, 1e-12);

    // Same operators: S and both spin KS matrices, element-wise.
    ASSERT_GT(eg.S.shape(0), 0u);
    ASSERT_FALSE(ek.S_k.empty());
    EXPECT_LT(max_abs_diff_rc(eg.S, ek.S_k[0]), 1e-13);
    ASSERT_GT(eg.H_ks.shape(0), 0u);
    ASSERT_FALSE(ek.H_ks_k.empty());
    EXPECT_LT(max_abs_diff_rc(eg.H_ks, ek.H_ks_k[0]), 1e-12);
    EXPECT_LT(max_im(ek.H_ks_k[0]), 1e-14);
    ASSERT_GT(eg.H_ks_beta.shape(0), 0u);
    ASSERT_FALSE(ek.H_ks_k_beta.empty());
    EXPECT_LT(max_abs_diff_rc(eg.H_ks_beta, ek.H_ks_k_beta[0]), 1e-12);
    EXPECT_LT(max_im(ek.H_ks_k_beta[0]), 1e-14);
}

TEST(GpwDft, ConstructorPreservesD2AcrossMove) {
    using namespace ATV;
    cpu::gpw::GpwDft original{{}, cpu::xc::XCType::PBE, pw::D2{0.75, 16, {}}};
    auto moved = std::move(original);
    ASSERT_TRUE(moved.d2);
    EXPECT_EQ(moved.d2->cutoff_bohr, 16);
    EXPECT_EQ(moved.ngrids, 4);
}

TEST(GpwDft, BuildRejectsInvalidNonperiodicOrConflictingD2) {
    using namespace ATV;
    const cpu::gpw::Kind hydrogen{
        molrs::Element::H,
        cpu::gpw::GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
        cpu::gpw::GthPotential(molrs::Element::H, "GTH-PBE-q1")};
    cpu::gpw::GpwDft method{
        {hydrogen}, 80, cpu::xc::XCType::PBE, {}, pw::D2{0.75, -1, {}}};
    auto frame = stress_guard_frame();
    EXPECT_THROW(method.build(frame), std::invalid_argument);
    method.d2->cutoff_bohr = 16;
    method.nonperiodic = true;
    EXPECT_THROW(method.build(frame), std::invalid_argument);
    method.nonperiodic = false;
    method.d3 = true;
    EXPECT_THROW(method.build(frame), std::runtime_error);
    method.d3 = false;
    EXPECT_NO_THROW(method.build(frame));
}

TEST(GpwDft, RunIncludesThermalEntropyInFirstBlochEnergy) {
    auto frame = stress_guard_frame();
    const auto h = molrs::Element::H;
    GpwDft method{
        {{h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PADE-q1")}},
        100.0,
        ATV::cpu::xc::XCType::PADE};
    method.max_iter = 1;
    method.k_mesh[0] = 2;
    method.smearing = ATV::electronic::Smearing::fermi_dirac;
    method.degauss = 0.5;
    method.extra_bands = 2;
    method.build(frame);
    const auto& r = method.run(frame);
    EXPECT_FALSE(r.converged);
    EXPECT_LT(r.e_total, r.e_kinetic + r.e_loc_sr + r.e_es + r.e_xc);
}
