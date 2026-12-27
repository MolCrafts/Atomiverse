/// @file tests/cuda/gpw/test_gpw_solver.cu
/// @brief Unit tests of `cuda::gpw::GpwDft` (cuda/gpw/gpw_solver.cuh): the
///        constructor defaults, the checks of `build()`, and the guards of the
///        Frame entries `run()` / `forces()` / `stress()` and of the
///        explicit-state force and stress assembly. Every case stops at a guard: no SCF
///        and no device work is done, and a rejected entry must leave the
///        outputs of the Frame as they were.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cuda/gpw/gpw_solver.cuh"
#include "atomiverse/cuda/gpw/internal/gpw_access.cuh"

#include <exception>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/generators/xbuilder.hpp>

using ATV::cpu::gpw::GaussianBasis;
using ATV::cpu::gpw::GthPotential;
using ATV::cpu::xc::XCType;

namespace {

std::vector<ATV::cpu::gpw::internal::GpwAtom> h2_atoms() {
    const auto basis = GaussianBasis(molrs::Element::H, "DZV-GTH-PADE");
    const auto pot = GthPotential(molrs::Element::H, "GTH-PADE-q1");
    const double a[3] = {5.5, 6.0, 6.0}, b[3] = {6.5, 6.0, 6.0};
    return {ATV::cpu::gpw::internal::GpwAtom(a, basis, pot, 1),
            ATV::cpu::gpw::internal::GpwAtom(b, basis, pot, 1)};
}

ATV::cpu::Frame h2_frame() {
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12.0 * units::kBohrInAngstrom);
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = (5.5 + i) * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = 6.0 * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = 6.0 * units::kBohrInAngstrom;
        frame.span(kAtom_fx)[i] = 3.0 + i;
        frame.span(kAtom_fy)[i] = 5.0 + i;
        frame.span(kAtom_fz)[i] = 7.0 + i;
    }
    frame.meta.get(kEnergy) = 17.5;
    frame.meta.get(kStress) = {1, 2, 3, 4, 5, 6};
    return frame;
}

ATV::cuda::gpw::GpwDft frame_method() {
    return {
        {{molrs::Element::H, GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
          GthPotential(molrs::Element::H, "GTH-PADE-q1")}},
        80.0,
        XCType::PADE};
}

void expect_frame_outputs_preserved(const ATV::cpu::Frame& frame) {
    using namespace ATV;
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 17.5);
    const MetaF64x6 expected_virial = {1, 2, 3, 4, 5, 6};
    EXPECT_EQ(frame.meta.get(kStress), expected_virial);
    for (int i = 0; i < 2; ++i) {
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[i], 3.0 + i);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[i], 5.0 + i);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[i], 7.0 + i);
    }
}

/// Both overloads of `run()` throw `Exception` and publish nothing.
template <typename Exception>
void expect_run_rejected(ATV::cuda::gpw::GpwDft& method,
                         ATV::cpu::Frame& frame) {
    EXPECT_THROW(method.run(std::as_const(frame)), Exception);
    expect_frame_outputs_preserved(frame);
    EXPECT_THROW(method.run(frame), Exception);
    expect_frame_outputs_preserved(frame);
}

/// `forces()` throws `Exception` and publishes nothing.
template <typename Exception>
void expect_forces_rejected(ATV::cuda::gpw::GpwDft& method,
                            ATV::cpu::Frame& frame) {
    EXPECT_THROW(method.forces(frame), Exception);
    expect_frame_outputs_preserved(frame);
}

/// `stress()` throws `Exception` and publishes nothing.
template <typename Exception>
void expect_stress_rejected(ATV::cuda::gpw::GpwDft& method,
                            ATV::cpu::Frame& frame) {
    EXPECT_THROW(method.stress(frame), Exception);
    expect_frame_outputs_preserved(frame);
}

/// Shear the cell of a Frame the method was already built on.
void shear_cell(ATV::cpu::Frame& frame) {
    auto cell = frame.box.cell();
    cell(0, 1) = 0.1;
    frame.box.set_cell(cell);
}

/// Residual tolerances that `validate_slice_` must refuse.
std::vector<double> invalid_residual_tolerances() {
    return {0., -1., std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity()};
}

} // namespace

// ── Constructor ────────────────────────────────────────────────────────────

TEST(GpwDft, ConstructorDefaultsOmittedGridToCp2kMultigrid) {
    ATV::cuda::gpw::GpwDft method{{}, XCType::PBE};
    EXPECT_DOUBLE_EQ(method.cutoff_ry, 280.0);
    EXPECT_EQ(method.ngrids, 4);
    EXPECT_DOUBLE_EQ(method.rel_cutoff, 40.0);
    EXPECT_DOUBLE_EQ(method.progression_factor, 3.0);
}

// ── build ──────────────────────────────────────────────────────────────────

TEST(ScfAssembly, ConstructorPreparesRealMatricesAndIonicGridOnlyAtGamma) {
    using ATV::cuda::gpw::internal::GpwDftAccess;
    auto method = frame_method();
    auto frame = h2_frame();
    method.build(frame);
    const GpwDftAccess::ScfAssembly gamma(method, h2_atoms());
    const auto n = gamma.geometry.ao.nb();
    ASSERT_GT(n, 0);
    ASSERT_EQ(gamma.X.size(), n * n);
    ASSERT_EQ(gamma.C0.size(), n * n);
    // Both the orthogonalizer and cold-start orbitals are S-orthonormal.
    for (const auto* matrix : {&gamma.X, &gamma.C0})
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double overlap = 0;
                for (int a = 0; a < n; ++a)
                    for (int b = 0; b < n; ++b)
                        overlap +=
                            (*matrix)(a, i) * gamma.S(a, b) * (*matrix)(b, j);
                EXPECT_NEAR(overlap, i == j ? 1.0 : 0.0, 1e-12);
            }
    const GpwDftAccess::ScfAssembly warm(method, h2_atoms(), &gamma.X);
    EXPECT_EQ(warm.C0, gamma.X);
    EXPECT_EQ(gamma.S.size(), n * n);
    EXPECT_EQ(gamma.T.size(), n * n);
    EXPECT_EQ(gamma.Vpp.size(), n * n);
    EXPECT_GT(gamma.S(0, 0), 0);
    EXPECT_GT(gamma.T(0, 0), 0);
    EXPECT_EQ(gamma.n_ion.size(), gamma.geometry.grid.npts());
    EXPECT_EQ(gamma.v_locsr.size(), gamma.n_ion.size());
    method.k_mesh[0] = 2;
    method.build(frame);
    const GpwDftAccess::ScfAssembly bloch(method, h2_atoms());
    EXPECT_FALSE(bloch.geometry.kpoints.empty());
    EXPECT_EQ(bloch.C0.size(), 0);
    EXPECT_EQ(bloch.X.size(), 0);
    EXPECT_TRUE(bloch.n_ion.empty());
    EXPECT_TRUE(bloch.v_locsr.empty());
}

TEST(GpwDft, UsesKpathRoutesThermalGammaThroughBlochAfterMove) {
    auto method = frame_method();
    EXPECT_FALSE(method.uses_kpath());
    method.smearing = ATV::electronic::Smearing::fermi_dirac;
    method.degauss = 0.17;
    method.extra_bands = 3;
    auto moved = std::move(method);
    EXPECT_TRUE(moved.uses_kpath());
    EXPECT_DOUBLE_EQ(moved.degauss, 0.17);
    EXPECT_EQ(moved.extra_bands, 3);
}

TEST(GpwDft, BuildRejectsInvalidFilling) {
    auto method = frame_method();
    auto frame = h2_frame();
    method.smearing = ATV::electronic::Smearing::fermi_dirac;
    method.degauss = 0;
    EXPECT_THROW(method.build(frame), std::invalid_argument);
    method.degauss = 0.1;
    method.smearing = ATV::electronic::Smearing::methfessel_paxton;
    EXPECT_THROW(method.build(frame), std::invalid_argument);
    expect_frame_outputs_preserved(frame);
}

TEST(GpwDft, BuildAcceptsMultiKMesh) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.n_occ = 1;
    method.k_mesh[0] = 2;
    method.k_time_reversal = false;
    EXPECT_NO_THROW(method.build(frame));
}

TEST(GpwDft, BuildRejectsInvalidResidualTolerance) {
    for (double invalid : invalid_residual_tolerances()) {
        auto frame = h2_frame();
        auto method = frame_method();
        method.build(frame);
        method.residual_tol = invalid;
        EXPECT_THROW(method.build(frame), std::invalid_argument);
        expect_frame_outputs_preserved(frame);
    }
}

// ── run ────────────────────────────────────────────────────────────────────

TEST(GpwDft, RunRejectsUnbuiltMethod) {
    auto frame = h2_frame();
    auto method = frame_method();
    expect_run_rejected<std::logic_error>(method, frame);
}

TEST(GpwDft, RunRejectsCellShearedAfterBuild) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    shear_cell(frame);
    expect_run_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, RunRejectsUnsupportedSettingsAfterBuild) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    method.use_ot = true;
    expect_run_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, RunRejectsUnsupportedScfExtensionsBeforeDispatch) {
    struct HostOnly final : ATV::cuda::Criterion {
        std::string name() const override { return "host_only"; }
        ATV::Verdict verdict(const ATV::cuda::LoopState&) override {
            ADD_FAILURE() << "host policy polled during CUDA GPW";
            return ATV::Verdict::Stop;
        }
    } extension;
    for (bool criterion : {true, false}) {
        auto frame = h2_frame();
        auto method = frame_method();
        method.build(frame);
        if (criterion)
            method.add_criterion_ref(extension);
        else
            method.on(ATV::gpw::Phase::ks_build).add_ref(extension);
        expect_run_rejected<std::invalid_argument>(method, frame);
    }
}

TEST(GpwDft, RunRejectsInvalidResidualTolerance) {
    for (double invalid : invalid_residual_tolerances()) {
        auto frame = h2_frame();
        auto method = frame_method();
        method.build(frame);
        method.residual_tol = invalid;
        expect_run_rejected<std::invalid_argument>(method, frame);
    }
}

// ── forces ─────────────────────────────────────────────────────────────────

TEST(GpwDft, ForcesRejectsUnbuiltMethod) {
    auto frame = h2_frame();
    auto method = frame_method();
    expect_forces_rejected<std::logic_error>(method, frame);
}

TEST(GpwDft, ForcesRejectsCellShearedAfterBuild) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    shear_cell(frame);
    expect_forces_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, ForcesRejectsUnsupportedSettingsAfterBuild) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    method.use_ot = true;
    expect_forces_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, ForcesRejectsInvalidResidualTolerance) {
    for (double invalid : invalid_residual_tolerances()) {
        auto frame = h2_frame();
        auto method = frame_method();
        method.build(frame);
        method.residual_tol = invalid;
        expect_forces_rejected<std::invalid_argument>(method, frame);
    }
}

// ── stress ─────────────────────────────────────────────────────────────────

TEST(GpwDft, StressRejectsUnbuiltMethod) {
    auto frame = h2_frame();
    auto method = frame_method();
    expect_stress_rejected<std::logic_error>(method, frame);
}

TEST(GpwDft, StressRejectsCellShearedAfterBuild) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    shear_cell(frame);
    expect_stress_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, StressRejectsUnsupportedSettingsAfterBuild) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    method.use_ot = true;
    expect_stress_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, StressRejectsInvalidResidualTolerance) {
    for (double invalid : invalid_residual_tolerances()) {
        auto frame = h2_frame();
        auto method = frame_method();
        method.build(frame);
        method.residual_tol = invalid;
        expect_stress_rejected<std::invalid_argument>(method, frame);
    }
}

TEST(GpwDft, StressRejectsInvalidStrainStepBeforeEvaluatingFrame) {
    auto frame = h2_frame();
    auto method = frame_method();
    // Probe validation precedes the unbuilt-method check and every CUDA call.
    for (double h :
         {0.0, -1.0, 0.1, 0.2, std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::quiet_NaN()}) {
        method.stress_strain_h = h;
        EXPECT_THROW(method.stress(frame), std::invalid_argument) << "h=" << h;
        expect_frame_outputs_preserved(frame);
    }
}

TEST(GpwDft, StressRejectsFullyMaskedAxesBeforeEvaluatingFrame) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.stress_axes = {false, false, false};
    EXPECT_THROW(method.stress(frame), std::invalid_argument);
    expect_frame_outputs_preserved(frame);
}

// ── forces_from_state_ (through `internal::GpwDftAccess`) ──────────────────

TEST(GpwDft, ForcesFromStateRejectsGeometryWithoutGrids) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.n_occ = 1;
    method.build(frame);
    ATV::cuda::gpw::GpwResult scf;
    scf.converged = true;
    scf.P = xt::zeros<double>({2, 2});
    scf.C = xt::zeros<double>({2, 2});
    scf.eps = {0.0, 0.0};
    // Unit-only state injection: no public Frame entry accepts missing grids.
    const ATV::cpu::gpw::internal::GpwGeometry geometry(
        {}, {12., 12., 12.}, 5., 1e-10, true,
        ATV::cpu::gpw::internal::GpwGridTables::none);
    const ATV::cpu::gpw::internal::GpwWorkspace workspace;
    EXPECT_THROW(ATV::cuda::gpw::internal::GpwDftAccess::forces_from_state(
                     method, geometry, scf, workspace),
                 std::runtime_error);
}

// UKS is admitted past the first-slice check: the throw (here from the empty
// geometry) must come from host assembly, not from a UKS rejection.
TEST(GpwDft, ForcesFromStateAdmitsUksPastFirstSliceCheck) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.n_alpha = 1;
    method.n_beta = 0;
    method.build(frame);
    ATV::cuda::gpw::GpwResult scf;
    scf.converged = true;
    const ATV::cpu::gpw::internal::GpwGeometry geometry(
        {}, {12., 12., 12.}, 5., 1e-10, true,
        ATV::cpu::gpw::internal::GpwGridTables::none);
    const ATV::cpu::gpw::internal::GpwWorkspace workspace;
    try {
        (void)ATV::cuda::gpw::internal::GpwDftAccess::forces_from_state(
            method, geometry, scf, workspace);
        FAIL() << "expected host-assembly throw";
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        EXPECT_EQ(msg.find("UKS forces not on device"), std::string::npos)
            << msg;
    }
}

// ── stress_from_state_ (through `internal::GpwDftAccess`) ──────────────────

TEST(GpwDft, StressFromStateRejectsMultiKResultWithoutPayload) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.n_occ = 1;
    method.k_mesh[0] = 2;
    method.k_time_reversal = false;
    method.build(frame);
    ATV::cpu::gpw::GpwResult fake;
    fake.converged = true;
    // Unit-only access: a full multi-k payload must come from a real solve.
    using Access = ATV::cuda::gpw::internal::GpwDftAccess;
    const auto geometry = Access::assemble_geometry(method, h2_atoms());
    EXPECT_THROW(Access::stress_from_state(method, geometry, fake, {}),
                 std::exception);
}

TEST(GpwDft, StressFromStateRejectsUnconvergedResult) {
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    ATV::cpu::gpw::GpwResult fake;
    fake.converged = false;
    using Access = ATV::cuda::gpw::internal::GpwDftAccess;
    const auto geometry = Access::assemble_geometry(method, h2_atoms());
    EXPECT_THROW(Access::stress_from_state(method, geometry, fake, {}),
                 std::invalid_argument);
    expect_frame_outputs_preserved(frame);
}
