/// @file tests/cuda/gpw/test_gpw.cu
/// @brief Unit tests of `cuda::gpw::GpwDft` (cuda/gpw/gpw.cuh): the
///        constructor defaults, the checks of `build()`, and the guards of the
///        Frame entries `calc_energy()` / `calc_forces()` / `calc_stress()` and of the
///        explicit-state force and stress assembly. Every case stops at a guard: no SCF
///        and no device work is done, and a rejected entry must leave the
///        outputs of the Frame as they were.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cuda/gpw/gpw.cuh"
#include "atomiverse/cuda/gpw/internal/gpw_access.cuh"

#include <cmath>
#include <exception>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/generators/xbuilder.hpp>

using ATV::cpu::gpw::GaussianBasis;
using ATV::cpu::gpw::GthPotential;
using ATV::cpu::xc::XCType;

namespace
{

std::vector<ATV::cpu::gpw::internal::GpwAtom> h2_atoms()
{
    const auto basis = GaussianBasis(molrs::Element::H, "DZV-GTH-PADE");
    const auto pot = GthPotential(molrs::Element::H, "GTH-PADE-q1");
    const double a[3] = {5.5, 6.0, 6.0};
    const double b[3] = {6.5, 6.0, 6.0};
    return {ATV::cpu::gpw::internal::GpwAtom(a, basis, pot, 1), ATV::cpu::gpw::internal::GpwAtom(b, basis, pot, 1)};
}

ATV::cpu::Frame h2_frame()
{
    using namespace ATV;
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(12.0 * units::kBohrInAngstrom);
    for (int i = 0; i < 2; ++i)
    {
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

ATV::cuda::gpw::GpwDft frame_method()
{
    return {{{molrs::Element::H, GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
              GthPotential(molrs::Element::H, "GTH-PADE-q1")}},
            80.0,
            XCType::PADE};
}

void expect_frame_outputs_preserved(const ATV::cpu::Frame& frame)
{
    using namespace ATV;
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 17.5);
    const MetaF64x6 expected_virial = {1, 2, 3, 4, 5, 6};
    EXPECT_EQ(frame.meta.get(kStress), expected_virial);
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[i], 3.0 + i);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[i], 5.0 + i);
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[i], 7.0 + i);
    }
}

/// Both overloads of `calc_energy()` throw `Exception` and publish nothing.
template <typename Exception>
void expect_run_rejected(ATV::cuda::gpw::GpwDft& method, ATV::cpu::Frame& frame)
{
    EXPECT_THROW(method.calc_energy(std::as_const(frame)), Exception);
    expect_frame_outputs_preserved(frame);
    EXPECT_THROW(method.calc_energy(frame), Exception);
    expect_frame_outputs_preserved(frame);
}

/// `calc_forces()` throws `Exception` and publishes nothing.
template <typename Exception>
void expect_forces_rejected(ATV::cuda::gpw::GpwDft& method, ATV::cpu::Frame& frame)
{
    EXPECT_THROW(method.calc_forces(frame), Exception);
    expect_frame_outputs_preserved(frame);
}

/// `calc_stress()` throws `Exception` and publishes nothing.
template <typename Exception>
void expect_stress_rejected(ATV::cuda::gpw::GpwDft& method, ATV::cpu::Frame& frame)
{
    EXPECT_THROW(method.calc_stress(frame), Exception);
    expect_frame_outputs_preserved(frame);
}

/// Shear the cell of a Frame the method was already built on.
void shear_cell(ATV::cpu::Frame& frame)
{
    auto cell = frame.box.cell();
    cell(0, 1) = 0.1;
    frame.box.set_cell(cell);
}

} // namespace

// ── Constructor ────────────────────────────────────────────────────────────

TEST(GpwDft, ConstructorDefaultsOmittedGridToCp2kMultigrid)
{
    ATV::cuda::gpw::GpwDft method{{}, XCType::PBE};
    EXPECT_DOUBLE_EQ(method.cutoff_ry(), 280.0);
    EXPECT_EQ(method.ngrids(), 4);
    EXPECT_DOUBLE_EQ(method.rel_cutoff(), 40.0);
    EXPECT_DOUBLE_EQ(method.progression_factor(), 3.0);
}

// ── build ──────────────────────────────────────────────────────────────────

TEST(ScfAssembly, ConstructorPreparesRealMatricesAndIonicGridOnlyAtGamma)
{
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
    {
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                double overlap = 0;
                for (int a = 0; a < n; ++a)
                {
                    for (int b = 0; b < n; ++b)
                        overlap += (*matrix)(a, i) * gamma.S(a, b) * (*matrix)(b, j);
                }
                EXPECT_NEAR(overlap, i == j ? 1.0 : 0.0, 1e-12);
            }
        }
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
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}});
    method.build(frame);
    const GpwDftAccess::ScfAssembly bloch(method, h2_atoms());
    EXPECT_FALSE(bloch.geometry.kpoints.empty());
    EXPECT_EQ(bloch.C0.size(), 0);
    EXPECT_EQ(bloch.X.size(), 0);
    EXPECT_TRUE(bloch.n_ion.empty());
    EXPECT_TRUE(bloch.v_locsr.empty());
}

TEST(GpwDft, BuildAcceptsMultiKMesh)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}, false, false});
    EXPECT_NO_THROW(method.build(frame));
    EXPECT_EQ(method.n_occ(), 1);
}

TEST(GpwDft, BuildRejectsParametersWithoutDevicePath)
{
    const std::vector<void (*)(ATV::cuda::gpw::GpwDft&)> unsupported = {
        [](auto& m) { m.set_smearing(ATV::electronic::Smearing::fermi_dirac); },
        [](auto& m) { m.set_plus_u({{molrs::Element::H, 0, 1.0}}); },
        [](auto& m) { m.set_spin(1, 1, {1.0, -1.0}); },
        [](auto& m) { m.set_dispersion(ATV::gpw::D3{}); },
        [](auto& m) { m.set_nonperiodic(true); },
        [](auto& m) { m.set_orbital_transformation(true); },
        [](auto& m) { m.set_local_pp_on_grid(false); },
    };
    for (std::size_t i = 0; i < unsupported.size(); ++i)
    {
        auto frame = h2_frame();
        auto method = frame_method();
        unsupported[i](method);
        EXPECT_THROW(method.build(frame), std::invalid_argument) << "case " << i;
    }
}

// ── run ────────────────────────────────────────────────────────────────────

TEST(GpwDft, RunRejectsUnbuiltMethod)
{
    auto frame = h2_frame();
    auto method = frame_method();
    expect_run_rejected<std::logic_error>(method, frame);
}

TEST(GpwDft, RunRejectsCellShearedAfterBuild)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    shear_cell(frame);
    expect_run_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, RunRejectsUnsupportedSettingsAfterBuild)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    method.set_orbital_transformation(true);
    expect_run_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, RunRejectsUnsupportedScfExtensionsBeforeDispatch)
{
    struct HostOnly final : ATV::cuda::Criterion
    {
        [[nodiscard]] std::string name() const override { return "host_only"; }
        ATV::Verdict verdict(const ATV::cuda::LoopState& /*state*/) override
        {
            ADD_FAILURE() << "host policy polled during CUDA GPW";
            return ATV::Verdict::Stop;
        }
    } extension;
    for (bool criterion : {true, false})
    {
        auto frame = h2_frame();
        auto method = frame_method();
        method.build(frame);
        if (criterion)
        {
            method.add_criterion_ref(extension);
        }
        else
        {
            method.on(ATV::gpw::Phase::ks_build).add_ref(extension);
        }
        expect_run_rejected<std::invalid_argument>(method, frame);
    }
}

// ── forces ─────────────────────────────────────────────────────────────────

/// Derivatives that the CPU assembles from the state of the device SCF agree
/// with those of the CPU method at the same state. The loose tolerances accept
/// an early iterate, the same one on both.
TEST(GpwDft, HostAssembledForcesAndStressMatchCpu)
{
    using namespace ATV;
    const auto method = [](auto type, bool uks, bool k_mesh) {
        typename decltype(type)::type m{{{molrs::Element::H, GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                                          GthPotential(molrs::Element::H, "GTH-PADE-q1")}},
                                        80.0,
                                        XCType::PADE};
        if (uks)
            m.set_spin(2, 0);
        if (k_mesh)
            m.set_k_points(electronic::MonkhorstPack{{2, 1, 1}, false, false});
        m.set_convergence(1e-11, 1e-9);
        return m;
    };
    cpu::Frame geometry = h2_frame();
    geometry.span(kAtom_y)[1] += 0.2;
    geometry.span(kAtom_z)[0] -= 0.1;
    for (const auto& [uks, k_mesh] : {std::pair{true, false}, {false, true}, {true, true}})
    {
        SCOPED_TRACE(::testing::Message() << "uks " << uks << ", k mesh " << k_mesh);
        cpu::Frame on_cpu = geometry;
        cpu::Frame on_device = geometry;
        auto host = method(std::type_identity<cpu::gpw::GpwDft>{}, uks, k_mesh);
        auto device = method(std::type_identity<cuda::gpw::GpwDft>{}, uks, k_mesh);
        host.build(on_cpu);
        device.build(on_device);
        host.calc_forces(on_cpu);
        device.calc_forces(on_device);
        // The two start from different densities at k points, so they are
        // compared where both have converged.
        ASSERT_TRUE(host.last_result().converged);
        ASSERT_TRUE(device.last_result().converged);
        EXPECT_NEAR(on_device.meta.get(kEnergy), on_cpu.meta.get(kEnergy), 1e-9);
        for (int i = 0; i < 2; ++i)
        {
            EXPECT_GT(std::abs(on_cpu.span(kAtom_fx)[i]), 1.0);
            EXPECT_NEAR(on_device.span(kAtom_fx)[i], on_cpu.span(kAtom_fx)[i], 1e-8);
            EXPECT_NEAR(on_device.span(kAtom_fy)[i], on_cpu.span(kAtom_fy)[i], 1e-8);
            EXPECT_NEAR(on_device.span(kAtom_fz)[i], on_cpu.span(kAtom_fz)[i], 1e-8);
        }
        const auto expected = host.calc_stress(on_cpu);
        const auto stress = device.calc_stress(on_device);
        EXPECT_GT(std::abs(expected[0]), 1e-2);
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(stress[k], expected[k], 1e-10) << "component " << k;
    }
}

TEST(GpwDft, ForcesRejectsUnbuiltMethod)
{
    auto frame = h2_frame();
    auto method = frame_method();
    expect_forces_rejected<std::logic_error>(method, frame);
}

TEST(GpwDft, ForcesRejectsCellShearedAfterBuild)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    shear_cell(frame);
    expect_forces_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, ForcesRejectsUnsupportedSettingsAfterBuild)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    method.set_orbital_transformation(true);
    expect_forces_rejected<std::invalid_argument>(method, frame);
}

// ── stress ─────────────────────────────────────────────────────────────────

TEST(GpwDft, StressRejectsUnbuiltMethod)
{
    auto frame = h2_frame();
    auto method = frame_method();
    expect_stress_rejected<std::logic_error>(method, frame);
}

TEST(GpwDft, StressRejectsCellShearedAfterBuild)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    shear_cell(frame);
    expect_stress_rejected<std::invalid_argument>(method, frame);
}

TEST(GpwDft, StressRejectsUnsupportedSettingsAfterBuild)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    method.set_orbital_transformation(true);
    expect_stress_rejected<std::invalid_argument>(method, frame);
}

// ── forces_from_state_ (through `internal::GpwDftAccess`) ──────────────────

TEST(GpwDft, ForcesFromStateRejectsGeometryWithoutGrids)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    ATV::cuda::gpw::GpwResult scf;
    scf.converged = true;
    scf.P = xt::zeros<double>({2, 2});
    scf.C = xt::zeros<double>({2, 2});
    scf.eps = {0.0, 0.0};
    // Unit-only state injection: no public Frame entry accepts missing grids.
    const ATV::cpu::gpw::internal::GpwGeometry geometry({}, {12., 12., 12.}, 5., 1e-10, true,
                                                        ATV::cpu::gpw::internal::GpwGridTables::none);
    const ATV::cpu::gpw::internal::GpwWorkspace workspace;
    EXPECT_THROW(ATV::cuda::gpw::internal::GpwDftAccess::forces_from_state(method, geometry, scf, workspace),
                 std::runtime_error);
}

// UKS is admitted past the first-slice check: the throw (here from the empty
// geometry) must come from host assembly, not from a UKS rejection.
TEST(GpwDft, ForcesFromStateAdmitsUksPastFirstSliceCheck)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.set_spin(1, 0);
    method.build(frame);
    ATV::cuda::gpw::GpwResult scf;
    scf.converged = true;
    const ATV::cpu::gpw::internal::GpwGeometry geometry({}, {12., 12., 12.}, 5., 1e-10, true,
                                                        ATV::cpu::gpw::internal::GpwGridTables::none);
    const ATV::cpu::gpw::internal::GpwWorkspace workspace;
    try
    {
        (void)ATV::cuda::gpw::internal::GpwDftAccess::forces_from_state(method, geometry, scf, workspace);
        FAIL() << "expected host-assembly throw";
    }
    catch (const std::exception& e)
    {
        const std::string msg = e.what();
        EXPECT_EQ(msg.find("UKS forces not on device"), std::string::npos) << msg;
    }
}

// ── stress_from_state_ (through `internal::GpwDftAccess`) ──────────────────

TEST(GpwDft, StressFromStateRejectsMultiKResultWithoutPayload)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.set_k_points(ATV::electronic::MonkhorstPack{{2, 1, 1}, false, false});
    method.build(frame);
    ATV::cpu::gpw::GpwResult fake;
    fake.converged = true;
    // Unit-only access: a full multi-k payload must come from a real solve.
    using Access = ATV::cuda::gpw::internal::GpwDftAccess;
    const auto geometry = Access::assemble_geometry(method, h2_atoms());
    EXPECT_THROW(Access::stress_from_state(method, geometry, fake, {}), std::exception);
}

TEST(GpwDft, StressFromStateRejectsUnconvergedResult)
{
    auto frame = h2_frame();
    auto method = frame_method();
    method.build(frame);
    ATV::cpu::gpw::GpwResult fake;
    fake.converged = false;
    using Access = ATV::cuda::gpw::internal::GpwDftAccess;
    const auto geometry = Access::assemble_geometry(method, h2_atoms());
    EXPECT_THROW(Access::stress_from_state(method, geometry, fake, {}), std::invalid_argument);
    expect_frame_outputs_preserved(frame);
}
