/// @file tests/cuda/longrange/test_pme.cu
/// @brief Unit tests of `cuda::KSpacePME` and `cuda::KSpacePPPM`
///        (cuda/longrange/pme.cuh, src/cuda/longrange/pme.cu):
///        - KSpacePME under a changing cell: the reciprocal virial against
///          central energy differences, and the refreshed device tables
///          against an independent build (kspace_virial_helpers.h);
///        - KSpacePPPM (Hockney–Eastwood ik) energy, forces and virial against
///          the direct reciprocal Ewald sum (cuda::KSpaceEwald at 1e-12) on a
///          small charged cell, orthorhombic and triclinic, neutral and
///          net-charged — both solvers see the same α, device Frame layout
///          and published device Box, so only the mesh discretisation differs
///          (~1e-10 relative in FP64 at α·h ≈ 0.11, order 7);
///        - KSpacePPPM against the literal LAMMPS make_rho / poisson_ik /
///          fieldforce_ik reference (tests/core/pppm_lammps_reference.h) for
///          odd and even orders: the centred charge-assignment stencil and,
///          on even meshes, the Nyquist planes of LAMMPS's full complex
///          transform. Same systems, meshes and reference as the CPU
///          `KSpacePPPM` tests in tests/cpu/longrange/test_pppm.cpp. The
///          odd 9×9×15 mesh has no Nyquist planes; the even 8×8×12 one has
///          all three. FP64 also checks each component against the CPU
///          solver on the original Frame for neutral and charged cells;
///        - KSpacePPPM construction from an accuracy request and from an
///          explicit mesh;
///        - KSpacePME at profile level `scopes`: one scope site per stage,
///          same forces as the graph replay.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/longrange_math.h"
#include "atomiverse/core/profile.h"
#include "atomiverse/core/system_scalars.h"
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/longrange/pppm.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/longrange/pme.cuh"
#include "cuda/precision_helpers.h"

#include "core/pppm_lammps_reference.h"
#include "cuda/longrange/kspace_virial_helpers.h"

using namespace ATV;
namespace ref = ATV::test::lammps_pppm;
namespace lr = atv_test::longrange;

namespace
{

// ── KSpacePPPM against the direct Ewald sum ────────────────────────────────

constexpr double kEwaldAlpha = 0.32;   // 1/Å
constexpr double kEwaldSpacing = 0.35; // Å
constexpr int kEwaldOrder = 7;
constexpr int kEwaldAtoms = 12;

struct EwaldComparison
{
    double energy = 0;
    double virial[6] = {};
    std::vector<double> force; ///< x, y, z planes.
};

/// @brief Evaluate one reciprocal solver once on a fixed charged cell.
/// With `ring`, the launch runs on the ring's stream inside its profile's
/// active site (as a Backend component launch would) and the ring is drained.
template <class Solver>
EwaldComparison evaluate(Solver solver, const std::array<double, 9>& cell, bool neutral,
                         cuda::EventRing* ring = nullptr)
{
    cpu::Frame host(kEwaldAtoms);
    Mat3 h;
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
            h(i, j) = cell[3 * i + j];
    }
    host.box.set_cell(h);
    for (int i = 0; i < kEwaldAtoms; ++i)
    {
        const double s[3] = {std::fmod(0.137 + 0.618034 * i, 1.0), std::fmod(0.291 + 0.414214 * i, 1.0),
                             std::fmod(0.533 + 0.732051 * i, 1.0)};
        const ColKey<StorageReal>* keys[3] = {&kAtom_x, &kAtom_y, &kAtom_z};
        for (int a = 0; a < 3; ++a)
        {
            double r = 0;
            for (int k = 0; k < 3; ++k)
                r += cell[3 * a + k] * s[k];
            host.span(*keys[a])[i] = r;
        }
        host.span(kAtom_charge)[i] = (i % 2 ? -0.8 : 0.8) + (neutral ? 0.0 : 0.05 * (i % 3));
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_tag)[i] = i;
        host.span(kAtom_type)[i] = 0;
    }
    host.rebuild_tag_index(0, kEwaldAtoms);

    cuda::Frame device = cpu::to_cuda(host);
    cudaStream_t stream = nullptr;
    EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    cuda::Box* resident = nullptr;
    EXPECT_EQ(cudaMalloc(&resident, sizeof(cuda::Box)), cudaSuccess);
    cuda::Context ctx{};
    ctx.stream = stream;
    cuda::Box box{};
    box.assign_cell(cell.data());
    box.revision = 1;
    EXPECT_EQ(cudaMemcpy(resident, &box, sizeof(box), cudaMemcpyHostToDevice), cudaSuccess);
    box.resident = resident;
    ctx.host_box = box;

    solver.build({ctx, device});
    EXPECT_EQ(cudaMemset(device.scalars, 0, sizeof(SystemScalars)), cudaSuccess);
    for (auto* f : {device.atoms.fx, device.atoms.fy, device.atoms.fz})
        EXPECT_EQ(cudaMemset(f, 0, kEwaldAtoms * sizeof(cuda::fixed_t)), cudaSuccess);
    if (ring)
    {
        ring->set_stream(stream);
        ctx.profile = ring;
    }
    solver.launch({ctx, device, 0, 0});
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    if (ring)
        ring->harvest_all();

    EwaldComparison r;
    SystemScalars scalars{};
    EXPECT_EQ(cudaMemcpy(&scalars, device.scalars, sizeof(scalars), cudaMemcpyDeviceToHost), cudaSuccess);
    r.energy = scalars.energy;
    for (int k = 0; k < 6; ++k)
        r.virial[k] = scalars.stress[k];
    std::vector<cuda::fixed_t> words(kEwaldAtoms);
    for (auto* f : {device.atoms.fx, device.atoms.fy, device.atoms.fz})
    {
        EXPECT_EQ(cudaMemcpy(words.data(), f, kEwaldAtoms * sizeof(cuda::fixed_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (auto w : words)
            r.force.push_back(cuda::decode_force<double>(w));
    }
    solver.destroy({ctx, device});
    cudaFree(resident);
    cudaStreamDestroy(stream);
    cuda::destroy(device);
    return r;
}

void check_against_ewald(const std::array<double, 9>& cell, bool neutral, const char* label)
{
    const EwaldComparison ewald = evaluate(cuda::KSpaceEwald{kEwaldAlpha, 1.0e-12}, cell, neutral);
    const EwaldComparison pppm = evaluate(cuda::KSpacePPPM{kEwaldAlpha, kEwaldSpacing, kEwaldOrder}, cell, neutral);

    double fmax = 0;
    double wmax = 0;
    double fdiff = 0;
    double wdiff = 0;
    for (std::size_t i = 0; i < ewald.force.size(); ++i)
    {
        fmax = std::max(fmax, std::abs(ewald.force[i]));
        fdiff = std::max(fdiff, std::abs(pppm.force[i] - ewald.force[i]));
    }
    for (int k = 0; k < 6; ++k)
    {
        wmax = std::max(wmax, std::abs(ewald.virial[k]));
        wdiff = std::max(wdiff, std::abs(pppm.virial[k] - ewald.virial[k]));
    }
    std::printf("%s E_ewald=%.12g E_pppm=%.12g |dF|max=%.3g (|F|max=%.3g) "
                "|dW|max=%.3g (|W|max=%.3g)\n",
                label, ewald.energy, pppm.energy, fdiff, fmax, wdiff, wmax);

    // Not vacuous: the reference has a sizeable energy, force and virial.
    ASSERT_GT(std::abs(ewald.energy), 1e-2) << label;
    ASSERT_GT(fmax, 1e-2) << label;
    ASSERT_GT(wmax, 1e-2) << label;

    // FP64: mesh discretisation only — measured on GH200 (CUDA 13.2) at
    // ≤ 5e-11 relative in energy and ≤ 5e-10 of the largest force / virial
    // component on all three cells, so 1e-8 leaves a 20× margin. FP32:
    // spreading, FFT over ~10⁵ points and interpolation compound the
    // order-seven weight errors across the transform stages.
    const double rel = atv_test::tolerance<ATV::cuda::force_t>(1.0e-8, 7 * 7 * 32);
    EXPECT_NEAR(pppm.energy, ewald.energy, rel * std::abs(ewald.energy)) << label;
    for (std::size_t i = 0; i < ewald.force.size(); ++i)
        EXPECT_NEAR(pppm.force[i], ewald.force[i], rel * fmax) << label << " force component " << i;
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(pppm.virial[k], ewald.virial[k], rel * wmax) << label << " virial component " << k;
}

const std::array<double, 9> kOrtho = {11.5, 0, 0, 0, 11.5, 0, 0, 0, 15.5};
const std::array<double, 9> kTriclinic = {14.5, 0, 0, 1.25, 12.5, 0, 0.75, -1.0, 14.5};

/// @brief KSpacePME at `scopes` against its graph replay (see the TEST).
void check_stage_scopes()
{
    // At `scopes` the solver enqueues its stages instead of replaying its
    // graph, so each stage is a scope site; the result is the same program's.
    const auto& cell = kOrtho;
    const EwaldComparison graphed = evaluate(cuda::KSpacePME{kEwaldAlpha, kEwaldSpacing, 6}, cell, true);
    Profile profile{"cuda", "cuda_event"};
    profile.set_level(ProfileLevel::scopes);
    const SiteId site = profile.register_site(ProfileKey{"md", "force", ProfileCategory::kspace, "pme", ""});
    profile.set_active(site);
    cuda::EventRing ring(64);
    ring.init(profile);
    const EwaldComparison scoped = evaluate(cuda::KSpacePME{kEwaldAlpha, kEwaldSpacing, 6}, cell, true, &ring);
    ring.shutdown();
    ASSERT_EQ(scoped.force.size(), graphed.force.size());
    for (std::size_t i = 0; i < graphed.force.size(); ++i)
        EXPECT_DOUBLE_EQ(scoped.force[i], graphed.force[i]) << i;
    EXPECT_NEAR(scoped.energy, graphed.energy, 1e-12 * std::abs(graphed.energy));
    auto calls = [&](const char* scope) -> std::uint64_t {
        for (std::size_t i = 0; i < profile.size(); ++i)
        {
            const auto id = static_cast<SiteId>(i);
            if (profile.is_scope(id) && profile.key(id).scope == scope)
                return profile.stat(id).calls;
        }
        return 0;
    };
    EXPECT_EQ(calls("pme/tables"), 1u);
    EXPECT_EQ(calls("pme/spread"), 1u);
    EXPECT_EQ(calls("pme/fft"), 2u); // forward and inverse
    EXPECT_EQ(calls("pme/solve"), 1u);
    EXPECT_EQ(calls("pme/interp"), 1u);
    EXPECT_EQ(profile.dropped_samples(), 0u);
}

// A cell read as three lengths and three angles has cos(90 deg) = 6e-17 off
// its diagonal. Such round-off must not change the force (test_pme_stencil.cu:
// nor the arithmetic that computes it).
void check_round_off_of_cell()
{
    constexpr double kRight = 6.123233995736766e-17; // cos(90 deg) in FP64
    const std::array<double, 9> right_angled = {
        kOrtho[0], kOrtho[4] * kRight, kOrtho[8] * kRight, 0, kOrtho[4], kOrtho[8] * kRight, 0, 0, kOrtho[8]};
    const auto exact = evaluate(cuda::KSpacePME{kEwaldAlpha, kEwaldSpacing, 6}, kOrtho, true);
    const auto rounded = evaluate(cuda::KSpacePME{kEwaldAlpha, kEwaldSpacing, 6}, right_angled, true);
    double largest = 0;
    for (const double f : exact.force)
        largest = std::max(largest, std::abs(f));
    ASSERT_GT(largest, 1e-2);
    for (std::size_t i = 0; i < exact.force.size(); ++i)
        EXPECT_NEAR(rounded.force[i], exact.force[i], atv_test::tolerance<cuda::force_t>(1e-10, 64) * largest) << i;
}

// ── KSpacePPPM against the LAMMPS reference ────────────────────────────────

constexpr int kStencilAtoms = 10;
constexpr double kStencilAlpha = 0.9;

struct Run
{
    double energy = 0.0;       ///< reciprocal energy, self energy removed [eV]
    std::vector<double> force; ///< 3·n atom-major [eV/Å]
    double virial[6] = {};     ///< xx yy zz xy xz yz [eV]
    std::array<int, 3> mesh{};
};

Run run_cuda(const std::array<double, 9>& cell, const std::vector<double>& frac, const std::vector<double>& q,
             int order, double spacing)
{
    cpu::Frame host(kStencilAtoms);
    host.set_nlocal(kStencilAtoms);
    Mat3 h;
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c)
            h(r, c) = cell[3 * r + c];
    }
    host.box.set_cell(h);
    const ColKey<StorageReal>* axis[3] = {&kAtom_x, &kAtom_y, &kAtom_z};
    for (int i = 0; i < kStencilAtoms; ++i)
    {
        for (int r = 0; r < 3; ++r)
        {
            double x = 0.0;
            for (int c = 0; c < 3; ++c)
                x += cell[3 * r + c] * frac[3 * i + c];
            host.span(*axis[r])[i] = x;
        }
        host.span(kAtom_charge)[i] = q[i];
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_tag)[i] = i;
        host.span(kAtom_type)[i] = 0;
    }
    host.rebuild_tag_index(0, kStencilAtoms);
    cuda::Frame device = cpu::to_cuda(host);
    cudaStream_t stream = nullptr;
    EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    cuda::Box* resident = nullptr;
    EXPECT_EQ(cudaMalloc(&resident, sizeof(cuda::Box)), cudaSuccess);
    cuda::Context ctx{};
    ctx.stream = stream;
    cuda::Box box{};
    box.assign_cell(cell.data());
    box.revision = 1;
    EXPECT_EQ(cudaMemcpy(resident, &box, sizeof(box), cudaMemcpyHostToDevice), cudaSuccess);
    box.resident = resident;
    ctx.host_box = box;

    cuda::KSpacePPPM solver(kStencilAlpha, spacing, order);
    solver.build({ctx, device});
    EXPECT_EQ(cudaMemset(device.scalars, 0, sizeof(SystemScalars)), cudaSuccess);
    for (auto* f : {device.atoms.fx, device.atoms.fy, device.atoms.fz})
        EXPECT_EQ(cudaMemset(f, 0, kStencilAtoms * sizeof(cuda::fixed_t)), cudaSuccess);
    solver.launch({ctx, device, 0, 0});
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    SystemScalars scalars{};
    EXPECT_EQ(cudaMemcpy(&scalars, device.scalars, sizeof(scalars), cudaMemcpyDeviceToHost), cudaSuccess);
    // The device holds force_t charges; remove the self energy it added.
    std::vector<cuda::force_t> charge(kStencilAtoms);
    EXPECT_EQ(
        cudaMemcpy(charge.data(), device.atoms.charge, kStencilAtoms * sizeof(cuda::force_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    double qsq = 0.0;
    for (const cuda::force_t c : charge)
        qsq += static_cast<double>(c) * static_cast<double>(c);
    Run out;
    out.energy = scalars.energy - longrange::self_energy_prefactor(kStencilAlpha, 1.0) * qsq;
    out.mesh = solver.mesh();
    for (int c = 0; c < 6; ++c)
        out.virial[c] = scalars.stress[c];
    std::vector<cuda::fixed_t> words(kStencilAtoms);
    std::vector<double> planes[3];
    cuda::fixed_t* cols[3] = {device.atoms.fx, device.atoms.fy, device.atoms.fz};
    for (int a = 0; a < 3; ++a)
    {
        EXPECT_EQ(cudaMemcpy(words.data(), cols[a], kStencilAtoms * sizeof(cuda::fixed_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (auto w : words)
            planes[a].push_back(cuda::decode_force<double>(w));
    }
    out.force.resize(3 * kStencilAtoms);
    for (int i = 0; i < kStencilAtoms; ++i)
    {
        for (int a = 0; a < 3; ++a)
            out.force[3 * i + a] = planes[a][i];
    }
    solver.destroy({ctx, device});
    cudaFree(resident);
    cudaStreamDestroy(stream);
    cuda::destroy(device);
    // Compare total energies before subtracting the self term. Check even
    // small forces individually, independent of the largest component.
    if constexpr (std::is_same_v<cuda::force_t, double>)
    {
        cpu::Context runtime;
        cpu::KSpacePPPM reference(kStencilAlpha, spacing, order);
        reference.build({runtime, host});
        const cpu::LaunchContext ctx{runtime, host, 0, 0};
        cpu::ZeroForces{}.launch(ctx);
        cpu::ZeroEnergy{}.launch(ctx);
        cpu::ZeroStress{}.launch(ctx);
        reference.launch(ctx);
        EXPECT_EQ(out.mesh, reference.mesh());
        const auto tolerance = [](double value) { return value == 0 ? 1e-12 : 1e-9 * std::abs(value); };
        const double energy = host.meta.get(kEnergy);
        EXPECT_NEAR(scalars.energy, energy, tolerance(energy));
        for (int c = 0; c < 6; ++c)
        {
            const double stress = host.meta.get(kStress)[c];
            EXPECT_NEAR(out.virial[c], stress, tolerance(stress)) << c;
        }
        const AccReal* forces[] = {host.span(kAtom_fx), host.span(kAtom_fy), host.span(kAtom_fz)};
        for (int i = 0; i < kStencilAtoms; ++i)
        {
            for (int a = 0; a < 3; ++a)
            {
                const double force = forces[a][i];
                EXPECT_NEAR(out.force[3 * i + a], force, tolerance(force)) << "atom " << i << " axis " << a;
            }
        }
        reference.destroy({runtime, host});
    }
    return out;
}

void check_stencil(const std::array<double, 9>& cell, int order, double spacing, const std::array<int, 3>& mesh,
                   double x_shift = 0.0)
{
    SCOPED_TRACE("order " + std::to_string(order) + ", mesh " + std::to_string(mesh[0]) + "x" +
                 std::to_string(mesh[1]) + "x" + std::to_string(mesh[2]));
    std::vector<double> frac(3 * kStencilAtoms);
    std::vector<double> q(kStencilAtoms);
    for (int i = 0; i < kStencilAtoms; ++i)
    {
        frac[3 * i + 0] = std::fmod(0.137 + x_shift + 0.618034 * i, 1.0);
        frac[3 * i + 1] = std::fmod(0.291 + 0.414214 * i, 1.0);
        frac[3 * i + 2] = std::fmod(0.533 + 0.732051 * i, 1.0);
        q[i] = i % 2 ? -0.8 : 0.8;
    }
    // The literal spectral sum below omits the neutralizing background.
    // Exercise it separately against FFTW, including the diagonal virial.
    if constexpr (std::is_same_v<cuda::force_t, double>)
    {
        SCOPED_TRACE("net charge +0.375");
        auto charged = q;
        charged.front() += 0.375;
        run_cuda(cell, frac, charged, order, spacing);
    }
    const Run gpu = run_cuda(cell, frac, q, order, spacing);
    ASSERT_EQ(gpu.mesh, mesh);
    const int K[3] = {mesh[0], mesh[1], mesh[2]};
    const ref::Result lammps = ref::solve(cell.data(), frac, q, K, kStencilAlpha, order);
    // FP64: fixed-point force columns and atomics. FP32: the 3-D spread and
    // gather round float spline weights of up to seventh order.
    const double e_tol = atv_test::tolerance<ATV::cuda::force_t>(1e-11, 3 * 7 * 7);
    // Bound interpolation error relative to the largest force component.
    const double f_tol = atv_test::tolerance<ATV::cuda::force_t>(1e-10, 3 * 7 * 7);
    double fmax = 0.0;
    double dfmax = 0.0;
    for (int k = 0; k < 3 * kStencilAtoms; ++k)
    {
        fmax = std::max(fmax, std::abs(lammps.force[k]));
        dfmax = std::max(dfmax, std::abs(gpu.force[k] - lammps.force[k]));
    }
    EXPECT_NEAR(gpu.energy, lammps.energy, e_tol * std::abs(lammps.energy));
    EXPECT_LT(dfmax, f_tol * fmax);
    double wmax = 0.0;
    double dwmax = 0.0;
    for (int c = 0; c < 6; ++c)
    {
        wmax = std::max(wmax, std::abs(lammps.virial[c]));
        dwmax = std::max(dwmax, std::abs(gpu.virial[c] - lammps.virial[c]));
    }
    EXPECT_GT(wmax, 0.0);
    EXPECT_LT(dwmax, e_tol * wmax);
    // The one-sided smooth-PME placement is ≥ 5e-4 away for odd orders here,
    // so the tolerances above separate the two stencils on either precision.
    if (order % 2)
    {
        const ref::Result one_sided = ref::solve(cell.data(), frac, q, K, kStencilAlpha, order, 0.5 * order);
        EXPECT_GT(std::abs(one_sided.energy - lammps.energy), 20 * e_tol * std::abs(lammps.energy));
    }
}

} // namespace

// ── KSpacePME ──────────────────────────────────────────────────────────────

TEST(KSpacePME, LaunchVirialMatchesStrainDerivativeOnEvenOrthorhombicNeutralCell)
{
    lr::check_virial<cuda::KSpacePME>(lr::kEvenOrtho, true, "even-ortho-neutral");
}

TEST(KSpacePME, LaunchVirialMatchesStrainDerivativeOnOddTriclinicChargedCell)
{
    lr::check_virial<cuda::KSpacePME>(lr::kOddTriclinic, false, "odd-triclinic-charged");
}

TEST(KSpacePME, LaunchVirialMatchesStrainDerivativeOnEvenTriclinicNyquistMesh)
{
    lr::check_virial<cuda::KSpacePME>(lr::kEvenTriclinic, false, "even-triclinic-charged");
}

TEST(KSpacePME, LaunchRefreshesTablesWhenCellChanges) { lr::check_changed_cell<cuda::KSpacePME>(); }

TEST(KSpacePME, InvalidateInputsRenewsBackgroundOfChangedCharges) { lr::check_changed_charges<cuda::KSpacePME>(); }

TEST(KSpacePME, LaunchRecordsStageScopesWithoutChangingResult) { check_stage_scopes(); }

TEST(KSpacePME, LaunchIgnoresRoundOffOfCellGivenByAngles) { check_round_off_of_cell(); }

// ── KSpacePPPM ─────────────────────────────────────────────────────────────

TEST(KSpacePPPM, LaunchMatchesEwaldOnOrthorhombicNeutralCell)
{
    check_against_ewald(kOrtho, true, "pppm-ortho-neutral");
}

TEST(KSpacePPPM, LaunchMatchesEwaldOnOrthorhombicChargedCell)
{
    check_against_ewald(kOrtho, false, "pppm-ortho-charged");
}

TEST(KSpacePPPM, LaunchMatchesEwaldOnTriclinicChargedCell)
{
    check_against_ewald(kTriclinic, false, "pppm-triclinic-charged");
}

TEST(KSpacePPPM, LaunchMatchesLammpsStencilOnOrthorhombicCell)
{
    const std::array<double, 9> cell = {6.3, 0, 0, 0, 6.3, 0, 0, 0, 10.4};
    for (int order : {3, 4, 5, 6, 7})
        check_stencil(cell, order, 0.7, {9, 9, 15});
}

TEST(KSpacePPPM, LaunchMatchesLammpsStencilOnTriclinicCell)
{
    const std::array<double, 9> cell = {6.3, 0.7, -0.6, 0, 6.25, 0.9, 0, 0, 10.4};
    for (int order : {4, 5, 7})
        check_stencil(cell, order, 0.7, {9, 9, 15});
}

// LAMMPS's ik derivative along a Nyquist index cancels in the real part of
// its complex transform; the folded r2c tables reproduce that and the
// conjugate pair's energy and virial.
TEST(KSpacePPPM, LaunchMatchesLammpsNyquistPlanesOnEvenMesh)
{
    const std::array<double, 9> cell = {6.4, 0, 0, 0, 6.4, 0, 0, 0, 9.6};
    // Shift x by 3/4 of a mesh spacing so the order-3..7 LAMMPS energies
    // differ by far more than the FP32 tolerance (order 7: 1.09e-3 relative).
    for (int order : {3, 4, 5, 6, 7})
        check_stencil(cell, order, 0.8, {8, 8, 12}, 0.75 / 8);
}

TEST(KSpacePPPM, LaunchMatchesLammpsNyquistPlanesOnEvenTriclinicMesh)
{
    const std::array<double, 9> cell = {6.4, 0.7, -0.6, 0, 6.35, 0.9, 0, 0, 9.5};
    for (int order : {4, 5, 6})
        check_stencil(cell, order, 0.8, {8, 8, 12});
}

// Only x has a Nyquist plane. The last stored z frequency still has a
// distinct conjugate partner, unlike the endpoint of an even-length FFT.
TEST(KSpacePPPM, LaunchFoldsOnlyTheEvenAxisOnMixedParityTriclinicMesh)
{
    const std::array<double, 9> cell = {6.2, 0.7, -0.6, 0, 6.9, 0.9, 0, 0, 11.5};
    check_stencil(cell, 6, 0.8, {8, 9, 15});
}

// The mesh and α that `longrange::pppm_from_accuracy` picks for this request
// are pinned against LAMMPS PPPM::init by
// PppmAccuracy.MeshAndAlphaMatchLammpsInit
// (tests/core/test_pppm_accuracy.cpp, case ortho_o6); the CUDA solver must
// take the same α.
TEST(KSpacePPPM, FromAccuracyUsesCpuAlphaRule)
{
    longrange::PppmAccuracyRequest req;
    req.accuracy = 1e-4;
    req.cutoff = 6.0;
    req.order = 6;
    const double cell[9] = {12, 0, 0, 0, 13, 0, 0, 0, 14};
    for (int k = 0; k < 9; ++k)
        req.cell[k] = cell[k];
    req.natoms = 40;
    req.qsqsum = 40.0;
    const auto chosen = longrange::pppm_from_accuracy(req);
    cuda::KSpacePPPM solver = cuda::KSpacePPPM::from_accuracy(req);
    EXPECT_EQ(solver.long_range_contract().alpha, AccReal(chosen.alpha));
}

TEST(KSpacePPPM, ConstructorRejectsZeroMeshDimension)
{
    EXPECT_THROW((cuda::KSpacePPPM{0.3, std::array<int, 3>{8, 0, 8}}), std::invalid_argument);
}
