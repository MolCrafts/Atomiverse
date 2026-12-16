/// @file tests/cuda/planewave/internal/test_device_solver.cu
/// @brief Unit tests of `cuda::pw::internal::DeviceBandSolver`
///        (cuda/planewave/internal/device_solver.cuh): the constructor's
///        stream contract, `accumulate_final_density` against the legacy
///        `accumulate_density`, and `apply_h_host` against the CPU full
///        Hamiltonian under a rescaled NC projector gauge. No SCF.
#include "../../../cpu/planewave/nc_gauge_fixture.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
#include <algorithm>
#include <array>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace ATV;
namespace host = cpu::pw::internal;
namespace dev = cuda::pw::internal;

struct Resources {
    cudaStream_t stream = nullptr;
    std::vector<void*> p;
    Resources() {
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    ~Resources() {
        cudaStreamSynchronize(stream);
        for (auto* q : p)
            cudaFree(q);
        cudaStreamDestroy(stream);
    }
    template <class T>
    T* allocate(std::size_t n) {
        T* q = nullptr;
        ATV_CUDA_CHECK(cudaMalloc(&q, n * sizeof(T)));
        p.push_back(q);
        return q;
    }
};
void require(bool ok, const char* s) {
    if (!ok)
        throw std::runtime_error(s);
}

constexpr int kN = 4, kNr = 64;
constexpr double kVolume = 120, kTiny = 5e-15;
// Band residual threshold [Ha] of the solve tests below: the eigenvalue error
// is second order in the residual (~1e-12), inside their 1e-10 checks.
constexpr double kBandTolerance = 1e-6;

/// Free-electron two-band solver on a 4³ grid (three G vectors, no
/// projectors), solved once, with its density and V_eff grids bound.
struct FinalDensityCase {
    std::vector<double> actual = std::vector<double>(kNr);
    std::vector<double> sentinel = std::vector<double>(kNr, .125);
    host::PWKMesh mesh;
    xt::xarray<AccReal> eigenvalues;
    Resources gpu;
    dev::DeviceBandSolver solver{kN, kN, kN, 2, gpu.stream};
    double* rho = nullptr;
    double* veff = nullptr;

    FinalDensityCase() {
        host::GVectorList g;
        g.nx = g.ny = g.nz = kN;
        g.h = {0, 1, 0};
        g.k = {0, 0, 1};
        g.l = {0, 0, 0};
        g.g = {{0, 0, 0}, {2 * M_PI / 4, 0, 0}, {0, 2 * M_PI / 5, 0}};
        for (const auto& q : g.g)
            g.ekin.push_back(.5 * q.norm_squared());
        mesh.gv_k = {g};
        mesh.kb_proj_k.resize(1);
        mesh.atom_wfc_k.resize(1);
        rho = gpu.allocate<double>(kNr);
        veff = gpu.allocate<double>(kNr);
        ATV_CUDA_CHECK(
            cudaMemsetAsync(rho, 0, kNr * sizeof(double), gpu.stream));
        ATV_CUDA_CHECK(
            cudaMemsetAsync(veff, 0, kNr * sizeof(double), gpu.stream));
        solver.bind_grids(rho, veff);
        solver.build_kpoints(mesh, {}, kVolume, {});
        solver.bind_kpoint(0);
        solver.solve(eigenvalues, 20, 1e-10, false, 0);
        require(eigenvalues.size() == 2, "free-electron two-band shape");
    }

    /// Density of occupations `f` through `accumulate_final_density`
    /// (`exact`) or the legacy `accumulate_density`, from a zeroed grid.
    std::vector<double> capture(bool exact, const std::array<double, 2>& f,
                                const cufftDoubleComplex* saved = nullptr) {
        ATV_CUDA_CHECK(
            cudaMemsetAsync(rho, 0, kNr * sizeof(double), gpu.stream));
        if (exact)
            solver.accumulate_final_density(1., kVolume, f, saved);
        else
            solver.accumulate_density(1., kVolume, f.data(), 2);
        ATV_CUDA_CHECK(cudaMemcpyAsync(actual.data(), rho, kNr * sizeof(double),
                                       cudaMemcpyDeviceToHost, gpu.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
        return actual;
    }
};

struct DeviceGrids {
    cudaStream_t stream;
    AccReal* rho = nullptr;
    AccReal* veff = nullptr;
    explicit DeviceGrids(cudaStream_t value) : stream(value) {}
    ~DeviceGrids() {
        cudaStreamSynchronize(stream);
        cudaFree(veff);
        cudaFree(rho);
    }
};
} // namespace

// Stream contract (cuda-pw-nondefault-stream): a solver handed a stream
// shares that serial chain; a stand-alone solver (diagnostics) still refuses
// the default stream. Physics-free: only the handle identity.
TEST(DeviceBandSolver, ConstructorBorrowsGivenStreamOrCreatesNonDefaultOne) {
    Resources gpu;
    ASSERT_NE(gpu.stream, static_cast<cudaStream_t>(nullptr));
    dev::DeviceBandSolver solver(kN, kN, kN, 2, gpu.stream);
    EXPECT_EQ(solver.stream(), gpu.stream);

    dev::DeviceBandSolver own(kN, kN, kN, 2);
    ASSERT_NE(own.stream(), static_cast<cudaStream_t>(nullptr));
    EXPECT_NE(own.stream(), gpu.stream);
}

TEST(DeviceBandSolver, CachedRitzKeepsSpinChannelsApart) {
    FinalDensityCase c;
    EXPECT_THROW(c.solver.cached_ritz(0, 0), std::logic_error);
    c.solver.ensure_ritz_cache(1);
    EXPECT_THROW(c.solver.cached_ritz(0, 1), std::logic_error);
    c.solver.ensure_ritz_cache(2);
    // Two bands of the three-mode sphere per channel.
    EXPECT_EQ(c.solver.cached_ritz(0, 1) - c.solver.cached_ritz(0, 0), 6);
    c.solver.stash_ritz(1);
    const auto current = c.capture(true, {1, 1});
    const auto cached = c.capture(true, {1, 1}, c.solver.cached_ritz(0, 1));
    EXPECT_EQ(current, cached);
    EXPECT_THROW(c.solver.load_ritz(0, 2), std::logic_error);
}

TEST(DeviceBandSolver, AccumulateFinalDensityUsesEachSavedSpinBlock) {
    FinalDensityCase fixture;
    const double amplitude = std::sqrt(.5);
    std::array<cufftDoubleComplex, 12> coefficients{};
    coefficients[0].x = coefficients[1].x = coefficients[6].x = amplitude;
    coefficients[7].x = -amplitude;
    auto* saved = fixture.gpu.allocate<cufftDoubleComplex>(coefficients.size());
    ATV_CUDA_CHECK(cudaMemcpyAsync(saved, coefficients.data(),
                                   sizeof(coefficients), cudaMemcpyHostToDevice,
                                   fixture.gpu.stream));
    const auto alpha = fixture.capture(true, {kTiny, 0}, saved);
    const auto beta = fixture.capture(true, {kTiny, 0}, saved + 6);
    EXPECT_NEAR(alpha.front() * kVolume / kTiny, 2., 1e-12);
    EXPECT_NEAR(beta.front() * kVolume / kTiny, 0., 1e-12);
    for (int point = 0; point < kNr; ++point)
        EXPECT_NEAR((alpha[point] + beta[point]) * kVolume / kTiny, 2., 1e-12);
}

// An isolated tiny occupation survives the exact final density (to grid and
// integral precision) while the legacy path drops it entirely.
TEST(DeviceBandSolver, AccumulateFinalDensityRetainsIsolatedTinyTails) {
    FinalDensityCase c;
    for (double tail : {kTiny, -kTiny, 1e-16}) {
        const auto legacy = c.capture(false, {0, tail}),
                   exact = c.capture(true, {0, tail});
        double integral = 0, old_integral = 0, grid_error = 0;
        for (int i = 0; i < kNr; ++i) {
            require(legacy[i] == 0, "legacy tiny cutoff retained");
            grid_error =
                std::max(grid_error, std::abs(exact[i] * kVolume / tail - 1));
            integral += exact[i] * kVolume / kNr;
            old_integral += legacy[i] * kVolume / kNr;
        }
        const double scaled = std::abs(integral / tail - 1),
                     old_scaled = std::abs(old_integral / tail - 1);
        require(grid_error < 1e-12 && scaled < 1e-12 && old_scaled == 1,
                "isolated tail scaled density control");
        std::printf(
            "DENSITY_TAIL f=%.17g integrated=%.17g old_scaled_error=%.17g "
            "exact_scaled_error=%.17g grid_scaled_error=%.17g\n",
            tail, integral, old_scaled, scaled, grid_error);
    }
}

TEST(DeviceBandSolver,
     AccumulateFinalDensityMatchesLegacyDensityForOrdinaryOccupations) {
    FinalDensityCase c;
    const auto old_normal = c.capture(false, {.3, .7}),
               new_normal = c.capture(true, {.3, .7});
    for (int i = 0; i < kNr; ++i) {
        require(old_normal[i] == new_normal[i],
                "normal legacy density unchanged bitwise");
        require(std::abs(new_normal[i] - 1 / kVolume) < 1e-15,
                "two-band normal analytic density");
    }
}

TEST(DeviceBandSolver, AccumulateFinalDensityGivesZeroForEmptyOccupations) {
    FinalDensityCase c;
    const auto empty = c.capture(true, {0, 0});
    for (double r : empty)
        require(r == 0, "exact empty occupation zero");
}

TEST(DeviceBandSolver,
     AccumulateFinalDensityRejectsNonfiniteOccupationBeforeMutation) {
    FinalDensityCase c;
    ATV_CUDA_CHECK(cudaMemcpyAsync(c.rho, c.sentinel.data(),
                                   kNr * sizeof(double), cudaMemcpyHostToDevice,
                                   c.gpu.stream));
    bool rejected = false;
    try {
        c.solver.accumulate_final_density(
            1., kVolume,
            std::array<double, 2>{.3, std::numeric_limits<double>::quiet_NaN()},
            nullptr);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "nonfinite final f rejected");
    ATV_CUDA_CHECK(cudaMemcpyAsync(c.actual.data(), c.rho, kNr * sizeof(double),
                                   cudaMemcpyDeviceToHost, c.gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(c.gpu.stream));
    require(c.actual == c.sentinel, "validation before density mutation");
}

// Real DeviceBandSolver H application: no SCF, private Ritz access or new
// API. Rescaling the NC projectors (with compensating D) must leave H·ψ equal
// to the CPU full Hamiltonian of the unscaled potential.
TEST(DeviceBandSolver, ApplyHHostMatchesCpuHamiltonianUnderProjectorRescaling) {
    using namespace nc_gauge_test;
    for (bool nonzero_k : {false, true}) {
        const auto g = modes(nonzero_k);
        const auto c = wave(g);
        const auto original = potential(1, nonzero_k, 3);
        PWSetup ref;
        PWWorkspace ref_ws;
        prepare(ref, ref_ws, original, g, c);
        const auto expected = full_d_h(original, ref, c);
        AccReal nonlocal_norm = 0;
        for (std::size_t i = 0; i < c.size(); ++i)
            nonlocal_norm +=
                std::norm(expected[i] - g.ekin[i % g.count()] * c[i]);
        ASSERT_GT(nonlocal_norm, 1e-4);
        for (AccReal scale : {AccReal(1), AccReal(1e9), AccReal(1e-35)}) {
            SCOPED_TRACE(::testing::Message()
                         << "k=" << nonzero_k << " scale=" << scale);
            const auto d = potential(scale, nonzero_k, 3);
            PWSetup p;
            PWWorkspace p_ws;
            prepare(p, p_ws, d, g, c);
            dev::DeviceBandSolver solver(g.nx, g.ny, g.nz, 3);
            DeviceGrids grids(solver.stream());
            const auto bytes = std::size_t(p_ws.nr) * sizeof(AccReal);
            ASSERT_EQ(cudaMalloc(&grids.rho, bytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&grids.veff, bytes), cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(grids.rho, 0, bytes, grids.stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(grids.veff, 0, bytes, grids.stream),
                      cudaSuccess);
            solver.bind_grids(grids.rho, grids.veff);
            solver.build_kpoints(p.mesh, p.ions.positions, p.ions.vol_bohr,
                                 p_ws.wfc);
            solver.bind_kpoint(0);
            std::vector<C> actual(c.size());
            for (int b = 0; b < 3; ++b)
                solver.apply_h_host(c.data() + b * g.count(),
                                    actual.data() + b * g.count());
            for (std::size_t i = 0; i < c.size(); ++i) {
                const AccReal gate = 1e-8 + 1e-7 * std::abs(expected[i]);
                EXPECT_LE(std::abs(actual[i] - expected[i]), gate)
                    << "component " << i;
            }
        }
    }
}

TEST(DeviceBandSolver,
     BindKpointRestoresCoupledProjectorsAcrossUnequalSpheres) {
    using namespace nc_gauge_test;
    // Signed off-diagonal D within each angular channel (coupled KB).
    const auto d = potential(1., true);
    ASSERT_NE(d.d_ij.at(1), 0.);
    PWSetup gamma, shifted;
    PWWorkspace a, b;
    auto g = modes(false);
    const auto x = wave(g);
    prepare(gamma, a, d, g, x);
    const auto hx = full_d_h(d, gamma, x);
    auto k = modes(true);
    k.g.pop_back();
    k.h.pop_back();
    k.k.pop_back();
    k.l.pop_back();
    k.ekin.pop_back();
    const auto y = wave(k);
    prepare(shifted, b, d, k, y);
    const auto hy = full_d_h(d, shifted, y);
    auto& mesh = gamma.mesh;
    mesh.gv_k.push_back(k);
    mesh.kb_proj_k.push_back(shifted.mesh.kb_proj_k.front());
    mesh.atom_wfc_k.resize(2);

    Resources gpu;
    dev::DeviceBandSolver solver(g.nx, g.ny, g.nz, 3, gpu.stream);
    auto* veff = gpu.allocate<double>(a.nr);
    ATV_CUDA_CHECK(cudaMemsetAsync(veff, 0, a.nr * sizeof(double), gpu.stream));
    solver.bind_grids(gpu.allocate<double>(a.nr), veff);
    solver.build_kpoints(mesh, gamma.ions.positions, gamma.ions.vol_bohr, {});
    for (int ik : {1, 0, 1}) {
        SCOPED_TRACE(ik);
        solver.bind_kpoint(ik);
        const auto& expected = ik ? hy : hx;
        std::vector<C> actual(expected.size());
        solver.apply_h_host((ik ? y : x).data(), actual.data(), 3);
        for (std::size_t i = 0; i < actual.size(); ++i)
            EXPECT_NEAR(std::abs(actual[i] - expected[i]), 0., 1e-8) << i;
    }
}

namespace {
double* bind_cosine(dev::DeviceBandSolver& solver, Resources& gpu,
                    const host::GVectorList& g) {
    host::PWKMesh mesh;
    mesh.gv_k = {g};
    mesh.kb_proj_k.resize(1);
    mesh.atom_wfc_k.resize(1);
    const int nr = g.nx * g.ny * g.nz;
    auto* veff = gpu.allocate<double>(nr);
    std::vector<double> potential(nr);
    for (int j = 0; j < nr; ++j)
        potential[j] = 2 * std::cos(2 * M_PI * (j % g.nx) / g.nx);
    ATV_CUDA_CHECK(cudaMemcpyAsync(veff, potential.data(), nr * sizeof(double),
                                   cudaMemcpyHostToDevice, gpu.stream));
    solver.bind_grids(gpu.allocate<double>(nr), veff);
    solver.build_kpoints(mesh, {}, kVolume, {});
    solver.bind_kpoint(0);
    return veff;
}
} // namespace

TEST(DeviceBandSolver, ApplyHHostConvolvesDistinctBandsAcrossBatchBoundaries) {
    const auto g = nc_gauge_test::modes(true);
    Resources gpu;
    constexpr int bands = 7;
    dev::DeviceBandSolver solver(g.nx, g.ny, g.nz, bands, gpu.stream);
    bind_cosine(solver, gpu, g);
    using C = std::complex<AccReal>;
    std::vector<C> psi(bands * g.count()), actual(psi.size());
    for (int b = 0; b < bands; ++b)
        psi[b * g.count() + b] = C(b + 1, .5 - b);
    solver.apply_h_host(psi.data(), actual.data(), bands);
    // 2 cos(x) shifts a single Fourier mode to both adjacent modes.
    for (int b = 0; b < bands; ++b)
        for (int j = 0; j < g.count(); ++j) {
            const double factor = j == b ? g.ekin[j] : std::abs(j - b) == 1;
            const auto expected = factor * psi[b * g.count() + b];
            EXPECT_NEAR(std::abs(actual[b * g.count() + j] - expected), 0,
                        1e-12);
        }
    EXPECT_THROW(solver.apply_h_host(psi.data(), actual.data(), bands + 1),
                 std::invalid_argument);
}

TEST(DeviceBandSolver, SolveAppendsNormalizedCorrectionsBeyondSeedSpace) {
    auto g = nc_gauge_test::modes(false);
    std::fill(g.ekin.begin(), g.ekin.end(), 0.);
    Resources gpu;
    dev::DeviceBandSolver solver(g.nx, g.ny, g.nz, 1, gpu.stream);
    auto* veff = bind_cosine(solver, gpu, g);
    // The nine-mode open chain has eigenvalues 2 cos(jπ/10). Four
    // independent seeds cannot span the ground state.
    xt::xarray<AccReal> eigenvalues;
    solver.solve(eigenvalues, 10, kBandTolerance, false, 0);
    EXPECT_NEAR(eigenvalues[0], -2 * std::cos(M_PI / 10), 1e-10);

    // A uniform shift changes H but preserves the converged eigenvector.
    // A single warm sweep must recover the shifted root without corrections.
    solver.stash_ritz(0);
    std::vector<double> potential(g.nx * g.ny * g.nz);
    auto upload = [&] {
        ATV_CUDA_CHECK(cudaMemcpyAsync(veff, potential.data(),
                                       potential.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, gpu.stream));
    };
    for (std::size_t i = 0; i < potential.size(); ++i)
        potential[i] = 3 + 2 * std::cos(2 * M_PI * (i % g.nx) / g.nx);
    upload();
    solver.solve(eigenvalues, 1, kBandTolerance, true, 0);
    EXPECT_NEAR(eigenvalues[0], 3 - 2 * std::cos(M_PI / 10), 1e-10);

    // A vector already spanned by the seed pool must not introduce a
    // spurious zero below a positive spectrum.
    std::fill(potential.begin(), potential.end(), 3.);
    upload();
    solver.solve(eigenvalues, 1, kBandTolerance, false, 0);
    solver.stash_ritz(0);
    solver.solve(eigenvalues, 1, kBandTolerance, true, 0);
    EXPECT_NEAR(eigenvalues[0], 3., 1e-12);
}
