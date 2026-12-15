/// @file tests/cuda/planewave/internal/test_device_solver.cu
/// @brief Unit tests of `cuda::pw::internal::DeviceBandSolver`
///        (cuda/planewave/internal/device_solver.cuh): the constructor's
///        stream contract, `accumulate_final_density` against the legacy
///        `accumulate_density`, and `apply_h_host` against the CPU full
///        Hamiltonian under a rescaled NC projector gauge. No SCF.
#include "../../../cpu/planewave/nc_gauge_fixture.h"
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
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

TEST(DeviceBandSolver, FillFermiSharesChemicalPotentialAcrossSpinChannels) {
    Resources resources;
    auto* spectrum = resources.allocate<double>(4);
    auto* occupations = resources.allocate<double>(4);
    auto* state = resources.allocate<dev::FermiState>(1);
    const double levels[] = {-1000., -std::log(3.), std::log(3.), 1000.};
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, levels, sizeof(levels), cudaMemcpyHostToDevice, resources.stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), resources.stream));
    dev::DeviceBandSolver::fill_fermi(spectrum, occupations, state, 2, 2, 2, 1., resources.stream);
    dev::FermiState result{};
    double values[4];
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result), cudaMemcpyDeviceToHost, resources.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(values, occupations, sizeof(values), cudaMemcpyDeviceToHost, resources.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(resources.stream));
    EXPECT_EQ(result.failure, 0);
    EXPECT_NEAR(result.mu, 0., 1e-13);
    EXPECT_NEAR(result.charge, 2., 1e-13);
    EXPECT_NEAR(result.magnetization, 1.5, 1e-13);
    EXPECT_NEAR(values[1], .75, 1e-13);
    EXPECT_NEAR(values[2], .25, 1e-13);
    EXPECT_NEAR(result.band, -1000. - .5 * std::log(3.), 1e-12);
    EXPECT_NEAR(result.entropy_energy, 1.5 * std::log(.75) + .5 * std::log(.25), 1e-13);
}

TEST(DeviceBandSolver, FillFixedSpinUsesSeparatePrefixesAndZeroEntropy) {
    Resources gpu;
    const double levels[] = {-2., -1., .5, -3., -2., 1.};
    auto* spectrum = gpu.allocate<double>(6);
    auto* occupations = gpu.allocate<double>(6);
    auto* state = gpu.allocate<dev::FermiState>(1);
    ATV_CUDA_CHECK(cudaMemcpyAsync(spectrum, levels, sizeof(levels),
                                   cudaMemcpyHostToDevice, gpu.stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), gpu.stream));
    dev::DeviceBandSolver::fill_fixed_spin(spectrum, occupations, state, 3, 3, 1,
                                           gpu.stream);
    dev::FermiState result{};
    double values[6];
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(values, occupations, sizeof(values),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    EXPECT_EQ(result.failure, 0);
    EXPECT_EQ(result.charge, 4.);
    EXPECT_EQ(result.magnetization, 2.);
    EXPECT_EQ(result.band, -5.5);
    EXPECT_EQ(result.entropy_energy, 0.);
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(values[i], i < 4 ? 1. : 0.);
}

TEST(DeviceBandSolver, FillFixedSpinRejectsOversizedMinorityPrefix) {
    EXPECT_THROW(dev::DeviceBandSolver::fill_fixed_spin(nullptr, nullptr, nullptr,
                                                        3, 3, 4, nullptr),
                 std::invalid_argument);
}

TEST(DeviceBandSolver, FillFermiLatchesNonfiniteSpectrum) {
    Resources resources;
    auto* level = resources.allocate<double>(1);
    auto* occupation = resources.allocate<double>(1);
    auto* state = resources.allocate<dev::FermiState>(1);
    ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(*state), resources.stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(level, 255, sizeof(double), resources.stream));
    dev::DeviceBandSolver::fill_fermi(level, occupation, state, 1, 1, 1, .01, resources.stream);
    ATV_CUDA_CHECK(cudaMemsetAsync(level, 0, sizeof(double), resources.stream));
    dev::DeviceBandSolver::fill_fermi(level, occupation, state, 1, 1, 1, .01, resources.stream);
    dev::FermiState result{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, state, sizeof(result), cudaMemcpyDeviceToHost, resources.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(resources.stream));
    EXPECT_NE(result.failure, 0);
    EXPECT_NEAR(result.charge, 1., 1e-13);
}

constexpr int kN = 4, kNr = 64;
constexpr double kVolume = 120, kTiny = 5e-15;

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
        solver.solve(eigenvalues, 20);
        require(eigenvalues.size() == 2, "free-electron two-band shape");
    }

    /// Density of occupations `f` through `accumulate_final_density`
    /// (`exact`) or the legacy `accumulate_density`, from a zeroed grid.
    std::vector<double> capture(bool exact, const std::array<double, 2>& f) {
        ATV_CUDA_CHECK(
            cudaMemsetAsync(rho, 0, kNr * sizeof(double), gpu.stream));
        if (exact)
            solver.accumulate_final_density(1., kVolume, f);
        else
            solver.accumulate_density(1., kVolume, f.data(), 2);
        ATV_CUDA_CHECK(cudaMemcpyAsync(actual.data(), rho, kNr * sizeof(double),
                                       cudaMemcpyDeviceToHost, gpu.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
        return actual;
    }
};

TEST(DeviceBandSolver, LoadRitzRejectsUnsavedSpinAndRebuiltBasis) {
    FinalDensityCase fixture;
    auto& solver = fixture.solver;
    solver.ensure_ritz_cache(2);
    solver.stash_ritz(0);
    EXPECT_THROW(solver.load_ritz(0, 1), std::logic_error);
    EXPECT_NO_THROW(solver.load_ritz(0, 0));
    solver.build_kpoints(fixture.mesh, {}, kVolume, {});
    solver.ensure_ritz_cache(2);
    EXPECT_THROW(solver.load_ritz(0, 0), std::logic_error);
}

TEST(DeviceBandSolver, EnqueueFinalBandsCertifiesFreeElectronSpectrum) {
    FinalDensityCase fixture;
    auto& gpu = fixture.gpu;
    auto* spectrum = gpu.allocate<double>(2);
    auto* status = gpu.allocate<dev::FinalBandStatus>(1);
    fixture.solver.enqueue_final_bands(
        {3, 2, gpu.allocate<cuDoubleComplex>(6), gpu.allocate<cuDoubleComplex>(6),
         gpu.allocate<double>(4), {}}, spectrum, status);
    dev::FinalBandStatus result{};
    double levels[2];
    ATV_CUDA_CHECK(cudaMemcpyAsync(&result, status, sizeof(result),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(levels, spectrum, sizeof(levels),
                                   cudaMemcpyDeviceToHost, gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    ASSERT_TRUE(result.complete);
    EXPECT_NEAR(levels[0], 0., 1e-12);
    EXPECT_NEAR(levels[1], 2 * M_PI * M_PI / 25, 1e-12);
    EXPECT_LT(result.max_residual_ha, 1e-12);
    EXPECT_LT(result.max_normalization_error, 1e-12);
}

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

static void compare_fourier_bands(int count, int extent, double amplitude, int bands = 1,
                                  int harmonic = 1) {
    host::PWKMesh mesh;
    mesh.gv_k.resize(1);
    mesh.kb_proj_k.resize(1);
    mesh.atom_wfc_k.resize(1);
    auto& modes = mesh.gv_k.front();
    modes.nx = extent;
    modes.ny = modes.nz = 1;
    for (int mode = 0; mode < count; ++mode) {
        modes.h.push_back(mode);
        modes.k.push_back(0);
        modes.l.push_back(0);
        modes.g.push_back({double(mode), 0, 0});
        modes.ekin.push_back(.5 * mode * mode);
    }
    host::PWWorkspace workspace;
    workspace.n_g = count;
    workspace.nr = workspace.fft_nx = extent;
    workspace.fft_ny = workspace.fft_nz = 1;
    workspace.omega = 2 * M_PI;
    workspace.gvec = &modes;
    workspace.fft = std::make_unique<host::FFTPlan3D>(extent, 1, 1);
    workspace.V_eff_r.resize({static_cast<std::size_t>(extent)});
    for (int point = 0; point < extent; ++point) {
        const double angle = 2 * M_PI * harmonic * point / extent;
        workspace.V_eff_r[point] =
            amplitude * (.3 * std::cos(angle) + .4 * std::sin(angle));
    }
    host::DavidsonSolver reference(bands, 1e-10, 40);
    reference.prepare(workspace);
    reference.step(workspace);
    Resources gpu;
    dev::DeviceBandSolver solver(extent, 1, 1, bands, gpu.stream, 1e-10);
    auto* potential = gpu.allocate<double>(extent);
    ATV_CUDA_CHECK(cudaMemcpyAsync(potential, workspace.V_eff_r.data(),
                                   extent * sizeof(double), cudaMemcpyHostToDevice,
                                   gpu.stream));
    solver.bind_grids(gpu.allocate<double>(extent), potential);
    solver.build_kpoints(mesh, {}, workspace.omega, {});
    solver.bind_kpoint(0);
    std::vector<double> norms(2 * bands);
    dev::FinalBandDestination output{count, bands, gpu.allocate<cuDoubleComplex>(count * bands),
                                     gpu.allocate<cuDoubleComplex>(count * bands),
                                     gpu.allocate<double>(2 * bands), norms};
    xt::xarray<AccReal> spectrum;
    ASSERT_FALSE(solver.solve_final_bands(spectrum, output, 1).complete);
    const auto result = solver.solve_final_bands(spectrum, output, 40);
    ASSERT_TRUE(result.complete);
    for (int band = 0; band < bands; ++band)
        EXPECT_NEAR(spectrum[band], workspace.eigenvalues[band], 1e-10);
    EXPECT_LT(result.max_residual_ha, 1e-10);
    EXPECT_LT(result.max_normalization_error, 1e-12);
}

TEST(DeviceBandSolver, SolveFinalBandsMatchesCpuThroughLastFourierDirection) {
    compare_fourier_bands(5, 16, 1);
}

TEST(DeviceBandSolver, SolveFinalBandsMatchesCpuAfterRitzRestart) {
    compare_fourier_bands(24, 64, 6);
}

TEST(DeviceBandSolver, SolveFinalBandsMatchesCpuForBatchedExpansion) {
    compare_fourier_bands(32, 64, 6, 3);
    // Couple the seven low modes directly to modes outside the 28-column
    // initial basis so a single projection cannot certify the solution.
    compare_fourier_bands(64, 128, 3, 7, 29);
}

TEST(DeviceBandSolver, SolveFinalBandsMatchesCpuAcrossResidualBlockBoundary) {
    // Couple each seed to a tail beyond the first 256 G rows. Omitting
    // the second traversal would incorrectly accept the initial spectrum.
    compare_fourier_bands(271, 1024, 3, 5, 257);
}

TEST(DeviceBandSolver, SolveFinalBandsMatchesCpuAcrossJacobiGroups) {
    // Forty seed columns require more than one group of 16 warp pairs.
    // Coupling to higher modes also takes the active width above 48.
    compare_fourier_bands(80, 256, 3, 10, 41);
}

TEST(DeviceBandSolver, SolveFinalBandsPreservesDegenerateCpuProjector) {
    constexpr int count = 10, extent = 32, bands = 2;
    host::PWKMesh mesh;
    mesh.gv_k.resize(1);
    mesh.kb_proj_k.resize(1);
    mesh.atom_wfc_k.resize(1);
    auto& modes = mesh.gv_k.front();
    modes.nx = extent;
    modes.ny = modes.nz = 1;
    for (int index = 0; index < count; ++index) {
        const int mode = (index / 2 + 1) * (index % 2 ? -1 : 1);
        modes.h.push_back(mode);
        modes.k.push_back(0);
        modes.l.push_back(0);
        modes.g.push_back({double(mode), 0, 0});
        modes.ekin.push_back(.5 * mode * mode);
    }
    host::PWWorkspace workspace;
    workspace.n_g = count;
    workspace.nr = workspace.fft_nx = extent;
    workspace.fft_ny = workspace.fft_nz = 1;
    workspace.omega = 2 * M_PI;
    workspace.gvec = &modes;
    workspace.fft = std::make_unique<host::FFTPlan3D>(extent, 1, 1);
    workspace.V_eff_r.resize({extent});
    workspace.V_eff_r.fill(0);
    host::DavidsonSolver reference(bands, 1e-10, 10);
    reference.prepare(workspace);
    reference.step(workspace);
    Resources gpu;
    dev::DeviceBandSolver solver(extent, 1, 1, bands, gpu.stream);
    auto* potential = gpu.allocate<double>(extent);
    ATV_CUDA_CHECK(cudaMemsetAsync(potential, 0, extent * sizeof(double), gpu.stream));
    solver.bind_grids(gpu.allocate<double>(extent), potential);
    solver.build_kpoints(mesh, {}, workspace.omega, {});
    solver.bind_kpoint(0);
    std::array<double, 2 * bands> norms{};
    dev::FinalBandDestination output{
        count, bands, gpu.allocate<cuDoubleComplex>(count * bands),
        gpu.allocate<cuDoubleComplex>(count * bands), gpu.allocate<double>(2 * bands), norms};
    xt::xarray<AccReal> spectrum;
    ASSERT_TRUE(solver.solve_final_bands(spectrum, output, 10).complete);
    std::array<std::complex<double>, count * bands> coefficients{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(coefficients.data(), output.coefficients,
                                   sizeof(coefficients), cudaMemcpyDeviceToHost,
                                   gpu.stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(gpu.stream));
    for (int band = 0; band < bands; ++band)
        EXPECT_NEAR(spectrum[band], workspace.eigenvalues[band], 1e-12);
    for (int row = 0; row < count; ++row) {
        for (int col = 0; col < count; ++col) {
            std::complex<double> difference{};
            for (int band = 0; band < bands; ++band) {
                difference += coefficients[band * count + row]
                              * std::conj(coefficients[band * count + col]);
                difference -= workspace.wfc(band, row)
                              * std::conj(workspace.wfc(band, col));
            }
            EXPECT_LT(std::abs(difference), 1e-12);
        }
    }
}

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
            std::array<double, 2>{.3,
                                  std::numeric_limits<double>::quiet_NaN()});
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
        const auto original = potential(1, nonzero_k);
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
            const auto d = potential(scale, nonzero_k);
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
