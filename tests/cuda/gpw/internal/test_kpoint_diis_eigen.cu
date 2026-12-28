/// @file tests/cuda/gpw/internal/test_kpoint_diis_eigen.cu
/// @brief Unit tests of `cuda::gpw::internal::KpointDiisEigenDevice`
///        (cuda/gpw/internal/kpoint_diis_eigen.cuh): multi-k DIIS residual,
///        eigen / density, the shared DIIS advance, and the device-resident H
///        path (`ingest_H_k_device_rm` + `residual_from_device`) vs host
///        oracles (no full SCF).
/// Host oracles: `k_diis_error`, `diagonalize_k`, closed-shell density.

#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/cpu/gpw/internal/kpoints.h"
#include "atomiverse/cpu/gpw/internal/multigrid.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cuda/gpw/internal/kpoint_diis_eigen.cuh"
#include "atomiverse/cuda/gpw/internal/kpoint_integrate.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>
#include <xtensor/containers/xtensor.hpp>

using ATV::cpu::gpw::GaussianBasis;
using ATV::cpu::gpw::GridBasisFunction;
using ATV::cpu::gpw::GthPotential;
using ATV::cpu::gpw::make_multigrid;
using ATV::cpu::gpw::MultiGrid;
using ATV::cpu::gpw::UniformGrid;
using ATV::cpu::gpw::internal::build_kpoint_basis_grid;
using ATV::cpu::gpw::internal::CplxMatrix;
using ATV::cpu::gpw::internal::diagonalize_k;
using ATV::cpu::gpw::internal::k_diis_error;
using ATV::cpu::gpw::internal::KOrth;
using ATV::cpu::gpw::internal::KPoint;
using ATV::cpu::gpw::internal::KpointBasisGrid;
using ATV::cuda::gpw::internal::KpointBasisDevice;
using ATV::cuda::gpw::internal::KpointDiisEigenDevice;
using ATV::cuda::gpw::internal::KpointIntegrateDevice;
using Cplx = std::complex<double>;

namespace ATV::cuda::gpw::internal {
struct KpointDiisProbe {
    /// Largest |e| over k of the commutator residuals of row-major host H_k.
    static double residual(KpointDiisEigenDevice& diis,
                           const std::vector<const Cplx*>& H) {
        for (int ik = 0; ik < diis.nk_; ++ik)
            diis.host_rm_to_dev_cm_(H[ik], diis.d_H_[ik], diis.n_, diis.n_);
        const double* d_peak = diis.residual_from_device();
        double peak = 0;
        check(cudaMemcpyAsync(&peak, d_peak, sizeof(peak),
                              cudaMemcpyDeviceToHost, diis.stream_));
        check(cudaStreamSynchronize(diis.stream_));
        return peak;
    }
    /// Commutator residual of the last `residual`, m_k×m_k row-major.
    static std::vector<Cplx> error(const KpointDiisEigenDevice& diis, int ik) {
        const int m = diis.m_k(ik);
        std::vector<Cplx> e(static_cast<std::size_t>(m) * m);
        diis.dev_cm_to_host_rm_(diis.d_err_[ik], e.data(), m, m);
        return e;
    }
    /// Levels of the last `advance`.
    static std::vector<double> levels(const KpointDiisEigenDevice& diis,
                                      int ik) {
        std::vector<double> result(diis.m_k(ik));
        check(cudaMemcpyAsync(result.data(), diis.d_eig_[ik],
                              result.size() * sizeof(double),
                              cudaMemcpyDeviceToHost, diis.stream_));
        check(cudaStreamSynchronize(diis.stream_));
        return result;
    }
    /// Orbitals of the last `advance`, n×m_k row-major.
    static CplxMatrix orbitals(const KpointDiisEigenDevice& diis, int ik) {
        CplxMatrix C = xt::zeros<Cplx>({diis.n_, diis.m_k(ik)});
        diis.dev_cm_to_host_rm_(diis.d_C_[ik], C.data(), diis.n_, diis.m_k(ik));
        return C;
    }

  private:
    static void check(cudaError_t error) {
        if (error != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(error));
    }
};
} // namespace ATV::cuda::gpw::internal

using Probe = ATV::cuda::gpw::internal::KpointDiisProbe;

namespace {

/// Small Hermitian complex S (SPD) and H for n=2, one k.
void make_toy(CplxMatrix& S, CplxMatrix& H, CplxMatrix& P, int& n_occ) {
    const int n = 2;
    n_occ = 1;
    S = xt::zeros<Cplx>({n, n});
    H = xt::zeros<Cplx>({n, n});
    S(0, 0) = 1.0;
    S(1, 1) = 1.0;
    S(0, 1) = Cplx(0.12, 0.03);
    S(1, 0) = std::conj(S(0, 1));
    H(0, 0) = -0.8;
    H(1, 1) = -0.3;
    H(0, 1) = Cplx(-0.10, 0.05);
    H(1, 0) = std::conj(H(0, 1));
    KOrth orth(S, 1e-10);
    auto [eps, C] = diagonalize_k(H, orth);
    (void)eps;
    P = xt::zeros<Cplx>({n, n});
    for (int o = 0; o < n_occ; ++o)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                P(i, j) += 2.0 * C(i, o) * std::conj(C(j, o));
}

double max_abs_cplx(const Cplx* a, const Cplx* b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i)
        m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

void check_cuda(cudaError_t e, const char* what) {
    ASSERT_EQ(e, cudaSuccess) << what << ": " << cudaGetErrorString(e);
}

std::vector<ATV::cpu::gpw::internal::GpwAtom> h2_atoms() {
    const auto basis = GaussianBasis(molrs::Element::H, "DZV-GTH-PADE");
    const auto pot = GthPotential(molrs::Element::H, "GTH-PADE-q1");
    const double rA[3] = {5.5, 6.0, 6.0};
    const double rB[3] = {6.5, 6.0, 6.0};
    return {ATV::cpu::gpw::internal::GpwAtom(rA, basis, pot, 1),
            ATV::cpu::gpw::internal::GpwAtom(rB, basis, pot, 1)};
}

std::vector<GridBasisFunction> flatten_basis_local(
    const std::vector<ATV::cpu::gpw::internal::GpwAtom>& atoms) {
    std::vector<GridBasisFunction> basis;
    for (const auto& a : atoms)
        for (const auto& bf : a.basis)
            basis.push_back(bf);
    return basis;
}

// density_from_fixed_k is private to gpw_solver; rebuild closed-shell P here.
CplxMatrix density_closed(const CplxMatrix& C, int n_occ, int nb) {
    CplxMatrix P = xt::zeros<Cplx>({nb, nb});
    const int m = static_cast<int>(C.shape(1));
    const int nfill = std::min(m, n_occ);
    for (int o = 0; o < nfill; ++o) {
        for (int i = 0; i < nb; ++i) {
            const Cplx ci = 2.0 * C(i, o);
            for (int j = 0; j < nb; ++j)
                P(i, j) += ci * std::conj(C(j, o));
        }
    }
    return P;
}

} // namespace

TEST(KpointDiisEigenDevice, ResidualFromDeviceMatchesHostKDiisError) {
    CplxMatrix S, H, P;
    int n_occ = 0;
    make_toy(S, H, P, n_occ);
    const int n = 2;
    KOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));
    ASSERT_EQ(m, n);

    const CplxMatrix e_host = k_diis_error(H, P, S, orth.X);

    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    KpointDiisEigenDevice dev;
    const std::vector<double> w = {1.0};
    dev.build(stream, /*nk=*/1, n, m, /*max_vectors=*/4, n_occ, 2.0, w);
    dev.upload_SX_k(0, S.data(), orth.X.data(), m);
    dev.upload_P_k(0, P.data());

    Probe::residual(dev, {H.data()});
    const std::vector<Cplx> e_dev = Probe::error(dev, 0);

    const double d = max_abs_cplx(e_host.data(), e_dev.data(), m * m);
    EXPECT_LE(d, 1e-10) << "max|e_dev-e_host|=" << d;

    cudaStreamDestroy(stream);
}

TEST(KpointDiisEigenDevice, AdvanceMatchesHostDiagonalizeKAndDensity) {
    CplxMatrix S, H, P0;
    int n_occ = 0;
    make_toy(S, H, P0, n_occ);
    const int n = 2;
    KOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));

    auto [eig_h, C_h] = diagonalize_k(H, orth);
    CplxMatrix P_h = xt::zeros<Cplx>({n, n});
    for (int o = 0; o < n_occ; ++o)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                P_h(i, j) += 2.0 * C_h(i, o) * std::conj(C_h(j, o));

    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    KpointDiisEigenDevice dev;
    const std::vector<double> w = {1.0};
    // max_vectors=0: eigen only, no DIIS history.
    dev.build(stream, 1, n, m, /*max_vectors=*/0, n_occ, 2.0, w);
    dev.upload_SX_k(0, S.data(), orth.X.data(), m);
    dev.upload_P_k(0, P0.data());

    Probe::residual(dev, {H.data()});
    dev.advance();
    const std::vector<double> eig_d = Probe::levels(dev, 0);

    double de = 0.0;
    for (int i = 0; i < m; ++i)
        de = std::max(de, std::abs(eig_d[static_cast<size_t>(i)]
                                   - eig_h[static_cast<size_t>(i)]));
    EXPECT_LE(de, 1e-9) << "max|eig_dev-eig_host|=" << de;

    // Density is U(1) phase-invariant — compare P, not C.
    CplxMatrix P_d = xt::zeros<Cplx>({n, n});
    dev.download_P_k(0, P_d.data());
    const double dp = max_abs_cplx(P_h.data(), P_d.data(), n * n);
    EXPECT_LE(dp, 1e-9) << "max|P_dev-P_host|=" << dp;

    cudaStreamDestroy(stream);
}

TEST(KpointDiisEigenDevice, AdvanceResolvesOddRankHermitianChain) {
    constexpr int n = 257;
    CplxMatrix identity = xt::zeros<Cplx>({n, n});
    for (int i = 0; i < n; ++i)
        identity(i, i) = 1.;
    CplxMatrix h = xt::zeros<Cplx>({n, n});
    for (int i = 1; i < n; ++i) {
        h(i, i - 1) = {0.3, 0.4};
        h(i - 1, i) = std::conj(h(i, i - 1));
    }
    KOrth orth(identity, 1e-10);
    const auto [ref, coeff] = diagonalize_k(h, orth);
    KpointDiisEigenDevice dev;
    dev.build(nullptr, 1, n, n, 0, 1, 2., {1.});
    dev.upload_SX_k(0, identity.data(), orth.X.data(), n);
    dev.upload_P_k(0, identity.data());
    Probe::residual(dev, {h.data()});
    dev.advance();
    const std::vector<double> levels = Probe::levels(dev, 0);
    const CplxMatrix c = Probe::orbitals(dev, 0);
    for (int j = 0; j < n; ++j) {
        ASSERT_NEAR(levels[j], ref[j], 1e-12);
        Cplx overlap{};
        for (int i = 0; i < n; ++i)
            overlap += std::conj(coeff(i, j)) * c(i, j);
        ASSERT_NEAR(std::abs(overlap), 1., 1e-12);
    }
}

TEST(KpointDiisEigenDevice, AdvanceGivesHostDensityOnWarmUpStepForTwoK) {
    // Smoke: two identical k weights, residual+advance does not throw and
    // updates P (history depth 4, two steps).
    CplxMatrix S, H, P;
    int n_occ = 0;
    make_toy(S, H, P, n_occ);
    const int n = 2;
    KOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));

    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    KpointDiisEigenDevice dev;
    const std::vector<double> w = {0.5, 0.5};
    dev.build(stream, /*nk=*/2, n, m, /*max_vectors=*/4, n_occ, 2.0, w);
    for (int ik = 0; ik < 2; ++ik) {
        dev.upload_SX_k(ik, S.data(), orth.X.data(), m);
        dev.upload_P_k(ik, P.data());
    }
    std::vector<const Cplx*> Hs = {H.data(), H.data()};
    const double e0 = Probe::residual(dev, Hs);
    EXPECT_GE(e0, 0.0);
    dev.advance();
    CplxMatrix P1 = xt::zeros<Cplx>({n, n});
    dev.download_P_k(0, P1.data());
    // Fresh density from the same H should match host diagonalize density.
    auto [eps, C] = diagonalize_k(H, orth);
    (void)eps;
    CplxMatrix P_ref = xt::zeros<Cplx>({n, n});
    for (int o = 0; o < n_occ; ++o)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                P_ref(i, j) += 2.0 * C(i, o) * std::conj(C(j, o));
    // First advance with mh=1 is warm-up (no extrap) → pure eigen of H.
    const double dp = max_abs_cplx(P_ref.data(), P1.data(), n * n);
    EXPECT_LE(dp, 1e-9) << "warm-up density max|dP|=" << dp;

    cudaStreamDestroy(stream);
}

TEST(KpointDiisEigenDevice, AdvanceMinimizesSquaredResidualsForSignedWeights) {
    const CplxMatrix identity = {{1.0, 0.0}, {0.0, 1.0}};
    const CplxMatrix seed = {{1.0, 0.0}, {0.0, 0.0}};
    const CplxMatrix diagonal = {{-1.0, 0.0}, {0.0, 1.0}};
    const CplxMatrix coupled = {{-1.0, 1.0}, {1.0, 1.0}};
    KpointDiisEigenDevice diis;
    diis.build(nullptr, 2, 2, 2, 2, 1, 1.0, {-0.5, 1.5});
    for (int k = 0; k < 2; ++k) {
        diis.upload_SX_k(k, identity.data(), identity.data(), 2);
        diis.upload_P_k(k, seed.data());
    }
    Probe::residual(diis, {coupled.data(), diagonal.data()});
    diis.advance();
    for (int k = 0; k < 2; ++k)
        diis.upload_P_k(k, seed.data());
    Probe::residual(diis, {diagonal.data(), coupled.data()});
    diis.advance();

    // The residuals have disjoint support at the two points. The optimal
    // history coefficients are 3/4 and 1/4. Check the occupied projectors
    // of the resulting Hamiltonians [-1, t; t, 1] analytically.
    for (int k = 0; k < 2; ++k) {
        const double t = k == 0 ? 0.75 : 0.25;
        const double scale = 0.5 / std::sqrt(1.0 + t * t);
        const CplxMatrix expected = {{0.5 + scale, -t * scale},
                                     {-t * scale, 0.5 - scale}};
        CplxMatrix actual = xt::zeros<Cplx>({2, 2});
        diis.download_P_k(k, actual.data());
        EXPECT_LE(max_abs_cplx(actual.data(), expected.data(), 4), 1e-10);
    }
}

TEST(KpointDiisEigenDevice, AdvanceKeepsLatestHamiltonianForSmallPivot) {
    const CplxMatrix identity = {{1.0, 0.0}, {0.0, 1.0}};
    const CplxMatrix seed = {{1.0, 0.0}, {0.0, 0.0}};
    const CplxMatrix first = {{1.0, 0.0}, {0.0, -1.0}};
    const CplxMatrix latest = {{-1.0, 1e-8}, {1e-8, 1.0}};
    KpointDiisEigenDevice diis;
    diis.build(nullptr, 2, 2, 2, 2, 1, 1.0, {1.0, 0.0});
    for (int k = 0; k < 2; ++k) {
        diis.upload_SX_k(k, identity.data(), identity.data(), 2);
        diis.upload_P_k(k, seed.data());
    }
    Probe::residual(diis, {first.data(), first.data()});
    diis.advance();
    for (int k = 0; k < 2; ++k)
        diis.upload_P_k(k, seed.data());
    // The second pivot is 2e-16. Extrapolating would select the first
    // Hamiltonian (zero residual), reversing the occupied orbital.
    Probe::residual(diis, {latest.data(), first.data()});
    diis.advance();
    CplxMatrix actual = xt::zeros<Cplx>({2, 2});
    diis.download_P_k(0, actual.data());
    EXPECT_NEAR(actual(0, 0).real(), 1.0, 1e-14);
    EXPECT_NEAR(actual(0, 1).real(), -5e-9, 1e-14);
}

TEST(KpointDiisEigenDevice, ResidualFromDeviceTakesLargestErrorOverK) {
    // cuda-gpw-kpoint-h-residency: device RM H → ingest → residual_from_device
    // must match the CPU commutator (no full H D2H required in product).
    CplxMatrix S, H, P;
    int n_occ = 0;
    make_toy(S, H, P, n_occ);
    const int n = 2;
    KOrth orth(S, 1e-10);
    const int m = static_cast<int>(orth.X.shape(1));

    // Slightly different second-k H so multi-k residual is non-degenerate.
    CplxMatrix H2 = H;
    H2(0, 0) = -0.75;
    H2(1, 1) = -0.35;
    H2(0, 1) = Cplx(-0.08, 0.04);
    H2(1, 0) = std::conj(H2(0, 1));

    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    double err_host = 0;
    for (const auto* h : {&H, &H2})
        for (const Cplx& e : k_diis_error(*h, P, S, orth.X))
            err_host = std::max(err_host, std::abs(e));

    const std::vector<double> w = {0.4, 0.6};
    KpointDiisEigenDevice dev_path;
    dev_path.build(stream, /*nk=*/2, n, m, /*max_vectors=*/4, n_occ, 2.0, w);
    for (int ik = 0; ik < 2; ++ik) {
        dev_path.upload_SX_k(ik, S.data(), orth.X.data(), m);
        dev_path.upload_P_k(ik, P.data());
    }
    // Upload row-major H to device and ingest (simulate assemble_H d_H).
    Cplx* d_Hrm[2] = {nullptr, nullptr};
    const size_t bytes = static_cast<size_t>(n * n) * sizeof(Cplx);
    for (int ik = 0; ik < 2; ++ik) {
        ASSERT_EQ(cudaMalloc(&d_Hrm[ik], bytes), cudaSuccess);
        const Cplx* src = (ik == 0) ? H.data() : H2.data();
        ASSERT_EQ(cudaMemcpyAsync(d_Hrm[ik], src, bytes, cudaMemcpyHostToDevice,
                                  stream),
                  cudaSuccess);
        dev_path.ingest_H_k_device_rm(ik, d_Hrm[ik]);
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    double err_dev;
    ASSERT_EQ(cudaSuccess,
              cudaMemcpyAsync(&err_dev, dev_path.residual_from_device(),
                              sizeof(double), cudaMemcpyDeviceToHost, stream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));

    EXPECT_NEAR(err_dev, err_host, 1e-12)
        << "residual_from_device vs CPU commutator |derr|="
        << std::abs(err_dev - err_host);

    for (int ik = 0; ik < 2; ++ik)
        cudaFree(d_Hrm[ik]);
    cudaStreamDestroy(stream);
}

// `ingest_H_k_device_rm` takes `KpointIntegrateDevice::d_H()` as is (same
// row-major layout): device residual after assemble → ingest equals the host
// residual of the downloaded H (cuda-gpw-kpoint-h-residency).
TEST(KpointDiisEigenDevice, IngestHKDeviceRmAcceptsKpointIntegrateLayout) {
    auto atoms = h2_atoms();
    const auto basis = flatten_basis_local(atoms);
    const int nb = static_cast<int>(basis.size());
    ASSERT_GE(nb, 2);

    const double cell[3] = {12.0, 12.0, 12.0};
    const MultiGrid mg = make_multigrid(cell, /*cutoff_ry=*/80.0, /*nlev=*/1);
    ASSERT_FALSE(mg.levels.empty());
    const UniformGrid& grid = mg.levels[0];
    const long npts = grid.npts();
    ASSERT_GT(npts, 0);

    std::vector<KPoint> kpts(2);
    kpts[0].frac[0] = 0.25;
    kpts[0].frac[1] = 0.0;
    kpts[0].frac[2] = 0.0;
    kpts[0].weight = 0.5;
    kpts[1].frac[0] = -0.25;
    kpts[1].frac[1] = 0.0;
    kpts[1].frac[2] = 0.0;
    kpts[1].weight = 0.5;
    const int nk = 2;

    const KpointBasisGrid kbg =
        build_kpoint_basis_grid(grid, basis, kpts, /*eps=*/1e-8);
    ASSERT_EQ(kbg.nb, nb);
    ASSERT_EQ(kbg.npts, npts);

    // Synthetic V_eff and H0 (geometry-fixed).
    std::vector<double> V(static_cast<std::size_t>(npts));
    for (long g = 0; g < npts; ++g) {
        const double t = static_cast<double>(g) / static_cast<double>(npts);
        V[static_cast<std::size_t>(g)] =
            0.1 + 0.05 * std::sin(6.283185307179586 * t);
    }

    std::vector<CplxMatrix> H0(static_cast<std::size_t>(nk));
    std::vector<CplxMatrix> S(static_cast<std::size_t>(nk));
    std::vector<CplxMatrix> P(static_cast<std::size_t>(nk));
    std::vector<KOrth> orth;
    orth.reserve(static_cast<std::size_t>(nk));
    int max_m = 0;
    for (int ik = 0; ik < nk; ++ik) {
        H0[static_cast<std::size_t>(ik)] = xt::zeros<Cplx>({nb, nb});
        S[static_cast<std::size_t>(ik)] = xt::zeros<Cplx>({nb, nb});
        for (int i = 0; i < nb; ++i) {
            H0[static_cast<std::size_t>(ik)](i, i) =
                -0.5 - 0.02 * static_cast<double>(i)
                - 0.01 * static_cast<double>(ik);
            S[static_cast<std::size_t>(ik)](i, i) = 1.0;
            if (i + 1 < nb) {
                const Cplx off(0.05 + 0.01 * ik, 0.02 * (1 - 2 * ik));
                H0[static_cast<std::size_t>(ik)](i, i + 1) = off;
                H0[static_cast<std::size_t>(ik)](i + 1, i) = std::conj(off);
                S[static_cast<std::size_t>(ik)](i, i + 1) = Cplx(0.08, 0.01);
                S[static_cast<std::size_t>(ik)](i + 1, i) =
                    std::conj(S[static_cast<std::size_t>(ik)](i, i + 1));
            }
        }
        orth.emplace_back(S[static_cast<std::size_t>(ik)], 1e-10);
        max_m = std::max(max_m, static_cast<int>(orth.back().X.shape(1)));
        auto [eps0, C0] =
            diagonalize_k(H0[static_cast<std::size_t>(ik)], orth.back());
        (void)eps0;
        P[static_cast<std::size_t>(ik)] = density_closed(C0, /*n_occ=*/1, nb);
    }

    cudaStream_t stream;
    check_cuda(cudaStreamCreate(&stream), "streamCreate");
    double* d_V = nullptr;
    check_cuda(cudaMalloc(&d_V, static_cast<size_t>(npts) * sizeof(double)),
               "malloc d_V");
    check_cuda(cudaMemcpyAsync(d_V, V.data(),
                               static_cast<size_t>(npts) * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "H2D V");

    const KpointBasisDevice device_basis(stream, kbg);
    KpointIntegrateDevice kint;
    kint.build(device_basis);
    for (int ik = 0; ik < nk; ++ik) {
        kint.upload_H0(ik, H0[static_cast<std::size_t>(ik)].data());
    }

    std::vector<double> weights = {0.5, 0.5};
    KpointDiisEigenDevice kdiis_dev;
    kdiis_dev.build(stream, nk, nb, max_m, /*max_vectors=*/4, /*n_occ=*/1,
                    /*occ_factor=*/2.0, weights);
    for (int ik = 0; ik < nk; ++ik) {
        const int mk =
            static_cast<int>(orth[static_cast<std::size_t>(ik)].X.shape(1));
        kdiis_dev.upload_SX_k(ik, S[static_cast<std::size_t>(ik)].data(),
                              orth[static_cast<std::size_t>(ik)].X.data(), mk);
        kdiis_dev.upload_P_k(ik, P[static_cast<std::size_t>(ik)].data());
    }

    double err_host = 0;
    for (int ik = 0; ik < nk; ++ik) {
        kint.integrate(d_V, kbg.weight, ik);
        kint.assemble_H(ik);
        // Device-resident path (product mid-SCF).
        kdiis_dev.ingest_H_k_device_rm(ik, kint.d_H());
        // Oracle: the CPU commutator of the downloaded H.
        const auto k = static_cast<std::size_t>(ik);
        CplxMatrix H_host = xt::zeros<Cplx>({nb, nb});
        check_cuda(cudaMemcpyAsync(H_host.data(), kint.d_H(),
                                   H_host.size() * sizeof(Cplx),
                                   cudaMemcpyDeviceToHost, stream),
                   "D2H H");
        check_cuda(cudaStreamSynchronize(stream), "sync H");
        for (const Cplx& e : k_diis_error(H_host, P[k], S[k], orth[k].X))
            err_host = std::max(err_host, std::abs(e));
    }
    check_cuda(cudaStreamSynchronize(stream), "sync assemble/ingest");

    double err_dev;
    ASSERT_EQ(cudaSuccess,
              cudaMemcpyAsync(&err_dev, kdiis_dev.residual_from_device(),
                              sizeof(double), cudaMemcpyDeviceToHost, stream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    EXPECT_NEAR(err_dev, err_host, 1e-10)
        << "device residual vs CPU commutator |d|="
        << std::abs(err_dev - err_host);
    EXPECT_GT(err_host, 0.0); // sanity: synthetic H not already converged

    cudaFree(d_V);
    cudaStreamDestroy(stream);
}
