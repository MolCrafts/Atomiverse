/// @file cuda/planewave/internal/device_solver.cu
/// @brief Device-resident plane-wave band solver (block Davidson).
///
/// Shares the CPU independent seed pool and preconditioner. Restricted
/// smeared SCF also retains per-k Ritz vectors and tightens the residual
/// target as the density settles. The per-G hot loops run as CUDA kernels;
/// subspace algebra runs as cuBLAS ZGEMM/ZGEMV on column-major matrices whose
/// column j is subspace vector j; the dense subspace eigenproblem runs as
/// cuSOLVER `Zheevd` in place on that same column-major buffer.
///
/// The eigensolver is where this stops being a transcription of the CPU path:
/// Jacobi there, divide-and-conquer here. See the parity note in the header —
/// eigenvalues match to roundoff, eigenvectors need not.

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/planewave/internal/convergence.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
#include "atomiverse/cpu/planewave/internal/pw_subspace.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/internal/device_solver.cuh"
#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ATV {
namespace cuda {
namespace pw {
namespace internal {

static_assert(std::is_same<AccReal, double>::value,
              "cuda::pw requires ATV_REAL=double (cuFFT Z2Z path, matching "
              "the CPU PW solver which always runs FFTW in double)");

namespace {

constexpr int kBlock = 256;
constexpr int kMaxDavidsonSweeps = 20;

inline void check_cufft(cufftResult r, const char* what) {
    if (r != CUFFT_SUCCESS)
        throw std::runtime_error(std::string("cuda::pw cuFFT error in ") + what
                                 + ": " + std::to_string(r));
}

inline void check_cublas(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuda::pw cuBLAS error in ") + what
                                 + ": " + std::to_string(s));
}

inline void check_cusolver(cusolverStatus_t st, const char* what) {
    if (st != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuda::pw cuSOLVER error in ")
                                 + what + ": " + std::to_string(st));
}

inline int n_blocks(int n) { return (n + kBlock - 1) / kBlock; }

// ── Kernels ──────────────────────────────────────────────────────────

__global__ void k_scatter(const cufftDoubleComplex* __restrict__ psi,
                          const int* __restrict__ idx, int ng, int nr,
                          cufftDoubleComplex* __restrict__ grid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng)
        grid[blockIdx.y * nr + idx[i]] = psi[blockIdx.y * ng + i];
}

__global__ void k_mul_veff(cufftDoubleComplex* __restrict__ grid,
                           const double* __restrict__ veff, int nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nr) {
        double v = veff[i];
        grid += blockIdx.y * nr;
        grid[i].x *= v;
        grid[i].y *= v;
    }
}

/// hpsi[i] = grid[idx[i]]·inv_nr + T(G_i)·psi[i]
__global__ void k_gather_combine(const cufftDoubleComplex* __restrict__ grid,
                                 const int* __restrict__ idx,
                                 const double* __restrict__ tg,
                                 const cufftDoubleComplex* __restrict__ psi,
                                 double inv_nr, int ng, int nr,
                                 cufftDoubleComplex* __restrict__ hpsi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        psi += blockIdx.y * ng;
        hpsi += blockIdx.y * ng;
        cufftDoubleComplex g = grid[blockIdx.y * nr + idx[i]];
        hpsi[i].x = g.x * inv_nr + tg[i] * psi[i].x;
        hpsi[i].y = g.y * inv_nr + tg[i] * psi[i].y;
    }
}

__global__ void k_accum_density(const cufftDoubleComplex* __restrict__ grid,
                                double scale, int nr,
                                double* __restrict__ rho) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nr)
        rho[i] += scale * (grid[i].x * grid[i].x + grid[i].y * grid[i].y);
}

__global__ void k_scale_cols(cufftDoubleComplex* __restrict__ c,
                             const double* __restrict__ d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const auto index = std::size_t(blockIdx.y) * n + i;
        c[index].x *= d[i];
        c[index].y *= d[i];
    }
}

// Keep rejected directions finite. The projection is unconditional.
__global__ void k_normalize(cufftDoubleComplex* delta, const double* norm,
                            int ng, double cutoff = 0.) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        const double scale = *norm > cutoff ? 1. / *norm : 0.;
        delta[i].x *= scale;
        delta[i].y *= scale;
    }
}

// Keep the projected matrix a fixed size without reading rank back to the
// host. A dependent guess is a zero column. Move its decoupled eigenvalue
// above the entire seed spectrum using the seed block's infinity norm.
// By Rayleigh-Ritz at least nb physical roots lie below that bound.
constexpr double kSeedCutoff = 1e-12;
__global__ void k_exclude_dependent(cufftDoubleComplex* h, int ld, int seeds,
                                    int guesses, const double* norms) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= guesses || norms[b] > kSeedCutoff)
        return;
    double bound = 0;
    for (int j = 0; j < seeds; ++j) {
        double sum = 0;
        for (int i = 0; i < seeds; ++i) {
            const auto z = h[j * ld + i];
            sum += fabs(z.x) + fabs(z.y);
        }
        bound = fmax(bound, sum);
    }
    // Gershgorin: every seed Ritz value is ≤ bound, so a diagonal of
    // 2·bound + 1 keeps padded columns strictly above the occupied window.
    h[(seeds + b) * (ld + 1)] = {2 * bound + 1, 0};
}

/// Squared norm below which a normalized, projected correction is
/// numerically dependent on the basis: 1e-12 in norm, a few ulps of a unit
/// band.
constexpr double kNullCorrection2 = 1e-24;

// The next unused basis slot is private to this correction until accepted.
// Normalize directly into that slot, avoiding a scale and a separate copy.
__global__ void k_append(const cufftDoubleComplex* delta, const double* norms,
                         int ng, cufftDoubleComplex* slot, int* accept,
                         double tolerance) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double r = norms[0], p = norms[1], d = norms[2];
    // As on the CPU, only the normalized, twice-projected norm d decides
    // independence; the raw size p only has to be nonzero to normalize. An
    // absolute floor on p (kinetic preconditioning makes it ~r/|T|) stalled
    // residuals near 1e-12 Ha.
    const bool keep = r >= tolerance && p > 0 && d * d >= kNullCorrection2;
    if (i == 0)
        *accept = keep;
    if (keep && i < ng) {
        const double scale = 1. / d;
        slot[i].x = delta[i].x * scale;
        slot[i].y = delta[i].y * scale;
    }
}

/// R = Hψ − ε·ψ
__global__ void k_residual(const cufftDoubleComplex* __restrict__ hpsi,
                           const cufftDoubleComplex* __restrict__ psi,
                           double eps, int ng,
                           cufftDoubleComplex* __restrict__ r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        r[i].x = hpsi[i].x - eps * psi[i].x;
        r[i].y = hpsi[i].y - eps * psi[i].y;
    }
}

/// δ = −R / (T(G) − ε), damped near degeneracy (same policy as CPU).
__global__ void k_precondition(cufftDoubleComplex* __restrict__ r,
                               const double* __restrict__ tg, double eps,
                               int ng) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        double denom = tg[i] - eps;
        // Clamp keeps the T(G) ~ eps crossing from amplifying noise.
        if (fabs(denom) < 1e-2)
            denom = (denom >= 0 ? 1e-2 : -1e-2);
        double inv = -1.0 / denom;
        r[i].x *= inv;
        r[i].y *= inv;
    }
}

// Real spherical harmonics for one (l, m), matching
// cpu::pw::internal::compute_ylm exactly.
__device__ double ylm_single(int l, int m, double x, double y, double z,
                             double r) {
    constexpr double four_pi = 4.0 * M_PI;
    if (l == 0)
        return 1.0 / sqrt(four_pi);
    if (l == 1) {
        double n = sqrt(3.0 / four_pi);
        double ir = (r > 1e-16) ? 1.0 / r : 0.0;
        if (m == 0)
            return n * y * ir; // p_y
        if (m == 1)
            return n * z * ir; // p_z
        return n * x * ir;     // p_x
    }
    if (l == 2) {
        double ir2 = (r > 1e-16) ? 1.0 / (r * r) : 0.0;
        switch (m) {
        case 0:
            return sqrt(15.0 / four_pi) * x * y * ir2; // d_xy
        case 1:
            return sqrt(15.0 / four_pi) * y * z * ir2; // d_yz
        case 2:
            return sqrt(5.0 / (4.0 * four_pi)) * (3.0 * z * z * ir2 - 1.0);
        case 3:
            return sqrt(15.0 / four_pi) * x * z * ir2; // d_xz
        default:
            return sqrt(15.0 / (4.0 * four_pi)) * (x * x - y * y) * ir2;
        }
    }
    return 0.0;
}

/// β_{j}(G_i) = (4π/√Ω)·(−i)^l·Y_lm(Ĝ)·f_l(G)·exp(−iG·R_a), column-major
/// (ng × ncol). Zero outside the radial table. Retain every nonzero amplitude.
__global__ void
k_build_beta(const double* __restrict__ gx, const double* __restrict__ gy,
             const double* __restrict__ gz, const int* __restrict__ col_l,
             const int* __restrict__ col_m, const double* __restrict__ col_pos,
             const int* __restrict__ col_fgoff,
             const int* __restrict__ col_fglen, const double* __restrict__ fg,
             double pref, int ng, int ncol,
             cufftDoubleComplex* __restrict__ beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (i >= ng || j >= ncol)
        return;

    cufftDoubleComplex out{0.0, 0.0};
    double fl = (i < col_fglen[j]) ? fg[col_fgoff[j] + i] : 0.0;
    if (fl != 0.0) {
        double Gx = gx[i], Gy = gy[i], Gz = gz[i];
        double Gr = sqrt(Gx * Gx + Gy * Gy + Gz * Gz);
        int l = col_l[j];
        double y = ylm_single(l, col_m[j], Gx, Gy, Gz, Gr);
        double phase = Gx * col_pos[3 * j] + Gy * col_pos[3 * j + 1]
                       + Gz * col_pos[3 * j + 2];
        double c = cos(phase), s = sin(phase);
        // (−i)^l for l ≤ 2: 1, −i, −1
        double re_il = (l == 0) ? 1.0 : (l == 1 ? 0.0 : -1.0);
        double im_il = (l == 1) ? -1.0 : 0.0;
        // im_l · exp(−i·phase) = (re_il + i·im_il)(c − i·s)
        double pr = re_il * c + im_il * s;
        double pi = im_il * c - re_il * s;
        double amp = pref * y * fl;
        out.x = amp * pr;
        out.y = amp * pi;
    }
    beta[static_cast<size_t>(j) * ng + i] = out;
}

/// work[i] = scale[i] * psi[i]  (real scale × complex).
__global__ void k_mul_real_scale(const cufftDoubleComplex* __restrict__ psi,
                                 const double* __restrict__ scale, int n,
                                 cufftDoubleComplex* __restrict__ work) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double s = scale[i];
        work[i].x = s * psi[i].x;
        work[i].y = s * psi[i].y;
    }
}

/// F[ia] += 2 D pref Im(c* s_α) for each projector column (CPU twin).
__global__ void k_nl_force_from_proj(const cufftDoubleComplex* __restrict__ c,
                                     const cufftDoubleComplex* __restrict__ sx,
                                     const cufftDoubleComplex* __restrict__ sy,
                                     const cufftDoubleComplex* __restrict__ sz,
                                     const double* __restrict__ D,
                                     const int* __restrict__ atom, double pref,
                                     int ncol, double* __restrict__ forces) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ncol)
        return;
    const double Dj = D[j];
    if (Dj == 0.0)
        return;
    const int ia = atom[j];
    if (ia < 0)
        return;
    // Im(conj(c) * s) = c.x * s.y - c.y * s.x
    const cufftDoubleComplex cj = c[j];
    const double scale = 2.0 * Dj * pref;
    const cufftDoubleComplex sjx = sx[j], sjy = sy[j], sjz = sz[j];
    atomicAdd(forces + 3 * ia + 0, scale * (cj.x * sjx.y - cj.y * sjx.x));
    atomicAdd(forces + 3 * ia + 1, scale * (cj.x * sjy.y - cj.y * sjy.x));
    atomicAdd(forces + 3 * ia + 2, scale * (cj.x * sjz.y - cj.y * sjz.x));
}

template <typename T>
void device_free(T*& p) {
    if (p) {
        cudaFree(p);
        p = nullptr;
    }
}

template <typename T>
T* device_alloc(size_t n) {
    T* p = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

} // namespace

// ── DeviceBandSolver ─────────────────────────────────────────────────

DeviceBandSolver::DeviceBandSolver(int fft_nx, int fft_ny, int fft_nz,
                                   int n_bands, cudaStream_t stream)
    : nx_(fft_nx), ny_(fft_ny), nz_(fft_nz), nr_(fft_nx * fft_ny * fft_nz),
      n_bands_(n_bands), stream_(stream) {
    // A throwing handle or allocation must not leak the ones created before
    // it: release() tolerates partially constructed state.
    try {
        if (!stream_) {
            ATV_CUDA_CHECK(cudaStreamCreate(&stream_));
            owns_stream_ = true;
        }
        // FFTW plans in fft.cpp are (nz, ny, nx) with x fastest; match exactly.
        check_cufft(cufftPlan3d(&fft_plan_, nz_, ny_, nx_, CUFFT_Z2Z),
                    "cufftPlan3d");
        check_cufft(cufftSetStream(fft_plan_, stream_), "cufftSetStream");
        // Bound scratch independent of the Davidson subspace size. Reuse
        // power-of-two batches for arbitrary correction counts and odd tails.
        int dims[] = {nz_, ny_, nx_};
        for (int batch : {2, 4}) {
            if (n_bands_ < batch)
                break;
            auto& plan = batch == 2 ? pair_plan_ : quartet_plan_;
            check_cufft(cufftPlanMany(&plan, 3, dims, nullptr, 1, nr_, nullptr,
                                      1, nr_, CUFFT_Z2Z, batch),
                        "cufftPlanMany");
            check_cufft(cufftSetStream(plan, stream_),
                        "batched cufftSetStream");
        }
        check_cublas(cublasCreate(&blas_), "cublasCreate");
        check_cublas(cublasSetStream(blas_, stream_), "cublasSetStream");
        check_cublas(cublasCreate(&blas_dev_), "cublasCreate device-pointer");
        check_cublas(
            cublasSetPointerMode(blas_dev_, CUBLAS_POINTER_MODE_DEVICE),
            "cublasSetPointerMode");
        check_cublas(cublasSetStream(blas_dev_, stream_),
                     "cublasSetStream device-pointer");
        check_cusolver(cusolverDnCreate(&solver_), "cusolverDnCreate");
        check_cusolver(cusolverDnSetStream(solver_, stream_),
                       "cusolverDnSetStream");
        d_grid_ = device_alloc<cufftDoubleComplex>(std::size_t(nr_)
                                                   * (quartet_plan_ ? 4
                                                      : pair_plan_  ? 2
                                                                    : 1));
        d_nrm_ = device_alloc<double>(3 + n_bands_);
        d_accept_ = device_alloc<int>(1);
    } catch (...) {
        release();
        throw;
    }
}

void DeviceBandSolver::free_tables() {
    device_free(d_idx_all_);
    device_free(d_tg_all_);
    device_free(d_qx_all_);
    device_free(d_qy_all_);
    device_free(d_qz_all_);
    device_free(d_cl_all_);
    device_free(d_cm_all_);
    device_free(d_co_all_);
    device_free(d_cn_all_);
    device_free(d_cia_all_);
    device_free(d_cd_all_);
    device_free(d_cp_all_);
    device_free(d_fg_all_);
    device_free(d_sub0_all_);
    device_free(d_ritz_cache_);
    ritz_stride_ = 0;
    ritz_spins_ = 0;
    device_free(d_beta_storage_);
    d_beta_ = nullptr;
    device_free(d_proj_c_);
    // Views into what was just freed.
    d_idx_ = nullptr;
    d_tg_ = nullptr;
    d_betad_ = nullptr;
    d_sub0_ = nullptr;
    ng_ = 0;
    n_proj_ = 0;
    n_sub0_ = 0;
    bound_k_ = -1;
}

DeviceBandSolver::~DeviceBandSolver() { release(); }

void DeviceBandSolver::release() noexcept {
    if (stream_)
        cudaStreamSynchronize(stream_);
    device_free(d_grid_);
    free_tables();
    device_free(d_sub_);
    device_free(d_hsub_);
    device_free(d_ritz_);
    device_free(d_hritz_);
    device_free(d_hs_);
    device_free(d_eig_);
    device_free(d_evd_work_);
    device_free(d_evd_info_);
    device_free(d_work_);
    device_free(d_ovlp_);
    device_free(d_nrm_);
    device_free(d_accept_);
    if (quartet_plan_)
        cufftDestroy(quartet_plan_);
    if (pair_plan_)
        cufftDestroy(pair_plan_);
    if (fft_plan_)
        cufftDestroy(fft_plan_);
    if (blas_)
        cublasDestroy(blas_);
    if (blas_dev_)
        cublasDestroy(blas_dev_);
    if (solver_)
        cusolverDnDestroy(solver_);
    if (owns_stream_ && stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void DeviceBandSolver::bind_grids(double* d_rho_accum, const double* d_veff_r) {
    rho_accum_ = d_rho_accum;
    veff_r_ = d_veff_r;
}

namespace {
/// Shared guard for every entry point that touches the borrowed grids.
inline void require_bound(const void* rho_accum, const void* veff_r) {
    if (!rho_accum || !veff_r)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver: bind_grids() must run "
            "before solve()/accumulate_density()");
}
} // namespace

void DeviceBandSolver::build_kpoints(
    const cpu::pw::internal::PWKMesh& mesh, std::span<const Vec3> positions,
    AccReal volume, const xt::xarray<std::complex<AccReal>>& trial) {
    const int n_k = static_cast<int>(mesh.gv_k.size());
    if (n_k <= 0)
        throw std::runtime_error(
            "DeviceBandSolver::build_kpoints: mesh.gv_k is empty — "
            "setup_pw_problem() must run first");

    n_kpts_ = n_k;
    pref_ = 4.0 * M_PI / std::sqrt(static_cast<double>(volume));

    k_ng_.assign(n_k, 0);
    k_ncol_.assign(n_k, 0);
    k_nsub_.assign(n_k, 0);
    k_goff_.assign(n_k, 0);
    k_coff_.assign(n_k, 0);
    k_fgoff_.assign(n_k, 0);
    k_soff_.assign(n_k, 0);

    // Host staging, filled once for every k-point. These are the exact
    // arrays the old per-iteration set_kpoint() rebuilt from scratch.
    std::vector<int> h_idx, h_cl, h_cm, h_co, h_cn, h_cia;
    std::vector<double> h_tg, h_qx, h_qy, h_qz, h_cd, h_cp, h_fg;
    std::vector<std::complex<AccReal>> h_sub0;

    int max_ng = 0, max_ncol = 0;

    for (int ik = 0; ik < n_k; ++ik) {
        const auto point = mesh.point(ik);
        const auto& gv = point.modes;
        const int ng = gv.count();
        k_ng_[ik] = ng;
        k_goff_[ik] = h_idx.size();
        max_ng = std::max(max_ng, ng);

        // G → flat c2c FFT-grid index map (same modular fold as pad_to_fft).
        for (int ig = 0; ig < ng; ++ig) {
            const int ix = ((gv.h[ig] % nx_) + nx_) % nx_;
            const int iy = ((gv.k[ig] % ny_) + ny_) % ny_;
            const int iz = ((gv.l[ig] % nz_) + nz_) % nz_;
            h_idx.push_back(ix + nx_ * (iy + ny_ * iz));
            h_tg.push_back(static_cast<double>(gv.ekin[ig]));
            // Bloch states live on q = k+G (Y_lm direction, phase).
            h_qx.push_back(gv.g[ig][0] + gv.kvec[0]);
            h_qy.push_back(gv.g[ig][1] + gv.kvec[1]);
            h_qz.push_back(gv.g[ig][2] + gv.kvec[2]);
        }

        // ── KB projector columns ──
        // Flatten (atom, projector, m) into β columns. f_G offsets are
        // relative to this k's block, so the kernel receives a base pointer.
        k_coff_[ik] = h_cl.size();
        k_fgoff_[ik] = h_fg.size();
        const std::size_t fg_base = h_fg.size();
        for (std::size_t ia = 0; ia < point.projectors.size(); ++ia) {
            const auto& pos = positions[ia];
            for (std::size_t ip = 0; ip < point.projectors[ia].size(); ++ip) {
                const auto& proj = point.projectors[ia][ip];
                if (proj.d == AccReal(0))
                    continue;
                const int fg_off = static_cast<int>(h_fg.size() - fg_base);
                const int fg_len = static_cast<int>(std::min<std::size_t>(
                    proj.f_G.size(), static_cast<std::size_t>(ng)));
                for (int ig = 0; ig < fg_len; ++ig)
                    h_fg.push_back(static_cast<double>(proj.f_G[ig]));
                const int nm = 2 * proj.l + 1;
                for (int m = 0; m < nm; ++m) {
                    h_cl.push_back(proj.l);
                    h_cm.push_back(m);
                    h_cia.push_back(static_cast<int>(ia));
                    h_cd.push_back(static_cast<double>(proj.d));
                    h_cp.push_back(pos[0]);
                    h_cp.push_back(pos[1]);
                    h_cp.push_back(pos[2]);
                    h_co.push_back(fg_off);
                    h_cn.push_back(fg_len);
                }
            }
        }
        k_ncol_[ik] = static_cast<int>(h_cl.size() - k_coff_[ik]);
        max_ncol = std::max(max_ncol, k_ncol_[ik]);

        // ── Initial Davidson subspace ──
        // A pure function of T_G / atom_wfc / gvec / atom_pos_bohr, i.e. of
        // the geometry: identical in every SCF iteration, so it is built and
        // uploaded once here instead of once per k per iteration.
        std::vector<std::complex<AccReal>> sub_host;
        k_nsub_[ik] = cpu::pw::internal::init_subspace(
            gv, point.orbitals, positions, trial, n_bands_, sub_host);
        k_soff_[ik] = h_sub0.size();
        h_sub0.insert(h_sub0.end(), sub_host.begin(), sub_host.end());
    }

    // Cache immutable, rotated KB columns for small meshes. Limit extra
    // storage to kBetaCacheBytes so a dense mesh retains the single-sphere
    // footprint (policy: a few % of the smallest supported device).
    constexpr std::size_t kBetaCacheBytes = std::size_t(64) << 20;
    const auto largest = std::size_t(max_ng) * max_ncol;
    constexpr std::size_t extra = kBetaCacheBytes / sizeof(cufftDoubleComplex);
    k_beta_offset_.resize(n_k);
    std::size_t beta_count = 0;
    for (int ik = 0; ik < n_k; ++ik) {
        const auto count = std::size_t(k_ng_[ik]) * k_ncol_[ik];
        if (count > largest + extra - beta_count) {
            k_beta_offset_.clear();
            beta_count = largest;
            break;
        }
        k_beta_offset_[ik] = beta_count;
        beta_count += count;
    }

    // Fail with the figure rather than a bare cudaMalloc error. The subspace
    // block dominates; k-batching is the answer if a cell ever exceeds this.
    const std::size_t bytes =
        h_idx.size() * sizeof(int) + h_tg.size() * sizeof(double)
        + (h_qx.size() + h_qy.size() + h_qz.size()) * sizeof(double)
        + (h_cl.size() + h_cm.size() + h_co.size() + h_cn.size() + h_cia.size())
              * sizeof(int)
        + (h_cd.size() + h_cp.size() + h_fg.size()) * sizeof(double)
        + h_sub0.size() * sizeof(cufftDoubleComplex)
        + beta_count * sizeof(cufftDoubleComplex);
    std::size_t free_b = 0, total_b = 0;
    ATV_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (bytes >= free_b)
        throw std::runtime_error(
            "DeviceBandSolver::build_kpoints: the per-k tables for "
            + std::to_string(n_k) + " k-points need "
            + std::to_string(bytes / (1024 * 1024)) + " MiB but only "
            + std::to_string(free_b / (1024 * 1024)) + " of "
            + std::to_string(total_b / (1024 * 1024))
            + " MiB is free on this device. Reduce k_mesh or ecut_ry; "
              "batching the k-tables is not implemented. (The Davidson "
              "subspace is allocated after this and is not counted here.)");

    auto upload_i = [this](const std::vector<int>& h, int*& d) {
        if (h.empty())
            return;
        d = device_alloc<int>(h.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
    };
    auto upload_d = [this](const std::vector<double>& h, double*& d) {
        if (h.empty())
            return;
        d = device_alloc<double>(h.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, stream_));
    };

    free_tables();
    upload_i(h_idx, d_idx_all_);
    upload_d(h_tg, d_tg_all_);
    upload_d(h_qx, d_qx_all_);
    upload_d(h_qy, d_qy_all_);
    upload_d(h_qz, d_qz_all_);
    upload_i(h_cl, d_cl_all_);
    upload_i(h_cm, d_cm_all_);
    upload_i(h_co, d_co_all_);
    upload_i(h_cn, d_cn_all_);
    upload_i(h_cia, d_cia_all_);
    upload_d(h_cd, d_cd_all_);
    upload_d(h_cp, d_cp_all_);
    upload_d(h_fg, d_fg_all_);

    if (!h_sub0.empty()) {
        // std::complex<double> and cufftDoubleComplex are both two adjacent
        // doubles; the CPU path already relies on this layout equivalence.
        static_assert(sizeof(std::complex<AccReal>)
                          == sizeof(cufftDoubleComplex),
                      "initial subspace upload assumes layout equivalence");
        d_sub0_all_ = device_alloc<cufftDoubleComplex>(h_sub0.size());
        ATV_CUDA_CHECK(
            cudaMemcpyAsync(d_sub0_all_, h_sub0.data(),
                            h_sub0.size() * sizeof(cufftDoubleComplex),
                            cudaMemcpyHostToDevice, stream_));
    }
    // Host vectors go out of scope after this call — fence before return.
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));

    // Only the overlap workspace changes with the trial block.
    const int max_seed = *std::max_element(k_nsub_.begin(), k_nsub_.end());
    ensure_subspace_capacity(
        max_ng, std::min(max_ng, max_seed + kMaxDavidsonSweeps * n_bands_));
    if (max_ncol > 0) {
        d_beta_storage_ = device_alloc<cufftDoubleComplex>(beta_count);
        if (!k_beta_offset_.empty())
            for (int ik = 0; ik < n_k; ++ik)
                if (k_ncol_[ik])
                    build_beta(ik, d_beta_storage_ + k_beta_offset_[ik]);
        d_proj_c_ = device_alloc<cufftDoubleComplex>(std::size_t(max_ncol)
                                                     * (max_seed + n_bands_));
    }
    bound_k_ = -1;
}

void DeviceBandSolver::bind_kpoint(int ik) {
    if (ik < 0 || ik >= n_kpts_)
        throw std::runtime_error(
            "DeviceBandSolver::bind_kpoint: k-point index " + std::to_string(ik)
            + " out of range for " + std::to_string(n_kpts_)
            + " built k-points (build_kpoints() must run first)");

    ng_ = k_ng_[ik];
    n_proj_ = k_ncol_[ik];
    n_sub0_ = k_nsub_[ik];
    bound_k_ = ik;

    const std::size_t go = k_goff_[ik], co = k_coff_[ik];
    d_idx_ = d_idx_all_ + go;
    d_tg_ = d_tg_all_ + go;
    d_betad_ = d_cd_all_ ? d_cd_all_ + co : nullptr;
    d_sub0_ = d_sub0_all_ ? d_sub0_all_ + k_soff_[ik] : nullptr;

    d_beta_ = nullptr;
    if (n_proj_ > 0) {
        if (k_beta_offset_.empty())
            build_beta(ik, d_beta_storage_);
        d_beta_ =
            d_beta_storage_ + (k_beta_offset_.empty() ? 0 : k_beta_offset_[ik]);
    }
}

void DeviceBandSolver::build_beta(int ik, cufftDoubleComplex* destination) {
    const auto go = k_goff_[ik], co = k_coff_[ik];
    const dim3 grid(n_blocks(k_ng_[ik]), k_ncol_[ik]);
    k_build_beta<<<grid, kBlock, 0, stream_>>>(
        d_qx_all_ + go, d_qy_all_ + go, d_qz_all_ + go, d_cl_all_ + co,
        d_cm_all_ + co, d_cp_all_ + 3 * co, d_co_all_ + co, d_cn_all_ + co,
        d_fg_all_ ? d_fg_all_ + k_fgoff_[ik] : nullptr, pref_, k_ng_[ik],
        k_ncol_[ik], destination);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void DeviceBandSolver::ensure_subspace_capacity(int ng, int cap) {
    // Per-vector length must cover the largest k-sphere bound so far —
    // k-spheres differ in size, so growth in EITHER dimension reallocates.
    if (cap <= cap_sub_ && ng <= ng_cap_ && d_sub_ != nullptr)
        return;
    device_free(d_sub_);
    device_free(d_hsub_);
    device_free(d_ritz_);
    device_free(d_hritz_);
    device_free(d_hs_);
    device_free(d_eig_);
    device_free(d_evd_work_);
    device_free(d_evd_info_);
    device_free(d_work_);
    device_free(d_ovlp_);
    cap_sub_ = std::max(cap, cap_sub_);
    ng_cap_ = std::max(ng, ng_cap_);
    cap = cap_sub_;
    size_t ngs = static_cast<size_t>(ng_cap_);
    d_sub_ = device_alloc<cufftDoubleComplex>(ngs * cap);
    d_hsub_ = device_alloc<cufftDoubleComplex>(ngs * cap);
    d_ritz_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_hritz_ = device_alloc<cufftDoubleComplex>(ngs * n_bands_);
    d_hs_ = device_alloc<cufftDoubleComplex>(static_cast<size_t>(cap) * cap);
    d_eig_ = device_alloc<double>(cap);
    d_evd_info_ = device_alloc<int>(1);
    d_work_ = device_alloc<cufftDoubleComplex>(ngs);
    d_ovlp_ = device_alloc<cufftDoubleComplex>(cap);

    // Zheevd scratch, sized for the largest subspace this capacity allows.
    // The requirement grows with n, so a buffer for `cap` covers every
    // n_sub <= cap the Davidson loop reaches; solve() re-queries anyway and
    // grows if a cuSOLVER version ever breaks that.
    evd_lwork_ = 0;
    check_cusolver(cusolverDnZheevd_bufferSize(
                       solver_, CUSOLVER_EIG_MODE_VECTOR,
                       CUBLAS_FILL_MODE_UPPER, cap,
                       reinterpret_cast<const cuDoubleComplex*>(d_hs_), cap,
                       d_eig_, &evd_lwork_),
                   "Zheevd_bufferSize");
    d_evd_work_ = device_alloc<cufftDoubleComplex>(
        static_cast<size_t>(std::max(evd_lwork_, 1)));
}

void DeviceBandSolver::apply_h(const cufftDoubleComplex* psi,
                               cufftDoubleComplex* hpsi, int columns) {
    for (int column = 0; column < columns;) {
        const int left = columns - column;
        const int batch = quartet_plan_ && left >= 4 ? 4
                          : pair_plan_ && left >= 2  ? 2
                                                     : 1;
        const auto plan = batch == 4   ? quartet_plan_
                          : batch == 2 ? pair_plan_
                                       : fft_plan_;
        const auto offset = std::size_t(column) * ng_;
        const dim3 modes(n_blocks(ng_), batch), grid(n_blocks(nr_), batch);
        ATV_CUDA_CHECK(cudaMemsetAsync(
            d_grid_, 0, sizeof(cufftDoubleComplex) * nr_ * batch, stream_));
        k_scatter<<<modes, kBlock, 0, stream_>>>(psi + offset, d_idx_, ng_, nr_,
                                                 d_grid_);
        check_cufft(cufftExecZ2Z(plan, d_grid_, d_grid_, CUFFT_INVERSE),
                    "Z2Z inverse (H·psi)");
        k_mul_veff<<<grid, kBlock, 0, stream_>>>(d_grid_, veff_r_, nr_);
        check_cufft(cufftExecZ2Z(plan, d_grid_, d_grid_, CUFFT_FORWARD),
                    "Z2Z forward (H·psi)");
        k_gather_combine<<<modes, kBlock, 0, stream_>>>(
            d_grid_, d_idx_, d_tg_, psi + offset, 1. / nr_, ng_, nr_,
            hpsi + offset);
        ATV_CUDA_CHECK(cudaGetLastError());
        column += batch;
    }

    if (n_proj_ > 0) {
        const cuDoubleComplex one{1.0, 0.0}, zero{0.0, 0.0};
        // c = βᴴ ψ
        check_cublas(cublasZgemm(blas_, CUBLAS_OP_C, CUBLAS_OP_N, n_proj_,
                                 columns, ng_, &one, d_beta_, ng_, psi, ng_,
                                 &zero, d_proj_c_, n_proj_),
                     "Zgemm beta^H psi");
        k_scale_cols<<<dim3(n_blocks(n_proj_), columns), kBlock, 0, stream_>>>(
            d_proj_c_, d_betad_, n_proj_);
        ATV_CUDA_CHECK(cudaGetLastError());
        // Hψ += β (D∘c)
        check_cublas(cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng_, columns,
                                 n_proj_, &one, d_beta_, ng_, d_proj_c_,
                                 n_proj_, &one, hpsi, ng_),
                     "Zgemm beta c");
    }
}

void DeviceBandSolver::solve(xt::xarray<AccReal>& eigenvalues, int max_iter,
                             double tolerance, bool reuse, int spin) {
    require_bound(rho_accum_, veff_r_);
    if (bound_k_ < 0)
        throw std::runtime_error(
            "DeviceBandSolver::solve: bind_kpoint() must select a k-point "
            "built by build_kpoints() first");
    int ng = ng_;
    int nb = n_bands_;

    eigenvalues.resize({static_cast<std::size_t>(nb)});

    // ── Initial subspace ──
    // Identical to the CPU solver, but built once per k-point by
    // build_kpoints() rather than per SCF iteration: init_subspace() is a
    // pure function of the geometry, so this copy is device→device and no
    // O(n_G) array crosses PCIe here.
    int n_sub = n_sub0_;
    int max_david = std::min(max_iter, kMaxDavidsonSweeps);
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_sub_, d_sub0_,
                                   static_cast<size_t>(n_sub) * ng
                                       * sizeof(cufftDoubleComplex),
                                   cudaMemcpyDeviceToDevice, stream_));
    int computed = 0;

    const cuDoubleComplex c_one{1.0, 0.0}, c_zero{0.0, 0.0}, c_mone{-1.0, 0.0};

    auto project = [&](cuDoubleComplex* column, double* norm) {
        for (int pass = 0; pass < 2; ++pass) {
            check_cublas(cublasZgemv(blas_, CUBLAS_OP_C, ng, n_sub, &c_one,
                                     d_sub_, ng, column, 1, &c_zero, d_ovlp_,
                                     1),
                         "Zgemv ovlp");
            check_cublas(cublasZgemv(blas_, CUBLAS_OP_N, ng, n_sub, &c_mone,
                                     d_sub_, ng, d_ovlp_, 1, &c_one, column, 1),
                         "Zgemv project-out");
        }
        check_cublas(cublasDznrm2(blas_dev_, ng, column, 1, norm),
                     "Dznrm2 projected column");
    };

    // Retain the independent pool even at a crossing. Only coefficients
    // survive a potential update, so computed stays zero for the whole block.
    // Reserve room for all corrections even if every guess is dependent.
    const bool room = max_david > 0 && nb > 0 && (ng - n_sub) / nb >= max_david;
    const int guesses = reuse && room ? nb : 0;
    if (guesses > 0) {
        ATV_CUDA_CHECK(cudaMemcpyAsync(
            d_sub_ + std::size_t(n_sub) * ng, cached_ritz(bound_k_, spin),
            std::size_t(guesses) * ng * sizeof(cufftDoubleComplex),
            cudaMemcpyDeviceToDevice, stream_));
        for (int b = 0; b < guesses; ++b) {
            auto* column = d_sub_ + std::size_t(n_sub) * ng;
            project(column, d_nrm_ + 3 + b);
            k_normalize<<<n_blocks(ng), kBlock, 0, stream_>>>(
                column, d_nrm_ + 3 + b, ng, kSeedCutoff);
            ATV_CUDA_CHECK(cudaGetLastError());
            ++n_sub;
        }
    }

    // Only the nb lowest eigenvalues come back to the host: they are kernel
    // scalar arguments (residual shift, preconditioner) and the caller's
    // eigenvalue output. Everything else stays on device.
    std::vector<double> sub_eig(static_cast<size_t>(nb), 0.0);

    for (int idavid = 0; idavid < max_david; ++idavid) {
        // H·v for vectors that don't have it yet
        const auto offset = std::size_t(computed) * ng;
        apply_h(d_sub_ + offset, d_hsub_ + offset, n_sub - computed);
        computed = n_sub;

        // Subspace Hamiltonian Hs = Vᴴ (HV)
        check_cublas(
            cublasZgemm(
                blas_, CUBLAS_OP_C, CUBLAS_OP_N, n_sub, n_sub, ng, &c_one,
                reinterpret_cast<const cuDoubleComplex*>(d_sub_), ng,
                reinterpret_cast<const cuDoubleComplex*>(d_hsub_), ng, &c_zero,
                reinterpret_cast<cuDoubleComplex*>(d_hs_), n_sub),
            "Zgemm V^H HV");
        if (guesses > 0) {
            k_exclude_dependent<<<n_blocks(guesses), kBlock, 0, stream_>>>(
                d_hs_, n_sub, n_sub0_, guesses, d_nrm_ + 3);
            ATV_CUDA_CHECK(cudaGetLastError());
        }
        // ── Subspace eigenproblem, in place on device ──
        // cuBLAS wrote Hs column-major with ld = n_sub, so element (mu, nu) =
        // ⟨v_mu|H|v_nu⟩ sits at d_hs_[nu*n_sub + mu]. CUBLAS_FILL_MODE_UPPER
        // makes Zheevd read exactly the mu <= nu triangle the CPU assembly
        // read, and LAPACK ignores the imaginary part of the diagonal just as
        // the CPU code forced it to zero — same matrix, no transpose or
        // conjugation to get wrong.
        //
        // Zheevd OVERWRITES d_hs_ with the eigenvectors, column-major, column
        // b being eigenvector b, ascending by eigenvalue. Its first nb columns
        // are therefore the Ritz rotation itself: the ZGEMMs below consume
        // d_hs_ directly and no rotation matrix is ever formed on the host.
        int lwork = 0;
        check_cusolver(cusolverDnZheevd_bufferSize(
                           solver_, CUSOLVER_EIG_MODE_VECTOR,
                           CUBLAS_FILL_MODE_UPPER, n_sub,
                           reinterpret_cast<const cuDoubleComplex*>(d_hs_),
                           n_sub, d_eig_, &lwork),
                       "Zheevd_bufferSize");
        if (lwork > evd_lwork_) {
            // Not expected: the capacity-time query used cap >= n_sub. Grow
            // rather than under-allocate if a cuSOLVER version disagrees.
            device_free(d_evd_work_);
            evd_lwork_ = lwork;
            d_evd_work_ = device_alloc<cufftDoubleComplex>(
                static_cast<size_t>(evd_lwork_));
        }
        check_cusolver(
            cusolverDnZheevd(
                solver_, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER,
                n_sub, reinterpret_cast<cuDoubleComplex*>(d_hs_), n_sub, d_eig_,
                reinterpret_cast<cuDoubleComplex*>(d_evd_work_), evd_lwork_,
                d_evd_info_),
            "Zheevd");

        // One 4-byte + nb*8-byte readback per round. devInfo must be checked —
        // a non-zero value means the eigenvectors are garbage, and silently
        // rotating the subspace with them would poison the whole SCF.
        // Stream-scoped: fence only stream_, not the default stream.
        int evd_info = 0;
        ATV_CUDA_CHECK(cudaMemcpyAsync(&evd_info, d_evd_info_, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_));
        ATV_CUDA_CHECK(cudaMemcpyAsync(sub_eig.data(), d_eig_,
                                       static_cast<size_t>(nb) * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream_));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (evd_info != 0)
            throw std::runtime_error(
                "cuda::pw DeviceBandSolver::solve: cusolverDnZheevd failed to "
                "converge the "
                + std::to_string(n_sub) + "x" + std::to_string(n_sub)
                + " subspace (devInfo=" + std::to_string(evd_info) + ")");

        // ritz = V·X ; H·ritz = (HV)·X (H is linear, so no re-apply needed)
        check_cublas(
            cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng, nb, n_sub, &c_one,
                        reinterpret_cast<const cuDoubleComplex*>(d_sub_), ng,
                        reinterpret_cast<const cuDoubleComplex*>(d_hs_), n_sub,
                        &c_zero, reinterpret_cast<cuDoubleComplex*>(d_ritz_),
                        ng),
            "Zgemm ritz");
        check_cublas(
            cublasZgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, ng, nb, n_sub, &c_one,
                        reinterpret_cast<const cuDoubleComplex*>(d_hsub_), ng,
                        reinterpret_cast<const cuDoubleComplex*>(d_hs_), n_sub,
                        &c_zero, reinterpret_cast<cuDoubleComplex*>(d_hritz_),
                        ng),
            "Zgemm Hritz");

        for (int b = 0; b < nb; ++b)
            eigenvalues[b] = sub_eig[b];

        // Append preconditioned residuals (same policy/order as CPU).
        if (idavid < max_david - 1 && n_sub < ng) {
            int n_added = 0;
            for (int b = 0; b < nb && n_sub < ng && n_sub < cap_sub_; ++b) {
                double eps = static_cast<double>(sub_eig[b]);
                k_residual<<<n_blocks(ng), kBlock, 0, stream_>>>(
                    d_hritz_ + static_cast<size_t>(b) * ng,
                    d_ritz_ + static_cast<size_t>(b) * ng, eps, ng, d_work_);
                ATV_CUDA_CHECK(cudaGetLastError());

                // All three norm predicates are evaluated by k_append.
                check_cublas(
                    cublasDznrm2(
                        blas_dev_, ng,
                        reinterpret_cast<const cuDoubleComplex*>(d_work_), 1,
                        d_nrm_ + 0),
                    "Dznrm2 residual");

                k_precondition<<<n_blocks(ng), kBlock, 0, stream_>>>(
                    d_work_, d_tg_, eps, ng);
                ATV_CUDA_CHECK(cudaGetLastError());

                // Normalize first (scale-free drop threshold), then TWO
                // Gram-Schmidt passes — same policy as the CPU solver:
                // one pass loses orthogonality at large n_sub and the
                // standard Rayleigh-Ritz drifts below the spectrum.
                check_cublas(
                    cublasDznrm2(
                        blas_dev_, ng,
                        reinterpret_cast<const cuDoubleComplex*>(d_work_), 1,
                        d_nrm_ + 1),
                    "Dznrm2 pre");
                k_normalize<<<n_blocks(ng), kBlock, 0, stream_>>>(
                    d_work_, d_nrm_ + 1, ng);
                ATV_CUDA_CHECK(cudaGetLastError());
                project(d_work_, d_nrm_ + 2);
                k_append<<<n_blocks(ng), kBlock, 0, stream_>>>(
                    d_work_, d_nrm_, ng, d_sub_ + std::size_t(n_sub) * ng,
                    d_accept_, tolerance);
                ATV_CUDA_CHECK(cudaGetLastError());
                int accept = 0;
                ATV_CUDA_CHECK(cudaMemcpyAsync(&accept, d_accept_, sizeof(int),
                                               cudaMemcpyDeviceToHost,
                                               stream_));
                ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
                if (!accept)
                    continue;

                ++n_sub;
                ++n_added;
            }
            if (n_added == 0)
                break; // all bands converged / spanned — done
        } else {
            break;
        }
    }
}

void DeviceBandSolver::apply_h_host(const std::complex<AccReal>* psi,
                                    std::complex<AccReal>* hpsi, int columns) {
    require_bound(rho_accum_, veff_r_);
    if (columns < 1 || columns > n_bands_)
        throw std::invalid_argument("apply_h_host: invalid band count");
    ensure_subspace_capacity(ng_, columns);
    const auto bytes = std::size_t(ng_) * columns * sizeof(cufftDoubleComplex);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(d_sub_, psi, bytes, cudaMemcpyHostToDevice, stream_));
    apply_h(d_sub_, d_hsub_, columns);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(hpsi, d_hsub_, bytes, cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void DeviceBandSolver::accumulate_density(AccReal weight, AccReal omega,
                                          int n_occ, double occ) {
    require_bound(rho_accum_, veff_r_);
    // require_bound covers the borrowed grids only. This method also reads
    // d_ritz_ / d_idx_, which stay null until bind_kpoint() + solve() have
    // run — dereferencing them would be a silent out-of-bounds read rather
    // than a named error.
    if (!d_ritz_ || !d_idx_ || ng_ <= 0)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "bind_kpoint() and solve() must run first (no Ritz vectors "
            "bound)");
    if (n_occ < 0 || n_occ > n_bands_)
        throw std::invalid_argument(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "n_occ must be in [0, n_bands]");
    if (n_occ == 0)
        return;
    double scale =
        static_cast<double>(weight) * occ / static_cast<double>(omega);
    for (int b = 0; b < n_occ; ++b) {
        ATV_CUDA_CHECK(cudaMemsetAsync(
            d_grid_, 0, nr_ * sizeof(cufftDoubleComplex), stream_));
        k_scatter<<<n_blocks(ng_), kBlock, 0, stream_>>>(
            d_ritz_ + static_cast<size_t>(b) * ng_, d_idx_, ng_, nr_, d_grid_);
        check_cufft(cufftExecZ2Z(fft_plan_, d_grid_, d_grid_, CUFFT_INVERSE),
                    "Z2Z inverse (density)");
        k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(d_grid_, scale,
                                                               nr_, rho_accum_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void DeviceBandSolver::accumulate_density(AccReal weight, AccReal omega,
                                          const AccReal* occ, int n_use) {
    accumulate_fractional_density_(weight, omega, occ, n_use, false, d_ritz_);
}
void DeviceBandSolver::accumulate_final_density(
    AccReal weight, AccReal omega, std::span<const AccReal> occupations,
    const cufftDoubleComplex* coefficients) {
    if (occupations.size() > static_cast<std::size_t>(n_bands_))
        throw std::invalid_argument("final-density occupation shape");
    accumulate_fractional_density_(weight, omega, occupations.data(),
                                   static_cast<int>(occupations.size()), true,
                                   coefficients ? coefficients : d_ritz_);
}
void DeviceBandSolver::accumulate_fractional_density_(
    AccReal weight, AccReal omega, const AccReal* occ, int n_use, bool exact,
    const cufftDoubleComplex* coefficients) {
    require_bound(rho_accum_, veff_r_);
    if (!coefficients || !d_idx_ || ng_ <= 0)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "bind_kpoint()/solve() or load_ritz() must run first");
    if (!occ && (!exact || n_use != 0))
        throw std::invalid_argument(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "occ pointer is null");
    if (n_use < 0 || n_use > n_bands_)
        throw std::invalid_argument(
            "cuda::pw::internal::DeviceBandSolver::accumulate_density: "
            "n_use must be in [0, n_bands]");
    if (n_use == 0)
        return;
    if (exact) {
        if (!std::isfinite(weight) || !std::isfinite(omega) || omega <= 0)
            throw std::invalid_argument("final-density weight/volume");
        for (int b = 0; b < n_use; ++b)
            if (!std::isfinite(occ[b]))
                throw std::invalid_argument(
                    "nonfinite final-density occupation");
    }
    const double inv_omega = 1.0 / static_cast<double>(omega);
    const double w = static_cast<double>(weight);
    for (int b = 0; b < n_use; ++b) {
        const double f = static_cast<double>(occ[b]);
        if (exact ? f == 0. : std::abs(f) < 1e-14)
            continue;
        const double scale = w * f * inv_omega;
        ATV_CUDA_CHECK(cudaMemsetAsync(
            d_grid_, 0, nr_ * sizeof(cufftDoubleComplex), stream_));
        k_scatter<<<n_blocks(ng_), kBlock, 0, stream_>>>(
            coefficients + static_cast<size_t>(b) * ng_, d_idx_, ng_, nr_,
            d_grid_);
        check_cufft(cufftExecZ2Z(fft_plan_, d_grid_, d_grid_, CUFFT_INVERSE),
                    "Z2Z inverse (density, fractional occ)");
        k_accum_density<<<n_blocks(nr_), kBlock, 0, stream_>>>(d_grid_, scale,
                                                               nr_, rho_accum_);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void DeviceBandSolver::ensure_ritz_cache(int spins) {
    if (spins != 1 && spins != 2)
        throw std::invalid_argument(
            "DeviceBandSolver::ensure_ritz_cache: one or two spin channels");
    if (d_ritz_cache_ && ritz_spins_ >= spins)
        return;
    if (n_kpts_ <= 0 || n_bands_ <= 0 || k_ng_.empty())
        throw std::runtime_error(
            "DeviceBandSolver::ensure_ritz_cache: build_kpoints() must run "
            "first");
    const std::size_t total = (k_goff_.back() + k_ng_.back()) * n_bands_;
    if (total == 0)
        throw std::runtime_error(
            "DeviceBandSolver::ensure_ritz_cache: empty Ritz pack");
    // Setup-time growth only: a cache is sized once before the SCF loop.
    device_free(d_ritz_cache_);
    d_ritz_cache_ = device_alloc<cufftDoubleComplex>(total * spins);
    ritz_stride_ = total;
    ritz_spins_ = spins;
}

void DeviceBandSolver::stash_ritz(int spin) {
    if (bound_k_ < 0 || !d_ritz_ || ng_ <= 0)
        throw std::runtime_error(
            "DeviceBandSolver::stash_ritz: bind_kpoint() and solve() must "
            "run first");
    if (!d_ritz_cache_)
        ensure_ritz_cache(spin + 1);
    const std::size_t n =
        static_cast<std::size_t>(ng_) * static_cast<std::size_t>(n_bands_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(
        const_cast<cufftDoubleComplex*>(cached_ritz(bound_k_, spin)), d_ritz_,
        n * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice, stream_));
}

void DeviceBandSolver::load_ritz(int ik, int spin) {
    if (ik < 0 || ik >= n_kpts_)
        throw std::invalid_argument(
            "DeviceBandSolver::load_ritz: ik out of range");
    const auto* cached = cached_ritz(ik, spin);
    bind_kpoint(ik);
    // build_kpoints() allocates d_ritz_ via ensure_subspace_capacity; tests that
    // only stash/load still need a live buffer.
    ensure_subspace_capacity(ng_, std::max(n_bands_ + 2, 2));
    const std::size_t n =
        static_cast<std::size_t>(ng_) * static_cast<std::size_t>(n_bands_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(d_ritz_, cached,
                                   n * sizeof(cufftDoubleComplex),
                                   cudaMemcpyDeviceToDevice, stream_));
}

void DeviceBandSolver::accumulate_nl_forces(double weight, int n_atoms,
                                            double* d_forces, int n_occ,
                                            double occ) {
    const int nb = (n_occ < 0) ? n_bands_ : std::min(n_occ, n_bands_);
    if (nb <= 0)
        return;
    std::vector<double> occ_v(static_cast<std::size_t>(nb), occ);
    accumulate_nl_forces(weight, n_atoms, d_forces, occ_v.data(), nb);
}

void DeviceBandSolver::accumulate_nl_forces(double weight, int n_atoms,
                                            double* d_forces, const double* occ,
                                            int n_use) {
    if (n_proj_ <= 0 || !d_beta_ || !d_betad_ || !d_cia_all_)
        return; // pure-local potential (e.g. GTH-PBE-q1 H): F_nl = 0
    if (!d_ritz_ || bound_k_ < 0 || ng_ <= 0)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_nl_forces: "
            "bind_kpoint() and solve() must run first");
    if (n_atoms <= 0 || !d_forces || !occ)
        throw std::runtime_error(
            "cuda::pw::internal::DeviceBandSolver::accumulate_nl_forces: "
            "n_atoms must be > 0 and d_forces/occ non-null");

    // Ensure d_work_ is live (solve always allocates it via
    // ensure_subspace_capacity; force a capacity if a unit test skips solve).
    ensure_subspace_capacity(ng_, std::max(n_bands_ + 2, 2));

    const std::size_t go = k_goff_[bound_k_];
    const std::size_t co = k_coff_[bound_k_];
    const double* qx = d_qx_all_ + go;
    const double* qy = d_qy_all_ + go;
    const double* qz = d_qz_all_ + go;
    const int* cia = d_cia_all_ + co;

    cufftDoubleComplex* d_c = device_alloc<cufftDoubleComplex>(n_proj_);
    cufftDoubleComplex* d_sx = device_alloc<cufftDoubleComplex>(n_proj_);
    cufftDoubleComplex* d_sy = device_alloc<cufftDoubleComplex>(n_proj_);
    cufftDoubleComplex* d_sz = device_alloc<cufftDoubleComplex>(n_proj_);

    const cuDoubleComplex one{1.0, 0.0}, zero{0.0, 0.0};
    const int nb = std::min(std::max(n_use, 0), n_bands_);

    for (int b = 0; b < nb; ++b) {
        const double f_b = occ[static_cast<std::size_t>(b)];
        if (std::abs(f_b) < 1e-14)
            continue;
        // pref = weight * f_b: restricted smear f∈[0,2]; fixed f=2; spin f=1.
        const double pref = weight * f_b;
        const cufftDoubleComplex* psi = d_ritz_ + static_cast<size_t>(b) * ng_;

        // c = βᴴ ψ
        check_cublas(
            cublasZgemv(blas_, CUBLAS_OP_C, ng_, n_proj_, &one,
                        reinterpret_cast<const cuDoubleComplex*>(d_beta_), ng_,
                        reinterpret_cast<const cuDoubleComplex*>(psi), 1, &zero,
                        reinterpret_cast<cuDoubleComplex*>(d_c), 1),
            "Zgemv beta^H psi (nl force c)");

        // s_α = βᴴ (q_α ⊙ ψ)
        auto proj_q = [&](const double* q, cufftDoubleComplex* s) {
            k_mul_real_scale<<<n_blocks(ng_), kBlock, 0, stream_>>>(psi, q, ng_,
                                                                    d_work_);
            ATV_CUDA_CHECK(cudaGetLastError());
            check_cublas(
                cublasZgemv(blas_, CUBLAS_OP_C, ng_, n_proj_, &one,
                            reinterpret_cast<const cuDoubleComplex*>(d_beta_),
                            ng_,
                            reinterpret_cast<const cuDoubleComplex*>(d_work_),
                            1, &zero, reinterpret_cast<cuDoubleComplex*>(s), 1),
                "Zgemv beta^H (q*psi) (nl force s)");
        };
        proj_q(qx, d_sx);
        proj_q(qy, d_sy);
        proj_q(qz, d_sz);

        k_nl_force_from_proj<<<n_blocks(n_proj_), kBlock, 0, stream_>>>(
            d_c, d_sx, d_sy, d_sz, d_betad_, cia, pref, n_proj_, d_forces);
        ATV_CUDA_CHECK(cudaGetLastError());
        (void)n_atoms; // bounds already enforced by column atom indices
    }

    device_free(d_c);
    device_free(d_sx);
    device_free(d_sy);
    device_free(d_sz);
}

} // namespace internal
} // namespace pw
} // namespace cuda
} // namespace ATV

namespace ATV::cuda::pw::internal {
namespace {
// Legal in-place update: one read/write H/R range, disjoint from psi.
__global__ void
final_residual_in_place(cufftDoubleComplex* hpsi,
                        const cufftDoubleComplex* __restrict__ psi, double eps,
                        int ng) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ng) {
        const auto h = hpsi[i], c = psi[i];
        hpsi[i] = {h.x - eps * c.x, h.y - eps * c.y};
    }
}
} // namespace
FinalBandStatus
DeviceBandSolver::solve_final_bands(xt::xarray<AccReal>& eigenvalues,
                                    FinalBandDestination out, double tolerance,
                                    int max_iter) {
    if (max_iter < 1 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_ || !out.coefficients || !out.residual_work
        || !out.device_norms
        || out.host_norms.size() != static_cast<std::size_t>(2 * n_bands_))
        throw std::invalid_argument(
            "final-band fresh solve binding/dimensions/budget");
    // Certify at `tolerance`; stop the solve with the shared CPU/CUDA margin
    // so the independent Hψ − εψ recheck is not decided by roundoff.
    solve(eigenvalues, max_iter,
          cpu::pw::internal::final_band_solve_target(tolerance), false, 0);
    return copy_final_bands(out, {eigenvalues.data(), eigenvalues.size()},
                            tolerance);
}
FinalBandStatus
DeviceBandSolver::copy_final_bands(FinalBandDestination out,
                                   std::span<const AccReal> eigenvalues,
                                   double tolerance) {
    if (!d_ritz_ || bound_k_ < 0 || out.expected_k != bound_k_ || out.ng != ng_
        || out.bands != n_bands_
        || eigenvalues.size() != static_cast<std::size_t>(n_bands_)
        || out.host_norms.size() != static_cast<std::size_t>(2 * n_bands_)
        || !out.coefficients || !out.residual_work || !out.device_norms)
        throw std::invalid_argument(
            "final-band destination or bound state mismatch");
    apply_h(d_ritz_, out.residual_work, n_bands_);
    for (int b = 0; b < n_bands_; ++b) {
        const auto offset = static_cast<std::size_t>(b) * ng_;
        final_residual_in_place<<<n_blocks(ng_), kBlock, 0, stream_>>>(
            out.residual_work + offset, d_ritz_ + offset, eigenvalues[b], ng_);
        ATV_CUDA_CHECK(cudaGetLastError());
        check_cublas(cublasDznrm2(blas_dev_, ng_, out.residual_work + offset, 1,
                                  out.device_norms + b),
                     "final residual");
        check_cublas(cublasDznrm2(blas_dev_, ng_, d_ritz_ + offset, 1,
                                  out.device_norms + n_bands_ + b),
                     "final norm");
    }
    ATV_CUDA_CHECK(cudaMemcpyAsync(out.host_norms.data(), out.device_norms,
                                   2 * n_bands_ * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    FinalBandStatus status;
    status.complete = true;
    for (int b = 0; b < n_bands_; ++b) {
        const double r = out.host_norms[b], n = out.host_norms[n_bands_ + b];
        status.max_residual_ha = std::max(status.max_residual_ha, r);
        status.max_normalization_error =
            std::max(status.max_normalization_error, std::abs(n - 1));
        status.complete = status.complete && std::isfinite(r)
                          && std::isfinite(n) && r < tolerance
                          && std::abs(n - 1) < 1e-8;
    }
    if (status.complete)
        ATV_CUDA_CHECK(cudaMemcpyAsync(out.coefficients, d_ritz_,
                                       static_cast<std::size_t>(ng_) * n_bands_
                                           * sizeof(cufftDoubleComplex),
                                       cudaMemcpyDeviceToDevice, stream_));
    return status;
}
} // namespace ATV::cuda::pw::internal
