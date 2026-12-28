/// @file cuda/scf/device_integrals.cu
/// @brief GPU molecular integral kernels — pure-s (W0–3) and s+p MD/OS (W4).
///
/// Pure-s: 1 thread / shell pair|quartet, F0 Boys, fused 1e.
/// s+p (l≤1): 1 thread / AO pair|quartet; OS overlap/kinetic; MD nuclear + ERI.
///
/// References:
///   Szabo & Ostlund, Modern Quantum Chemistry, Appendix A
///   Helgaker, Jørgensen, Olsen — MD recurrence
///   CPU twin: cpu/scf/native_integrals.cpp (overlap_prim_3d, eri_prim_md)

#include "atomiverse/core/gto.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/scf/device_integrals.cuh"
#include "atomiverse/cuda/scf/internal/dense_eri.h"
#include "atomiverse/cuda/scf/internal/eri_pair_order.cuh"
#include "atomiverse/cuda/scf/scf_workspace.cuh"
#include "internal/gto_primitives.cuh"
#include <atomiverse/cuda/device/compat/cub/cub.cuh>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda::scf
{
using namespace internal; // gto_primitives.cuh

namespace
{
// One lane owns both symmetric entries and reuses the three 1D
// overlap tables for all Cartesian moments. Raise the polynomial only.
__global__ void position_integrals(double* out, SCFWorkspace ws, const int* offsets)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= ws.n || j > i)
        return;
    const int a = ws.d_ao_shell[i];
    const int b = ws.d_ao_shell[j];
    int l[3];
    int r[3];
    cart_ang_device(ws.d_shell_L[a], ws.d_ao_cart[i], l);
    cart_ang_device(ws.d_shell_L[b], ws.d_ao_cart[j], r);
    const double* A = ws.d_shell_center + 3 * a;
    const double* B = ws.d_shell_center + 3 * b;
    double sum[3] = {};
    const int p_begin = offsets ? offsets[a] : a * ws.n_prim;
    const int p_end = offsets ? offsets[a + 1] : p_begin + ws.n_prim;
    const int q_begin = offsets ? offsets[b] : b * ws.n_prim;
    const int q_end = offsets ? offsets[b + 1] : q_begin + ws.n_prim;
    for (int p = p_begin; p < p_end; ++p)
    {
        for (int q = q_begin; q < q_end; ++q)
        {
            const double x = ws.d_shell_alpha[p];
            const double y = ws.d_shell_alpha[q];
            const double g = x + y;
            double s[3];
            double moment[3];
            for (int d = 0; d < 3; ++d)
            {
                double table[6 * 5]; // raised g against g
                const double delta = A[d] - B[d];
                const double base = sqrt(ATV::units::pi / g) * exp(-x * y / g * delta * delta);
                os_overlap_1d_device(-y * delta / g, x * delta / g, 0.5 / g, base, l[d] + 1, r[d], table);
                const int index = l[d] * (r[d] + 1) + r[d];
                s[d] = table[index];
                moment[d] = table[index + r[d] + 1] + A[d] * s[d];
            }
            const double c = ws.d_shell_coeff[p] * ws.d_shell_coeff[q];
            for (int d = 0; d < 3; ++d)
                sum[d] += c * moment[d] * s[(d + 1) % 3] * s[(d + 2) % 3];
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        double* axis = out + d * ws.n * ws.n;
        axis[i + ws.n * j] = axis[j + ws.n * i] = sum[d];
    }
}
} // namespace

void launch_position_integrals(double* moments, const SCFWorkspace& ws, const int* offsets, void* stream)
{
    const int blocks = (ws.n + 15) / 16;
    position_integrals<<<dim3(blocks, blocks), dim3(16, 16), 0, static_cast<cudaStream_t>(stream)>>>(moments, ws,
                                                                                                     offsets);
}

namespace
{
// ── Boys F0 test ──────────────────────────────────────────────────────

__global__ void boys_f0_test_kernel(const prec_t* x, prec_t* out, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < n; i += blockDim.x * gridDim.x)
        out[i] = ATV::boys_f0(x[i]);
}
} // namespace

void launch_boys_f0_test(const prec_t* d_x, prec_t* d_out, int n, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    int threads = cuda::kDefaultBlock;
    int blocks = cuda::grid_size(n, threads);
    boys_f0_test_kernel<<<blocks, threads, 0, s>>>(d_x, d_out, n);
}

namespace
{
// ── Pure-s kernels (Wave 0–3, kept for unit tests) ────────────────────

__global__ void compute_1e_kernel(prec_t* S, prec_t* T, prec_t* V, const prec_t* shell_alpha, const prec_t* shell_coeff,
                                  const prec_t* shell_centers, const int* atom_Z, const prec_t* atom_pos, int n,
                                  int n_prim, int natm)
{
    int n_pairs = n * (n + 1) / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    for (int pair = idx; pair < n_pairs; pair += blockDim.x * gridDim.x)
    {
        int si = static_cast<int>((-1.0 + sqrt(1.0 + 8.0 * pair)) * 0.5);
        int sj = pair - si * (si + 1) / 2;
        if (sj > si)
        {
            si++;
            sj = pair - si * (si + 1) / 2;
        }

        auto Ax = static_cast<work_t>(shell_centers[si * 3 + 0]);
        auto Ay = static_cast<work_t>(shell_centers[si * 3 + 1]);
        auto Az = static_cast<work_t>(shell_centers[si * 3 + 2]);
        auto Bx = static_cast<work_t>(shell_centers[sj * 3 + 0]);
        auto By = static_cast<work_t>(shell_centers[sj * 3 + 1]);
        auto Bz = static_cast<work_t>(shell_centers[sj * 3 + 2]);
        work_t R2 = dist2_device(Ax, Ay, Az, Bx, By, Bz);

        work_t acc_S = 0;
        work_t acc_T = 0;
        work_t acc_V = 0;
        for (int p = 0; p < n_prim; ++p)
        {
            auto alpha_p = static_cast<work_t>(shell_alpha[si * n_prim + p]);
            auto c_p = static_cast<work_t>(shell_coeff[si * n_prim + p]);
            for (int q = 0; q < n_prim; ++q)
            {
                auto alpha_q = static_cast<work_t>(shell_alpha[sj * n_prim + q]);
                auto c_q = static_cast<work_t>(shell_coeff[sj * n_prim + q]);
                work_t c_pq = c_p * c_q;
                work_t gamma = alpha_p + alpha_q;
                work_t mu = alpha_p * alpha_q / gamma;
                work_t K_AB = exp(-mu * R2);
                work_t pig = static_cast<work_t>(ATV::units::pi) / gamma;
                work_t S_pq = pig * sqrt(pig) * K_AB;
                acc_S += c_pq * S_pq;
                acc_T += c_pq * mu * (static_cast<work_t>(3) - static_cast<work_t>(2) * mu * R2) * S_pq;
                work_t inv_gamma = static_cast<work_t>(1) / gamma;
                work_t Px = (alpha_p * Ax + alpha_q * Bx) * inv_gamma;
                work_t Py = (alpha_p * Ay + alpha_q * By) * inv_gamma;
                work_t Pz = (alpha_p * Az + alpha_q * Bz) * inv_gamma;
                work_t v_prefactor =
                    c_pq * static_cast<work_t>(2) * static_cast<work_t>(ATV::units::pi) * inv_gamma * K_AB;
                for (int a = 0; a < natm; ++a)
                {
                    auto Cx = static_cast<work_t>(atom_pos[a * 3 + 0]);
                    auto Cy = static_cast<work_t>(atom_pos[a * 3 + 1]);
                    auto Cz = static_cast<work_t>(atom_pos[a * 3 + 2]);
                    work_t PC2 = dist2_device(Px, Py, Pz, Cx, Cy, Cz);
                    acc_V += v_prefactor * static_cast<work_t>(-atom_Z[a]) * ATV::boys_f0(gamma * PC2);
                }
            }
        }
        int ij = si + sj * n;
        int ji = sj + si * n;
        S[ij] = acc_S;
        T[ij] = acc_T;
        V[ij] = acc_V;
        if (si != sj)
        {
            S[ji] = acc_S;
            T[ji] = acc_T;
            V[ji] = acc_V;
        }
    }
}
} // namespace

void launch_1e_integrals(prec_t* S, prec_t* T, prec_t* V, const prec_t* shell_alpha, const prec_t* shell_coeff,
                         const prec_t* shell_centers, const int* atom_Z, const prec_t* atom_pos, int n_shells,
                         int n_prim, int natm, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    int n_pairs = n_shells * (n_shells + 1) / 2;
    int threads = cuda::kDefaultBlock;
    int blocks = cuda::grid_size(n_pairs, threads);
    compute_1e_kernel<<<blocks, threads, 0, s>>>(S, T, V, shell_alpha, shell_coeff, shell_centers, atom_Z, atom_pos,
                                                 n_shells, n_prim, natm);
}

namespace
{
// Wave 7: register-heavy MD/Boys ERI — launch_bounds asks for ≥2 resident
// blocks/SM (choose-launch-configuration). Grid-stride loop below keeps
// work covered when occupancy caps the active grid.
__global__ void __launch_bounds__(256, 2)
    compute_eri_kernel(prec_t* ERI, const prec_t* shell_alpha, const prec_t* shell_coeff, const prec_t* shell_centers,
                       int n, int n_prim)
{
    int n4 = n * n * n * n;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int q_idx = idx; q_idx < n4; q_idx += blockDim.x * gridDim.x)
    {
        int sl = q_idx / (n * n * n);
        int rem = q_idx % (n * n * n);
        int sk = rem / (n * n);
        rem = rem % (n * n);
        int sj = rem / n;
        int si = rem % n;

        auto Ax = static_cast<work_t>(shell_centers[si * 3]);
        auto Ay = static_cast<work_t>(shell_centers[si * 3 + 1]);
        auto Az = static_cast<work_t>(shell_centers[si * 3 + 2]);
        auto Bx = static_cast<work_t>(shell_centers[sj * 3]);
        auto By = static_cast<work_t>(shell_centers[sj * 3 + 1]);
        auto Bz = static_cast<work_t>(shell_centers[sj * 3 + 2]);
        auto Cx = static_cast<work_t>(shell_centers[sk * 3]);
        auto Cy = static_cast<work_t>(shell_centers[sk * 3 + 1]);
        auto Cz = static_cast<work_t>(shell_centers[sk * 3 + 2]);
        auto Dx = static_cast<work_t>(shell_centers[sl * 3]);
        auto Dy = static_cast<work_t>(shell_centers[sl * 3 + 1]);
        auto Dz = static_cast<work_t>(shell_centers[sl * 3 + 2]);
        work_t R2_AB = dist2_device(Ax, Ay, Az, Bx, By, Bz);
        work_t R2_CD = dist2_device(Cx, Cy, Cz, Dx, Dy, Dz);
        work_t result = 0;
        for (int p = 0; p < n_prim; ++p)
        {
            auto a_p = static_cast<work_t>(shell_alpha[si * n_prim + p]);
            auto c_p = static_cast<work_t>(shell_coeff[si * n_prim + p]);
            for (int q = 0; q < n_prim; ++q)
            {
                auto a_q = static_cast<work_t>(shell_alpha[sj * n_prim + q]);
                auto c_q = static_cast<work_t>(shell_coeff[sj * n_prim + q]);
                work_t gamma1 = a_p + a_q;
                work_t mu1 = a_p * a_q / gamma1;
                work_t K_AB = exp(-mu1 * R2_AB);
                work_t inv_g1 = static_cast<work_t>(1) / gamma1;
                work_t Px = (a_p * Ax + a_q * Bx) * inv_g1;
                work_t Py = (a_p * Ay + a_q * By) * inv_g1;
                work_t Pz = (a_p * Az + a_q * Bz) * inv_g1;
                for (int r = 0; r < n_prim; ++r)
                {
                    auto a_r = static_cast<work_t>(shell_alpha[sk * n_prim + r]);
                    auto c_r = static_cast<work_t>(shell_coeff[sk * n_prim + r]);
                    for (int s = 0; s < n_prim; ++s)
                    {
                        auto a_s = static_cast<work_t>(shell_alpha[sl * n_prim + s]);
                        auto c_s = static_cast<work_t>(shell_coeff[sl * n_prim + s]);
                        work_t gamma2 = a_r + a_s;
                        work_t mu2 = a_r * a_s / gamma2;
                        work_t K_CD = exp(-mu2 * R2_CD);
                        work_t inv_g2 = static_cast<work_t>(1) / gamma2;
                        work_t Qx = (a_r * Cx + a_s * Dx) * inv_g2;
                        work_t Qy = (a_r * Cy + a_s * Dy) * inv_g2;
                        work_t Qz = (a_r * Cz + a_s * Dz) * inv_g2;
                        work_t rho = gamma1 * gamma2 / (gamma1 + gamma2);
                        work_t PQ2 = dist2_device(Px, Py, Pz, Qx, Qy, Qz);
                        auto pi_val = static_cast<work_t>(ATV::units::pi);
                        result += c_p * c_q * c_r * c_s * static_cast<work_t>(2) * pi_val * pi_val * sqrt(pi_val) /
                                  (gamma1 * gamma2 * sqrt(gamma1 + gamma2)) * K_AB * K_CD * ATV::boys_f0(rho * PQ2);
                    }
                }
            }
        }
        ERI[q_idx] = result;
    }
}
} // namespace

void launch_eri(prec_t* ERI, const prec_t* shell_alpha, const prec_t* shell_coeff, const prec_t* shell_centers,
                int n_shells, int n_prim, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    const int n4 = n_shells * n_shells * n_shells * n_shells;
    constexpr int threads = cuda::kDefaultBlock;
    // Occupancy-capped grid + grid-stride in the kernel (skill: choose-launch).
    int blocks_per_sm = 0;
    ATV_CUDA_CHECK(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, compute_eri_kernel, threads, /*dynSmem=*/0));
    int sm_count = 0;
    ATV_CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
    const int cover = cuda::grid_size(n4, threads);
    const int occ_cap = (blocks_per_sm > 0 && sm_count > 0) ? blocks_per_sm * sm_count : cover;
    // Prefer full cover for small tensors; cap to a few waves over occupancy
    // so large n^4 does not flood the launch queue.
    const int blocks = (cover <= occ_cap) ? cover : ((occ_cap * 4 < cover) ? occ_cap * 4 : cover);
    compute_eri_kernel<<<blocks, threads, 0, s>>>(ERI, shell_alpha, shell_coeff, shell_centers, n_shells, n_prim);
}

namespace
{
// ── Wave 4: s+p AO-indexed kernels ────────────────────────────────────

__global__ void compute_1e_sp_kernel_full(prec_t* S, prec_t* T, prec_t* V, const prec_t* shell_alpha,
                                          const prec_t* shell_coeff, const prec_t* shell_centers, const int* shell_L,
                                          const int* ao_shell, const int* ao_cart, const int* atom_Z,
                                          const prec_t* atom_pos, int n_ao, int n_prim, int natm)
{
    const int n_pairs = n_ao * (n_ao + 1) / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int pair = idx; pair < n_pairs; pair += blockDim.x * gridDim.x)
    {
        int mu = static_cast<int>((-1.0 + sqrt(1.0 + 8.0 * pair)) * 0.5);
        int nu = pair - mu * (mu + 1) / 2;
        if (nu > mu)
        {
            ++mu;
            nu = pair - mu * (mu + 1) / 2;
        }

        const int si = ao_shell[mu];
        const int sj = ao_shell[nu];
        int a_ang[3];
        int b_ang[3];
        cart_ang_device(shell_L[si], ao_cart[mu], a_ang);
        cart_ang_device(shell_L[sj], ao_cart[nu], b_ang);

        work_t A[3] = {static_cast<work_t>(shell_centers[si * 3 + 0]), static_cast<work_t>(shell_centers[si * 3 + 1]),
                       static_cast<work_t>(shell_centers[si * 3 + 2])};
        work_t B[3] = {static_cast<work_t>(shell_centers[sj * 3 + 0]), static_cast<work_t>(shell_centers[sj * 3 + 1]),
                       static_cast<work_t>(shell_centers[sj * 3 + 2])};

        work_t acc_S = 0;
        work_t acc_T = 0;
        work_t acc_V = 0;
        for (int p = 0; p < n_prim; ++p)
        {
            auto alpha_p = static_cast<work_t>(shell_alpha[si * n_prim + p]);
            auto c_p = static_cast<work_t>(shell_coeff[si * n_prim + p]);
            for (int q = 0; q < n_prim; ++q)
            {
                auto alpha_q = static_cast<work_t>(shell_alpha[sj * n_prim + q]);
                auto c_q = static_cast<work_t>(shell_coeff[sj * n_prim + q]);
                work_t c_pq = c_p * c_q;

                acc_S += c_pq * overlap_prim_3d_device(a_ang, b_ang, alpha_p, A, alpha_q, B);
                acc_T += c_pq * kinetic_prim_3d_device(a_ang, b_ang, alpha_p, A, alpha_q, B);

                const work_t gamma = alpha_p + alpha_q;
                const work_t mu_ab = alpha_p * alpha_q / gamma;
                work_t R2 = dist2_device(A[0], A[1], A[2], B[0], B[1], B[2]);
                work_t K_AB = exp(-mu_ab * R2);
                work_t inv_g = static_cast<work_t>(1) / gamma;
                work_t PA[3];
                work_t PB[3];
                work_t P[3];
                for (int d = 0; d < 3; ++d)
                {
                    P[d] = (alpha_p * A[d] + alpha_q * B[d]) * inv_g;
                    PA[d] = P[d] - A[d];
                    PB[d] = P[d] - B[d];
                }
                for (int a = 0; a < natm; ++a)
                {
                    work_t Cpos[3] = {static_cast<work_t>(atom_pos[a * 3 + 0]),
                                      static_cast<work_t>(atom_pos[a * 3 + 1]),
                                      static_cast<work_t>(atom_pos[a * 3 + 2])};
                    work_t PC[3] = {P[0] - Cpos[0], P[1] - Cpos[1], P[2] - Cpos[2]};
                    acc_V += c_pq * static_cast<work_t>(-atom_Z[a]) *
                             nuclear_prim_device(a_ang, b_ang, gamma, PA, PB, PC, K_AB);
                }
            }
        }

        int ij = mu + nu * n_ao;
        int ji = nu + mu * n_ao;
        S[ij] = acc_S;
        T[ij] = acc_T;
        V[ij] = acc_V;
        if (mu != nu)
        {
            S[ji] = acc_S;
            T[ji] = acc_T;
            V[ji] = acc_V;
        }
    }
}
} // namespace

void launch_1e_integrals_sp(double* S, double* T, double* V, const double* shell_alpha, const double* shell_coeff,
                            const double* shell_centers, const int* shell_L, const int* /*shell_ao_start*/,
                            const int* ao_shell, const int* ao_cart, const int* atom_Z, const double* atom_pos,
                            int /*n_shells*/, int n_ao, int n_prim, int natm, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    int n_pairs = n_ao * (n_ao + 1) / 2;
    int threads = cuda::kDefaultBlock;
    int blocks = cuda::grid_size(n_pairs, threads);
    compute_1e_sp_kernel_full<<<blocks, threads, 0, s>>>(S, T, V, shell_alpha, shell_coeff, shell_centers, shell_L,
                                                         ao_shell, ao_cart, atom_Z, atom_pos, n_ao, n_prim, natm);
}

namespace
{
// MINAO setup: one warp owns a variable-length radial contraction. Its
// primitive-pair self-overlap reduction shares the existing OS primitive.
// Tables contain s/p only; cart=0 matches the CPU normalization convention.
__global__ void normalize_minao_sp_kernel(const double* alpha, double* coefficient, const int* offset,
                                          const int* angular, int n_contractions, int* bad)
{
    const int lane = static_cast<int>(threadIdx.x) & (warp::kSubgroupSize - 1);
    const int shell =
        static_cast<int>(blockIdx.x * (blockDim.x / warp::kSubgroupSize) + threadIdx.x / warp::kSubgroupSize);
    if (shell >= n_contractions)
        return;
    const int begin = offset[shell];
    const int np = offset[shell + 1] - begin;
    for (int p = lane; p < np; p += warp::kSubgroupSize)
    {
        const double a = alpha[begin + p];
        const double norm = angular[shell] == 0 ? ATV::phys_norm_s(a) : ATV::phys_norm_p(a);
        coefficient[begin + p] *= norm;
    }
    warp::sync();
    int ang[3];
    cart_ang_device(angular[shell], 0, ang);
    const work_t origin[3] = {0, 0, 0};
    double self = 0;
    for (int pq = lane; pq < np * np; pq += warp::kSubgroupSize)
    {
        const int p = begin + pq / np;
        const int q = begin + pq % np;
        self += coefficient[p] * coefficient[q] * overlap_prim_3d_device(ang, ang, alpha[p], origin, alpha[q], origin);
    }
    for (int delta = warp::kSubgroupSize / 2; delta > 0; delta /= 2)
        self += warp::shuffle_down(self, delta);
    self = warp::shuffle(self, 0);
    if (!(self > 0) || !isfinite(self))
    {
        if (lane == 0)
            atomicExch(bad, 1);
        return;
    }
    const double inverse_norm = 1.0 / sqrt(self);
    for (int p = lane; p < np; p += warp::kSubgroupSize)
        coefficient[begin + p] *= inverse_norm;
}
} // namespace

void launch_normalize_minao_sp(const double* alpha, double* coefficient, const int* offset, const int* angular,
                               int n_contractions, int* bad, void* stream)
{
    constexpr int threads = 128;
    const int blocks = cuda::grid_size(n_contractions, threads / warp::kSubgroupSize);
    normalize_minao_sp_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(alpha, coefficient, offset,
                                                                                         angular, n_contractions, bad);
}

namespace
{
// Each thread contracts one target--MINAO AO pair (at most 3*14 primitives
// for current tables). Consecutive threads publish consecutive target rows.
__global__ void overlap_minao_sp_kernel(double* B, const double* target_alpha, const double* target_coefficient,
                                        const double* target_centers, const int* target_angular,
                                        const int* target_ao_shell, const int* target_ao_cart, int n_ao,
                                        int target_n_prim, const double* minao_alpha, const double* minao_coefficient,
                                        const int* minao_offset, const int* minao_angular, const int* minao_atom,
                                        const int* minao_ao_shell, const int* minao_ao_cart, int n_minao,
                                        const double* atom_pos)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_ao * n_minao)
        return;
    const int mu = idx % n_ao;
    const int j = idx / n_ao;
    const int si = target_ao_shell[mu];
    const int sj = minao_ao_shell[j];
    int aa[3];
    int bb[3];
    cart_ang_device(target_angular[si], target_ao_cart[mu], aa);
    cart_ang_device(minao_angular[sj], minao_ao_cart[j], bb);
    const int atom = minao_atom[sj];
    const work_t A[3] = {target_centers[si * 3], target_centers[si * 3 + 1], target_centers[si * 3 + 2]};
    const work_t C[3] = {atom_pos[atom * 3], atom_pos[atom * 3 + 1], atom_pos[atom * 3 + 2]};
    work_t value = 0;
    for (int p = 0; p < target_n_prim; ++p)
    {
        const int k = si * target_n_prim + p;
        for (int q = minao_offset[sj]; q < minao_offset[sj + 1]; ++q)
        {
            value += target_coefficient[k] * minao_coefficient[q] *
                     overlap_prim_3d_device(aa, bb, target_alpha[k], A, minao_alpha[q], C);
        }
    }
    B[idx] = value;
}
} // namespace

void launch_overlap_minao_sp(double* B, const double* target_alpha, const double* target_coefficient,
                             const double* target_centers, const int* target_angular, const int* target_ao_shell,
                             const int* target_ao_cart, int n_ao, int target_n_prim, const double* minao_alpha,
                             const double* minao_coefficient, const int* minao_offset, const int* minao_angular,
                             const int* minao_atom, const int* minao_ao_shell, const int* minao_ao_cart, int n_minao,
                             const double* atom_pos, void* stream)
{
    constexpr int threads = 128;
    overlap_minao_sp_kernel<<<cuda::grid_size(n_ao * n_minao, threads), threads, 0,
                              static_cast<cudaStream_t>(stream)>>>(
        B, target_alpha, target_coefficient, target_centers, target_angular, target_ao_shell, target_ao_cart, n_ao,
        target_n_prim, minao_alpha, minao_coefficient, minao_offset, minao_angular, minao_atom, minao_ao_shell,
        minao_ao_cart, n_minao, atom_pos);
}

namespace
{
constexpr work_t kEriUnderflow = 840;
// For the bounded s/p domain below, the coefficient-weighted primitive
// is below 1e-32 Ha past this decay (see the NPA reference derivation).
constexpr work_t kSpDecay = 180;

// Group pairs with the same Cartesian recurrence and similar Gaussian
// attenuation. The key affects scheduling only, never integral screening.
__global__ void eri_pair_keys(double* keys, int* pairs, double* bounds, const double* alpha, const double* coeff,
                              const double* centers, const int* shell_L, const int* ao_shell, const int* ao_cart, int n,
                              int np)
{
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= n * n)
        return;
    const int i = pair % n;
    const int j = pair / n;
    if (i > j)
        return;
    const int a = ao_shell[i];
    const int b = ao_shell[j];
    const int kind = 4 * (shell_L[a] + ao_cart[i]) + shell_L[b] + ao_cart[j];
    const double* A = centers + 3 * a;
    const double* B = centers + 3 * b;
    const double distance2 = dist2_device(A[0], A[1], A[2], B[0], B[1], B[2]);
    // Bound the absolute Cartesian factors by widening each product
    // Gaussian once. Store the largest log prefactor across primitives
    // (derivation in the NPA reference). Negative values select the
    // underflow-only or unrestricted arithmetic domains.
    bool screen = true;
    bool bounded = true;
    for (int d = 0; d < 3; ++d)
    {
        screen = screen && fabs(A[d]) <= 1e4 && fabs(B[d]) <= 1e4;
        bounded = bounded && fabs(A[d]) <= 1e10 && fabs(B[d]) <= 1e10;
    }
    const int shells[] = {a, b};
    for (int k = 0; k < np; ++k)
    {
        for (int shell : shells)
        {
            const int t = shell * np + k;
            screen = screen && alpha[t] >= 1e-4 && alpha[t] <= 1e4 && fabs(coeff[t]) <= 1e4;
            bounded = bounded && alpha[t] >= 1e-10 && alpha[t] <= 1e10 && fabs(coeff[t]) <= 1e10;
        }
    }
    double scale = 1;
    // Group lanes that enter the same primitive loops. Each fractional
    // bit predicts whether one primitive pair can survive on its own.
    // Rounding a long key only merges scheduling groups. Break ties by
    // attenuation so that similar combined exponents stay together.
    double key = kind;
    double bit = 0.5;
    double work = 0;
    for (int p = 0; p < np; ++p)
    {
        for (int q = 0; q < np; ++q)
        {
            const double ap = alpha[a * np + p];
            const double aq = alpha[b * np + q];
            const double decay = ap * aq / (ap + aq) * distance2;
            if (screen)
            {
                const double g = ap + aq;
                const double radius = sqrt(distance2) + rsqrt(g);
                double factor = 16 * fabs(coeff[a * np + p] * coeff[b * np + q]) / (g * sqrt(sqrt(g)));
                for (int l = 0; l < shell_L[a] + shell_L[b]; ++l)
                    factor *= radius;
                scale = fmax(scale, factor);
            }
            if (decay >= 0 && decay <= kSpDecay)
            {
                key += bit;
                work += 1 - decay / kSpDecay;
            }
            bit *= 0.5;
        }
    }
    const int index = j * (j + 1) / 2 + i;
    keys[index] = key + bit * work / (np * np);
    pairs[index] = pair;
    bounds[pair] = screen ? log(scale) : (bounded ? -1.0 : -2.0);
}

constexpr int ket_width = 2;
constexpr int bra_width = cuda::kDefaultBlock / ket_width;

// Component planes let adjacent lanes read adjacent bra products and
// broadcast a single ket product to the whole warp.
template <int size>
struct SpProducts
{
    work_t gamma[size], inv2g[size], decay[size], attenuation[size];
    work_t center[3][size], left[3][size], right[3][size];

    __device__ void store(int i, const SpProduct& p)
    {
        gamma[i] = p.gamma;
        inv2g[i] = p.inv2g;
        decay[i] = p.decay;
        attenuation[i] = p.attenuation;
        for (int d = 0; d < 3; ++d)
        {
            center[d][i] = p.center[d];
            left[d][i] = p.left[d];
            right[d][i] = p.right[d];
        }
    }

    __device__ SpProduct load(int i) const
    {
        SpProduct p{gamma[i], inv2g[i], decay[i], attenuation[i]};
        for (int d = 0; d < 3; ++d)
        {
            p.center[d] = center[d][i];
            p.left[d] = left[d][i];
            p.right[d] = right[d][i];
        }
        return p;
    }
};

__global__ void __launch_bounds__(256, 2)
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over a quartet of orbitals
    compute_eri_sp_kernel(prec_t* ERI, const prec_t* shell_alpha, const prec_t* shell_coeff,
                          const prec_t* shell_centers, const int* shell_L, const int* ao_shell, const int* ao_cart,
                          int n_ao, int n_prim, const int* sorted, const double* pair_bounds)
{
    const int first_bra = blockIdx.x * bra_width;
    const int first_ket = blockIdx.y * ket_width;
    if (first_bra >= first_ket + ket_width)
        return;

    const int pairs = n_ao * (n_ao + 1) / 2;
    const int lane = threadIdx.x;
    const int x = lane % bra_width;
    const int y = lane / bra_width;
    // The setup sort groups Cartesian components across tile boundaries.
    // Mask padded lanes only after all shared-product barriers.
    const auto decode = [&](int pair) {
        const int ao = sorted[pair];
        return make_int2(ao % n_ao, ao / n_ao);
    };
    const int bra = first_bra + x;
    const int ket = first_ket + y;
    const bool valid = bra <= ket && ket < pairs;
    const int2 ab = decode(bra < pairs ? bra : 0);
    const int2 cd = decode(ket < pairs ? ket : 0);
    const int mu = ab.x;
    const int nu = ab.y;
    const int lam = cd.x;
    const int sig = cd.y;
    const int sa = ao_shell[mu];
    const int sb = ao_shell[nu];
    const int sc = ao_shell[lam];
    const int sd = ao_shell[sig];
    int a_ang[3];
    int b_ang[3];
    int c_ang[3];
    int d_ang[3];
    cart_ang_device(shell_L[sa], ao_cart[mu], a_ang);
    cart_ang_device(shell_L[sb], ao_cart[nu], b_ang);
    cart_ang_device(shell_L[sc], ao_cart[lam], c_ang);
    cart_ang_device(shell_L[sd], ao_cart[sig], d_ang);

    const auto product = [&](int i, int j, int k) {
        return sp_product(shell_alpha[i * n_prim + k / n_prim], shell_centers + 3 * i,
                          shell_alpha[j * n_prim + k % n_prim], shell_centers + 3 * j);
    };
    // Reserve 1/16 of each exponent to absorb a possible p factor.
    // The bound is the AM-GM inequality.
    const auto shell_bound = [&](int shell) {
        for (int d = 0; d < 3; ++d)
        {
            if (!(fabs(shell_centers[3 * shell + d]) <= 1e10))
                return static_cast<work_t>(INFINITY);
        }
        work_t sum = 0;
        for (int i = 0; i < n_prim; ++i)
        {
            const int k = shell * n_prim + i;
            const work_t alpha = shell_alpha[k];
            const work_t coeff = fabs(shell_coeff[k]);
            if (!(alpha >= 1e-10 && alpha <= 1e10 && coeff <= 1e20))
                return static_cast<work_t>(INFINITY);
            const work_t angular = shell_L[shell] ? sqrt(8 / alpha) : 1;
            sum += coeff * angular * pow(alpha, -0.625);
        }
        return sum;
    };

    constexpr int capacity = 16;
    __shared__ SpProducts<ket_width * capacity> kets;
    __shared__ work_t bounds[2][bra_width + ket_width];
    const int count = n_prim * n_prim;
    if (x < capacity && x < count && ket < pairs)
        kets.store(y * capacity + x, product(sc, sd, x));
    if (lane < bra_width + ket_width)
    {
        const bool row = lane < bra_width;
        const int2 pair = row ? ab : decode(min(first_ket + x, pairs - 1));
        bounds[0][lane] = shell_bound(ao_shell[pair.x]);
        bounds[1][lane] = shell_bound(ao_shell[pair.y]);
    }
    __syncthreads();
    const work_t bound = 6 * bounds[0][x] * bounds[1][x] * bounds[0][bra_width + y] * bounds[1][bra_width + y];
    work_t cutoff = isfinite(bound) ? log(1e29 * bound) * (16.0 / 15.0) : INFINITY;

    const double left = pair_bounds[mu + n_ao * nu];
    const double right = pair_bounds[lam + n_ao * sig];
    if (left >= -1 && right >= -1)
        cutoff = fmin(cutoff, left >= 0 && right >= 0 ? fmin(kSpDecay, 75 + left + right) : kEriUnderflow);

    // Stream one bra product per lane. Each row supplies a different
    // primitive to both rows, even when its own quartet is masked out.
    __shared__ SpProducts<cuda::kDefaultBlock> bras;
    work_t result = 0;
    for (int base = 0; base < count; base += ket_width)
    {
        if (bra < pairs && base + y < count)
            bras.store(lane, product(sa, sb, base + y));
        __syncthreads();
        if (valid)
        {
            for (int i = base; i < min(base + ket_width, count); ++i)
            {
                const auto p = bras.load((i - base) * bra_width + x);
                if (p.decay > cutoff)
                    continue;
                const work_t weight = shell_coeff[sa * n_prim + i / n_prim] * shell_coeff[sb * n_prim + i % n_prim];
                for (int j = 0; j < count; ++j)
                {
                    const auto q = j < capacity ? kets.load(y * capacity + j) : product(sc, sd, j);
                    if (p.decay + q.decay > cutoff)
                        continue;
                    result += weight * shell_coeff[sc * n_prim + j / n_prim] * shell_coeff[sd * n_prim + j % n_prim] *
                              eri_prim_md_device<false>(a_ang, b_ang, c_ang, d_ang, p, q);
                }
            }
        }
        __syncthreads();
    }
    if (!valid)
        return;
    const int n2 = n_ao * n_ao;
    const int n3 = n2 * n_ao;
    ERI[mu + nu * n_ao + lam * n2 + sig * n3] = result;
    ERI[nu + mu * n_ao + lam * n2 + sig * n3] = result;
    ERI[mu + nu * n_ao + sig * n2 + lam * n3] = result;
    ERI[nu + mu * n_ao + sig * n2 + lam * n3] = result;
    ERI[lam + sig * n_ao + mu * n2 + nu * n3] = result;
    ERI[sig + lam * n_ao + mu * n2 + nu * n3] = result;
    ERI[lam + sig * n_ao + nu * n2 + mu * n3] = result;
    ERI[sig + lam * n_ao + nu * n2 + mu * n3] = result;
}
} // namespace

void internal::EriPairOrder::reserve(void* stream)
{
    if (scratch)
        return;
    double* key = nullptr;
    int* pair = nullptr;
    void* temp = nullptr;
    ATV_CUDA_CHECK(device_malloc(&key, (2 * capacity + max_ao * max_ao) * sizeof(double)));
    keys.reset(key);
    ATV_CUDA_CHECK(device_malloc(&pair, 2 * capacity * sizeof(int)));
    indices.reset(pair);
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, key, key + capacity, pair, pair + capacity, capacity,
                                                   0, 64, static_cast<cudaStream_t>(stream)));
    ATV_CUDA_CHECK(device_malloc(&temp, bytes));
    scratch.reset(temp);
}

void launch_eri_sp(internal::EriPairOrder& order, double* ERI, const double* shell_alpha, const double* shell_coeff,
                   const double* shell_centers, const int* shell_L, const int* /*shell_ao_start*/, const int* ao_shell,
                   const int* ao_cart, int /*n_shells*/, int n_ao, int n_prim, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    const int count = n_ao * (n_ao + 1) / 2;
    constexpr int threads = cuda::kDefaultBlock;
    if (!order.scratch || n_ao > ATV::cuda::scf::internal::EriPairOrder::max_ao)
        throw std::logic_error("ERI pair storage missing or too small");
    auto* keys = order.keys.get();
    auto* pairs = order.indices.get();
    auto* bounds = keys + 2 * count;
    eri_pair_keys<<<cuda::grid_size(n_ao * n_ao, threads), threads, 0, s>>>(
        keys, pairs, bounds, shell_alpha, shell_coeff, shell_centers, shell_L, ao_shell, ao_cart, n_ao, n_prim);
    ATV_CUDA_CHECK(cudaGetLastError());
    std::size_t bytes = order.bytes;
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(order.scratch.get(), bytes, keys, keys + count, pairs, pairs + count,
                                                   count, 0, 64, s));
    const dim3 blocks(cuda::grid_size(count, bra_width), cuda::grid_size(count, ket_width));
    compute_eri_sp_kernel<<<blocks, threads, 0, s>>>(ERI, shell_alpha, shell_coeff, shell_centers, shell_L, ao_shell,
                                                     ao_cart, n_ao, n_prim, pairs + count, bounds);
    ATV_CUDA_CHECK(cudaGetLastError());
}

namespace
{
enum class EriPass
{
    Diagonal,
    OffDiagonal
};

// Wave 7: s/p ERI is register-heavy (MD raise to d, nested 4-prim loops).
// __launch_bounds__(256, 2) targets ≥2 blocks/SM occupancy.
__global__ void __launch_bounds__(256, 2)
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over a quartet of orbitals
    response_eri_sp_kernel(prec_t* ERI, const prec_t* shell_alpha, const prec_t* shell_coeff,
                           const prec_t* shell_centers, const int* shell_L, const int* ao_shell, const int* ao_cart,
                           int n_ao, int n_prim, EriPass pass)
{
    const int pairs = n_ao * n_ao;
    const int count = pass == EriPass::Diagonal ? pairs : pairs * pairs;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned item = idx; item < static_cast<unsigned>(count); item += blockDim.x * gridDim.x)
    {
        const int q = pass == EriPass::Diagonal ? item * (pairs + 1) : item;
        int sig = q / (n_ao * n_ao * n_ao);
        int rem = q % (n_ao * n_ao * n_ao);
        int lam = rem / (n_ao * n_ao);
        rem = rem % (n_ao * n_ao);
        // Traverse diagonals so nearby lanes tend to have similar pair
        // distances and take the same Gaussian screening branches.
        const int mu = rem % n_ao;
        const int nu = pass == EriPass::Diagonal ? sig : mu + rem / n_ao;
        if (nu >= n_ao)
            continue;

        // One owner per real-AO Coulomb symmetry orbit. All eight writes
        // below belong to this owner, including coincident-index cases.
        if (lam > sig || nu * (nu + 1) / 2 + mu > sig * (sig + 1) / 2 + lam)
            continue;
        if (pass == EriPass::OffDiagonal)
        {
            const int bra = mu + nu * n_ao;
            const int ket = lam + sig * n_ao;
            // The first pass owns every permutation of the diagonal.
            // Schwarz squared bounds the quartet without a square root.
            if (bra == ket)
                continue;
            const auto a = ERI[bra * (pairs + 1)];
            const auto b = ERI[ket * (pairs + 1)];
            if (a >= 0 && b >= 0 && a * b < 1e-32)
                continue;
        }
        const int sa = ao_shell[mu];
        const int sb = ao_shell[nu];
        const int sc = ao_shell[lam];
        const int sd = ao_shell[sig];
        int a_ang[3];
        int b_ang[3];
        int c_ang[3];
        int d_ang[3];
        cart_ang_device(shell_L[sa], ao_cart[mu], a_ang);
        cart_ang_device(shell_L[sb], ao_cart[nu], b_ang);
        cart_ang_device(shell_L[sc], ao_cart[lam], c_ang);
        cart_ang_device(shell_L[sd], ao_cart[sig], d_ang);

        work_t A[3] = {static_cast<work_t>(shell_centers[sa * 3 + 0]), static_cast<work_t>(shell_centers[sa * 3 + 1]),
                       static_cast<work_t>(shell_centers[sa * 3 + 2])};
        work_t B[3] = {static_cast<work_t>(shell_centers[sb * 3 + 0]), static_cast<work_t>(shell_centers[sb * 3 + 1]),
                       static_cast<work_t>(shell_centers[sb * 3 + 2])};
        work_t C[3] = {static_cast<work_t>(shell_centers[sc * 3 + 0]), static_cast<work_t>(shell_centers[sc * 3 + 1]),
                       static_cast<work_t>(shell_centers[sc * 3 + 2])};
        work_t D[3] = {static_cast<work_t>(shell_centers[sd * 3 + 0]), static_cast<work_t>(shell_centers[sd * 3 + 1]),
                       static_cast<work_t>(shell_centers[sd * 3 + 2])};

        work_t result = 0;
        // Tiny self-integrals must survive to bound the second pass.
        // A Gaussian pair factor exp(-ab R²/(a+b)) rounds to zero
        // beyond 750 in FP64. The reduced exponent increases with either
        // exponent, so the most diffuse pair bounds the whole contraction.
        // Stay inside eri_prim_md_device's finite domain (centres and
        // inverse widths below 1e16), including finite coefficient products.
        bool bounded = true;
        work_t diffuse[4];
        const int shells[] = {sa, sb, sc, sd};
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int shell = shells[k];
            for (int d = 0; d < 3; ++d)
                bounded = bounded && fabs(shell_centers[3 * shell + d]) <= 1e12;
            diffuse[k] = 1e12;
            for (int p = 0; p < n_prim; ++p)
            {
                const int i = shell * n_prim + p;
                const work_t a = shell_alpha[i];
                bounded = bounded && a >= 1e-12 && a <= 1e12 && fabs(shell_coeff[i]) <= 1e12;
                diffuse[k] = fmin(diffuse[k], a);
            }
        }
        const auto vanishes = [bounded](work_t a, work_t b, work_t r2) {
            return bounded && a * b * r2 > 750 * (a + b);
        };
        const auto ab = dist2_device(A[0], A[1], A[2], B[0], B[1], B[2]);
        const auto cd = dist2_device(C[0], C[1], C[2], D[0], D[1], D[2]);
        if (!vanishes(diffuse[0], diffuse[1], ab) && !vanishes(diffuse[2], diffuse[3], cd))
        {
            for (int p = 0; p < n_prim; ++p)
            {
                auto ap = static_cast<work_t>(shell_alpha[sa * n_prim + p]);
                auto cp = static_cast<work_t>(shell_coeff[sa * n_prim + p]);
                for (int qq = 0; qq < n_prim; ++qq)
                {
                    auto aq = static_cast<work_t>(shell_alpha[sb * n_prim + qq]);
                    auto cq = static_cast<work_t>(shell_coeff[sb * n_prim + qq]);
                    if (vanishes(ap, aq, ab))
                        continue;
                    for (int r = 0; r < n_prim; ++r)
                    {
                        auto ar = static_cast<work_t>(shell_alpha[sc * n_prim + r]);
                        auto cr = static_cast<work_t>(shell_coeff[sc * n_prim + r]);
                        for (int s = 0; s < n_prim; ++s)
                        {
                            auto as = static_cast<work_t>(shell_alpha[sd * n_prim + s]);
                            auto cs = static_cast<work_t>(shell_coeff[sd * n_prim + s]);
                            if (vanishes(ar, as, cd))
                                continue;
                            result += cp * cq * cr * cs *
                                      eri_prim_md_device(a_ang, b_ang, c_ang, d_ang, ap, A, aq, B, ar, C, as, D);
                        }
                    }
                }
            }
        }
        const int n2 = n_ao * n_ao;
        const int n3 = n2 * n_ao;
        ERI[mu + nu * n_ao + lam * n2 + sig * n3] = result;
        ERI[nu + mu * n_ao + lam * n2 + sig * n3] = result;
        ERI[mu + nu * n_ao + sig * n2 + lam * n3] = result;
        ERI[nu + mu * n_ao + sig * n2 + lam * n3] = result;
        ERI[lam + sig * n_ao + mu * n2 + nu * n3] = result;
        ERI[sig + lam * n_ao + mu * n2 + nu * n3] = result;
        ERI[lam + sig * n_ao + nu * n2 + mu * n3] = result;
        ERI[sig + lam * n_ao + nu * n2 + mu * n3] = result;
    }
}
} // namespace

void internal::launch_response_eri_sp(const SCFWorkspace& ws, void* stream)
{
    auto* const s = static_cast<cudaStream_t>(stream);
    const int pairs = ws.n * ws.n;
    constexpr int threads = cuda::kDefaultBlock;
    ATV_CUDA_CHECK(cudaMemsetAsync(ws.ERI, 0, sizeof(double) * pairs * pairs, s));
    for (auto pass : {EriPass::Diagonal, EriPass::OffDiagonal})
    {
        const int count = pass == EriPass::Diagonal ? pairs : pairs * pairs;
        response_eri_sp_kernel<<<cuda::grid_size(count, threads), threads, 0, s>>>(
            ws.ERI, ws.d_shell_alpha, ws.d_shell_coeff, ws.d_shell_center, ws.d_shell_L, ws.d_ao_shell, ws.d_ao_cart,
            ws.n, ws.n_prim, pass);
    }
}

} // namespace ATV::cuda::scf
