#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
/// @file cuda/scf/krhf.cu
/// @brief Device SCF step for cuda::scf::KRHF.
///
/// CUDA builds grids, integrals and canonical X from static descriptors
/// before evaluating the initial
/// density. The iteration builds J (`fft_jk.get_j_kpts`), K
/// (`get_k_kpts`), the Fock, eigensystem, occupation and the density on
/// device. Orbital coefficients stay on device.

#include "atomiverse/cpu/scf/internal/krhf_fermi.h"
#include "atomiverse/cuda/scf/internal/kpoint_jacobi.cuh"
#include "atomiverse/cuda/scf/internal/krhf_fermi.cuh"
#include "atomiverse/cuda/scf/krhf.cuh"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/scf/internal/kpoint_hf.h"
#include "atomiverse/cuda/frame/precision.cuh"

#include <atomiverse/cuda/device/compat/cuComplex.h>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/compat/cusolverDn.h>

#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/compat/cufft.h"
#ifndef ATV_GPU_HIP
#include <cub/device/device_radix_sort.cuh>
#include <cublas_v2.h>
#endif
#include <cmath>
#include <complex>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thrust/device_vector.h>
#include <type_traits>
#include <vector>

namespace ATV {
namespace cuda {
namespace scf {

namespace {

struct Z {
    double r;
    double i;
};

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("cuda::scf::KRHF: ") + what + ": "
                                 + cudaGetErrorString(e));
}

void check_sol(cusolverStatus_t s, const char* what) {
    if (s != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuda::scf::KRHF: ") + what
                                 + " cusolver status="
                                 + std::to_string(int(s)));
}

void check_fft(cufftResult status) {
    if (status != CUFFT_SUCCESS)
        throw std::runtime_error("KRHF: cuFFT status "
                                 + std::to_string(int(status)));
}

__global__ void k_rho(const Z* ao, const Z* dm, Z* rho, int nk, int nao,
                      int ng) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ng)
        return;
    double rr = 0.0;
    for (int k = 0; k < nk; ++k) {
        const Z* a = ao + static_cast<long long>(k) * ng * nao + g;
        const Z* d = dm + static_cast<long long>(k) * nao * nao;
        for (int nu = 0; nu < nao; ++nu) {
            double ar = 0.0, ai = 0.0;
            for (int mu = 0; mu < nao; ++mu) {
                const Z am = a[mu * ng];
                const Z dj = d[mu * nao + nu];
                ar += am.r * dj.r - am.i * dj.i;
                ai += am.r * dj.i + am.i * dj.r;
            }
            const Z an = a[nu * ng];
            rr += ar * an.r + ai * an.i;
        }
    }
    rho[g] = Z{rr / static_cast<double>(nk), 0.0};
}

__global__ void k_scale(Z* v, const double* coul, int ng, int count,
                        int products) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= count)
        return;
    const double w = coul[(g / ng / products) * ng + g % ng] / ng;
    v[g].r *= w;
    v[g].i *= w;
}

// A block integrates a tile of grid points for one matrix element.
// Distinct tiles contribute concurrently to the same complex element.
__device__ void integrate(Z value, Z* out) {
    using Reduce = cub::BlockReduce<double, 128>;
    __shared__ Reduce::TempStorage storage;
    double real = Reduce(storage).Sum(value.r);
    __syncthreads();
    double imag = Reduce(storage).Sum(value.i);
    if (!threadIdx.x) {
        atomicAdd(&out->r, real);
        atomicAdd(&out->i, imag);
    }
}

#ifndef ATV_GPU_HIP
constexpr double pi = 3.14159265358979323846;

// PySCF get_coulG. Each k pair has its own wrapped reciprocal grid.
// Only the zero-shift slice also writes real coordinates and nuclear V(G).
__global__ void k_grid(double* coords, double* cj, double* ck, Z* nuclear,
                       const double* points, const double* positions,
                       const double* charges, int atoms, int nk, int ng,
                       int3 mesh, double3 lengths, double g0) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int pair = t / ng, g = t % ng;
    if (pair >= nk * nk)
        return;
    int dims[]{mesh.x, mesh.y, mesh.z};
    double L[]{lengths.x, lengths.y, lengths.z}, shift[3], gv[3], norm = 0;
    for (int d = 0; d < 3; ++d) {
        shift[d] = points[3 * (pair / nk) + d] - points[3 * (pair % nk) + d];
        norm += fabs(shift[d]);
    }
    double g2 = 0;
    int index = g;
    for (int d = 2; d >= 0; --d) {
        int n = dims[d], bin = index % n;
        index /= n;
        if (bin > (n - 1) / 2)
            bin -= n;
        if (!pair)
            coords[3 * g + d] = double(bin) / n * L[d];
        double b = 2 * pi / L[d];
        gv[d] = bin * b;
        double q = gv[d];
        if (norm > 1e-9) {
            q += shift[d];
            if (q > 0.5 * n * b)
                q -= n * b;
            else if (q < -0.5 * n * b)
                q += n * b;
        }
        g2 += q * q;
    }
    ck[t] = g2 == 0 ? g0 : 4 * pi / g2;
    if (pair)
        return;
    cj[g] = g2 == 0 ? 0 : 4 * pi / g2;
    Z v{};
    for (int a = 0; a < atoms; ++a) {
        double phase = 0;
        for (int d = 0; d < 3; ++d)
            phase += gv[d] * positions[3 * a + d];
        v.r -= charges[a] * cos(phase);
        v.i += charges[a] * sin(phase);
    }
    nuclear[g] = {v.r * cj[g], v.i * cj[g]};
}

// One tile of images per Bloch matrix entry. For two s primitives,
// T = S * u * (3 - 2 u R²), u = alpha beta / (alpha + beta).
__global__ void k_bloch(Z* overlap, Z* kinetic, const double* points,
                        const double* images, const double* centers,
                        const int* offsets, const double* alpha,
                        const double* coeff, int nimages, int n, int count) {
    int t = blockIdx.x % count,
        image = blockIdx.x / count * blockDim.x + threadIdx.x;
    int i = t / n % n, j = t % n, k = t / n / n;
    Z s{}, h{};
    if (image < nimages) {
        double r2 = 0, phase = 0;
        for (int d = 0; d < 3; ++d) {
            double x = images[3 * image + d];
            double dx = centers[3 * i + d] - (centers[3 * j + d] + x);
            r2 += dx * dx;
            phase += points[3 * k + d] * x;
        }
        double a = 0, b = 0;
        for (int p = offsets[i]; p < offsets[i + 1]; ++p)
            for (int q = offsets[j]; q < offsets[j + 1]; ++q) {
                double sum = alpha[p] + alpha[q], u = alpha[p] * alpha[q] / sum;
                double v = coeff[p] * coeff[q] * (pi / sum) * sqrt(pi / sum)
                           * exp(-u * r2);
                a += v;
                b += v * u * (3 - 2 * u * r2);
            }
        s = {a * cos(phase), a * sin(phase)};
        h = {b * cos(phase), b * sin(phase)};
    }
    integrate(s, overlap + t);
    __syncthreads();
    integrate(h, kinetic + t);
}

__global__ void k_overlap(const Z* s, cuDoubleComplex* col, int n, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < count)
        col[t] = make_cuDoubleComplex(s[t].r, -s[t].i);
}

__global__ void k_rank(const double* eps, int* ranks, int n, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < count && eps[t] >= 1e-8)
        atomicAdd(ranks + t / n, 1);
}

__global__ void k_canonical(const cuDoubleComplex* col, const double* eps,
                            const int* ranks, Z* x, int n, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count)
        return;
    int k = t / n / n, i = t / n % n, j = t % n, a = j + n - ranks[k];
    if (a >= n) {
        x[t] = {};
        return;
    }
    auto v = col[(k * n + a) * n + i];
    double scale = 1 / sqrt(eps[k * n + a]);
    x[t] = {v.x * scale, v.y * scale};
}

__global__ void k_keys(const double* eps, const int* valid, double* keys,
                       int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < count)
        keys[t] = eps[valid[t]];
}
__global__ void k_integer(const int* sorted, double* occ, int pairs,
                          int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < count)
        occ[sorted[t]] = t < pairs ? 2. : 0.;
}

__global__ void k_weight(const Z* c, const double* occ, Z* out, int n,
                         int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < count) {
        double w = occ[t / n / n * n + t % n];
        out[t] = {w * c[t].r, w * c[t].i};
    }
}
#endif

__global__ void k_collocate(Z* ao, const double* coords, const double* kpts,
                            const double* images, const double* centers,
                            const int* offsets, const double* alpha,
                            const double* coeff, int nimages, int ng, int nao,
                            int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count)
        return;
    const int m = t / ng % nao, g = t % ng, k = t / ng / nao;
    Z sum{};
    for (int i = 0; i < nimages; ++i) {
        double r2 = 0, angle = 0;
        for (int d = 0; d < 3; ++d) {
            double shift = images[3 * i + d];
            double dx = coords[3 * g + d] - (centers[3 * m + d] + shift);
            r2 += dx * dx;
            angle += kpts[3 * k + d] * shift;
        }
        double value = 0;
        for (int j = offsets[m]; j < offsets[m + 1]; ++j)
            value += coeff[j] * exp(-alpha[j] * r2);
        sum.r += cos(angle) * value;
        sum.i += sin(angle) * value;
    }
    ao[t] = sum;
}

__global__ void k_j_contract(const Z* ao, const Z* vr, Z* vj, int nk, int nao,
                             int ng, double weight) {
    const int job = blockIdx.x % (nk * nao * nao);
    const int g = (blockIdx.x / (nk * nao * nao)) * blockDim.x + threadIdx.x;
    const int nu = job % nao;
    const int mu = (job / nao) % nao;
    const int k = job / (nao * nao);
    double sr = 0.0, si = 0.0;
    if (g < ng) {
        const Z a_mu = ao[(k * nao + mu) * ng + g];
        const Z a_nu = ao[(k * nao + nu) * ng + g];
        const double w = vr[g].r * weight;
        // conj(a_mu) * w * a_nu
        sr += (a_mu.r * a_nu.r + a_mu.i * a_nu.i) * w;
        si += (a_mu.r * a_nu.i - a_mu.i * a_nu.r) * w;
    }
    integrate({sr, si}, vj + job);
}

__global__ void k_hermitize(Z* a, int nk, int nao) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nk * nao * nao)
        return;
    int i = t / nao % nao, j = t % nao;
    if (i > j)
        return;
    int u = t + (j - i) * (nao - 1);
    Z x = a[t], y = a[u];
    a[t] = {.5 * (x.r + y.r), .5 * (x.i - y.i)};
    a[u] = {.5 * (x.r + y.r), .5 * (y.i - x.i)};
}

__global__ void k_vhf(const Z* vj, const Z* vk, Z* v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    v[i] = Z{vj[i].r - 0.5 * vk[i].r, vj[i].i - 0.5 * vk[i].i};
}

__global__ void k_fock(const Z* H, const Z* vhf, Z* F, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    F[i] = Z{H[i].r + vhf[i].r, H[i].i + vhf[i].i};
}

__global__ void k_fill_d(double* a, int n, double v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        a[i] = v;
}

#ifdef ATV_GPU_HIP
// khf.get_occ: lowest nocc across k. Stable in (k, orbital) index order.
__global__ void k_occupy(const double* eps, int* idx, double* occ, int n,
                         int nocc) {
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    for (int i = 0; i < n; ++i)
        idx[i] = i;
    for (int i = 1; i < n; ++i) {
        const int key = idx[i];
        const double e = eps[key];
        int j = i - 1;
        while (j >= 0 && eps[idx[j]] > e) {
            idx[j + 1] = idx[j];
            --j;
        }
        idx[j + 1] = key;
    }
    for (int i = 0; i < n; ++i)
        occ[i] = 0.0;
    const int nfill = nocc < n ? nocc : n;
    for (int i = 0; i < nfill; ++i)
        occ[idx[i]] = 2.0;
}

#endif
__global__ void k_trace_energy(const Z* dm, const Z* H, const Z* vhf, int nk,
                               int nao, double* e_out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    double e = 0;
    if (t < nk * nao * nao) {
        const int j = t % nao, i = t / nao % nao, tr = t + (j - i) * (nao - 1);
        const Z d = dm[t], h = H[tr], v = vhf[tr];
        e = (d.r * (h.r + .5 * v.r) - d.i * (h.i + .5 * v.i)) / nk;
    }
    using Reduce = cub::BlockReduce<double, 128>;
    __shared__ Reduce::TempStorage tmp;
    e = Reduce(tmp).Sum(e);
    if (!threadIdx.x)
        atomicAdd(e_out, e);
}

__global__ void k_aodm(const Z* ao, const Z* dm, Z* aodm, int nao, int ng,
                       int nk) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nk * nao * ng)
        return;
    int g = t % ng, mu = t / ng % nao, k = t / ng / nao;
    Z sum{};
    for (int nu = 0; nu < nao; ++nu) {
        Z d = dm[(k * nao + mu) * nao + nu], a = ao[(k * nao + nu) * ng + g];
        sum.r += d.r * a.r + d.i * a.i;
        sum.i += d.i * a.r - d.r * a.i;
    }
    aodm[t] = sum;
}

__global__ void k_phase(const double* points, const double* coords, Z* phase,
                        int nk, int ng, int first, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count * ng)
        return;
    int pair = first + t / ng;
    double dot = 0;
    for (int d = 0; d < 3; ++d)
        dot += coords[3 * (t % ng) + d]
               * (points[3 * (pair / nk) + d] - points[3 * (pair % nk) + d]);
    phase[t] = {cos(dot), sin(dot)};
}

__global__ void k_rho1(const Z* ao, const Z* phase, Z* rho, int nao, int nk,
                       int ng, int first, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count * nao * nao * ng)
        return;
    int g = t % ng, j = t / ng % nao, i = t / ng / nao % nao,
        b = t / ng / nao / nao;
    int pair = first + b;
    Z u = ao[((pair % nk) * nao + i) * ng + g],
      v = ao[((pair / nk) * nao + j) * ng + g], p = phase[b * ng + g];
    // conj(ao1[i] * exp(i delta_k.r)) * ao2[j]
    double cr = u.r * p.r - u.i * p.i, ci = -u.r * p.i - u.i * p.r;
    rho[t] = {cr * v.r - ci * v.i, cr * v.i + ci * v.r};
}

__global__ void k_vrdm(const Z* rho, const Z* aodm, const Z* phase, Z* vrdm,
                       int nao, int nk, int ng, int first, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count * nao * ng)
        return;
    int g = t % ng, b = t / ng / nao, k2 = (first + b) / nk;
    Z sum{};
    for (int j = 0; j < nao; ++j) {
        Z r = rho[(t / ng * nao + j) * ng + g],
          a = aodm[(k2 * nao + j) * ng + g];
        sum.r += r.r * a.r - r.i * a.i;
        sum.i += r.r * a.i + r.i * a.r;
    }
    Z p = phase[b * ng + g];
    vrdm[t] = {sum.r * p.r - sum.i * p.i, sum.r * p.i + sum.i * p.r};
}

__global__ void k_k_accum(const Z* vrdm, const Z* ao, Z* vk, int nao, int ng,
                          int nk, int first, int count, double weight) {
    const int job = blockIdx.x % (nao * nao);
    int b = blockIdx.x / (nao * nao) % count;
    int k1 = (first + b) % nk;
    vrdm += b * nao * ng;
    const int g = (blockIdx.x / (nao * nao * count)) * blockDim.x + threadIdx.x;
    const int p = job % nao;
    const int i = job / nao;
    double sr = 0.0, si = 0.0;
    if (g < ng) {
        const Z v = vrdm[static_cast<long long>(i) * ng + g];
        const Z a = ao[(k1 * nao + p) * ng + g];
        sr += v.r * a.r - v.i * a.i;
        si += v.r * a.i + v.i * a.r;
    }
    Z* dst = vk + static_cast<long long>(k1) * nao * nao + i * nao + p;
    integrate({weight * sr, weight * si}, dst);
}

__global__ void k_zero(Z* a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        a[i] = Z{0.0, 0.0};
}

#ifndef ATV_GPU_HIP
// Convert the projected row-major Hermitian matrix to solver storage.
__global__ void k_project(const Z* projected, cuDoubleComplex* h,
                          const int* ranks, int n, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count)
        return;
    int k = t / n / n, i = t % n, j = t / n % n;
    if (i < j)
        return;
    Z v = projected[(k * n + i) * n + j];
    if (i >= ranks[k])
        v = {i == j ? 1e8 : 0., 0.};
    h[t] = make_cuDoubleComplex(v.r, i == j ? 0 : v.i);
}
__global__ void k_unpack(const cuDoubleComplex* col, Z* row, const int* ranks,
                         int n, int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count)
        return;
    int k = t / (n * n), i = t / n % n, j = t % n;
    auto z = col[k * n * n + j * n + i];
    row[t] = i < ranks[k] && j < ranks[k] ? Z{cuCreal(z), cuCimag(z)} : Z{};
}
#else
__global__ void k_xform(const Z* X, const Z* F, Z* Hp, int nao, int nmo,
                        int k) {
    // Hp = X^H F X, one block.
    const Z* x = X + static_cast<long long>(k) * nao * nao;
    const Z* f = F + static_cast<long long>(k) * nao * nao;
    for (int a = threadIdx.x; a < nmo; a += blockDim.x) {
        for (int b = 0; b < nmo; ++b) {
            double sr = 0.0, si = 0.0;
            for (int p = 0; p < nao; ++p) {
                double fr = 0.0, fi = 0.0;
                for (int q = 0; q < nao; ++q) {
                    const Z fq = f[p * nao + q];
                    const Z xq = x[q * nao + b];
                    fr += fq.r * xq.r - fq.i * xq.i;
                    fi += fq.r * xq.i + fq.i * xq.r;
                }
                const Z xp = x[p * nao + a];
                // conj(X[p,a]) * (F X)[p,b]
                sr += xp.r * fr + xp.i * fi;
                si += xp.r * fi - xp.i * fr;
            }
            Hp[a * nmo + b] = Z{sr, si};
        }
    }
}

__global__ void k_row_to_col(const Z* row, cuDoubleComplex* col, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * n)
        return;
    const int r = i / n;
    const int c = i - r * n;
    col[c * n + r] = make_cuDoubleComplex(row[r * n + c].r, row[r * n + c].i);
}

// cuSOLVER Zheevd synchronizes internally. Use the KUHF device solver
// for captured iterations, leaving the core guess on cuSOLVER.
__global__ void k_eigen(const Z* row, thrust::complex<double>* work,
                        cuDoubleComplex* vectors, double* eps, int m,
                        int* info) {
    auto h = work;
    auto v = h + m * m;
    *info = 0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++) {
            auto z = row[i * m + j];
            h[j * m + i] = thrust::complex<double>(z.r, z.i);
        }
    internal::kpoint_jacobi(h, v, m, m, info);
    for (int i = 0; i < m; i++) {
        eps[i] = h[i * m + i].real();
        for (int j = 0; j < m; j++) {
            auto z = v[i * m + j];
            vectors[i * m + j] = make_cuDoubleComplex(z.real(), z.imag());
        }
    }
}

__global__ void k_apply_x(const Z* X, const cuDoubleComplex* Cp, Z* C, int nao,
                          int nmo, int k) {
    // C_ao[:, j] = X * Cp[:, j], Cp column-major.
    const int j = blockIdx.x;
    if (j >= nmo)
        return;
    const Z* x = X + static_cast<long long>(k) * nao * nao;
    Z* c = C + static_cast<long long>(k) * nao * nao;
    for (int i = threadIdx.x; i < nao; i += blockDim.x) {
        double sr = 0.0, si = 0.0;
        for (int a = 0; a < nmo; ++a) {
            const Z xa = x[i * nao + a];
            const cuDoubleComplex cp = Cp[a + j * nmo];
            sr += xa.r * cuCreal(cp) - xa.i * cuCimag(cp);
            si += xa.r * cuCimag(cp) + xa.i * cuCreal(cp);
        }
        c[i * nao + j] = Z{sr, si};
    }
}

__global__ void k_dm_from_c(const Z* C, const double* occ, Z* dm, int nao,
                            int nk) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nk * nao * nao)
        return;
    int k = t / (nao * nao), i = t / nao % nao, j = t % nao;
    const Z* c = C + k * nao * nao;
    occ += k * nao;
    double sr = 0.0, si = 0.0;
    for (int a = 0; a < nao; ++a) {
        if (!(occ[a] > 0.0))
            continue;
        const Z ci = c[i * nao + a];
        const Z cj = c[j * nao + a];
        sr += occ[a] * (ci.r * cj.r + ci.i * cj.i);
        si += occ[a] * (ci.i * cj.r - ci.r * cj.i);
    }
    dm[t] = {sr, si};
}

#endif
int div_up(int n, int b) { return (n - 1) / b + 1; }

struct Engine {
    cudaStream_t stream = nullptr;
    cusolverDnHandle_t sol = nullptr;
    int nk = 0;
    int nao = 0;
    int ng = 0;
    int nx = 0;
    int ny = 0;
    int nz = 0;
    int nocc = 0;
    int lwork = 0;
    double enuc = 0.0;
    double jw = 0.0;
    double kw = 0.0;
    double e_ha = 0.0;
    double previous = 0.0;
    bool have_previous = false;
    std::vector<int> nmo;
    std::vector<std::array<double, 3>> kpts;

    Z* d_ao = nullptr;
    Z* d_H = nullptr;
    Z* d_X = nullptr;
    Z* d_dm = nullptr;
    Z* d_vj = nullptr;
    Z* d_vk = nullptr;
    Z* d_F = nullptr;
    Z* d_vhf = nullptr;
    Z* d_rho = nullptr;
    cufftHandle jplan{}, kplan{};
    int batch = 0;
    Z* d_phase = nullptr;
    double* d_points = nullptr;
    Z* d_rho1 = nullptr;
    Z* d_aodm = nullptr;
    Z* d_vrdm = nullptr;
    Z* d_Hp = nullptr;
    Z* d_C = nullptr;
    double* d_coul_j = nullptr;
    double* d_coul_k = nullptr;
    double* d_coords = nullptr;
    double* d_e = nullptr;
    double* d_eig = nullptr;
    double* d_occ = nullptr;
    double* d_eps = nullptr;
    cuDoubleComplex* d_col = nullptr;
    cuDoubleComplex* d_work = nullptr;
    int* d_idx = nullptr;
    int* d_infos = nullptr;
#ifndef ATV_GPU_HIP
    cublasHandle_t blas{};
    char* workspace = nullptr;
    char* scratch = nullptr;
    size_t sort_bytes = 0;
    double* keys = nullptr;
    double* sorted = nullptr;
    cusolverDnParams_t params{};
    std::size_t work_bytes{};
    int* ranks = nullptr;
#else
    thrust::complex<double>* d_jacobi = nullptr;
#endif

    // Stream order protects the pinned copy through the completion callback.
    internal::KrhfState* pinned = nullptr;
    std::mutex mutex;
    std::condition_variable space;
    int outstanding = 0;
    bool stopped = false;
    internal::KrhfBands bands{};
    int* valid = nullptr;
    bool resident = false;
    double tolerance = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    ~Engine() { release(); }

    void release() {
        if (stream)
            cudaStreamSynchronize(stream);
        if (pinned)
            cudaFreeHost(pinned);
        pinned = nullptr;
        outstanding = 0;
        stopped = false;
        if (exec)
            cudaGraphExecDestroy(exec);
        if (graph)
            cudaGraphDestroy(graph);
        exec = nullptr;
        graph = nullptr;
        if (sol) {
            cusolverDnDestroy(sol);
            sol = nullptr;
        }
        auto freep = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        freep(valid);
        freep(bands.state);
        freep(bands.snapshot);
        freep(bands.partial);
        freep(d_ao);
        freep(d_H);
        freep(d_X);
        freep(d_dm);
        freep(d_vj);
        freep(d_vk);
        freep(d_F);
        freep(d_vhf);
        freep(d_rho);
        if (jplan)
            cufftDestroy(jplan);
        if (kplan)
            cufftDestroy(kplan);
        jplan = kplan = 0;
        freep(d_points);
        freep(d_phase);
        freep(d_rho1);
        freep(d_aodm);
        freep(d_vrdm);
        freep(d_Hp);
        freep(d_C);
        freep(d_coul_j);
        freep(d_coul_k);
        freep(d_coords);
        freep(d_e);
        freep(d_eig);
        freep(d_occ);
        freep(d_eps);
        freep(d_col);
        freep(d_work);
        freep(d_idx);
        freep(d_infos);
#ifndef ATV_GPU_HIP
        if (blas)
            cublasDestroy(blas);
        blas = nullptr;
        freep(workspace);
        freep(keys);
        freep(sorted);
        freep(scratch);
        freep(ranks);
        if (params)
            cusolverDnDestroyParams(params);
        params = nullptr;
#else
        freep(d_jacobi);
#endif
        stream = nullptr;
    }

    void open(const cpu::Frame& frame, cpu::scf::BasisSet basis,
              const std::array<int, 3>& k_mesh, int charge, double sigma,
              double tol, cudaStream_t s, bool capture) {
        resident = capture;
        if (!s)
            throw std::runtime_error("cuda::scf::KRHF: no CUDA stream");
        release();
        stream = s;
        const int mesh_k[3] = {k_mesh[0], k_mesh[1], k_mesh[2]};
        cpu::scf::internal::KrhfGrid grid;
#ifdef ATV_GPU_HIP
        const auto sys =
            cpu::scf::internal::krhf_assemble(frame, basis, mesh_k, charge);
#else
        const cpu::scf::internal::KrhfStatic sys =
            cpu::scf::internal::krhf_assemble(frame, basis, mesh_k, charge,
                                              &grid);
#endif
        nk = sys.nk;
        nao = sys.nao;
        ng = sys.ng;
        nx = sys.mesh[0];
        ny = sys.mesh[1];
        nz = sys.mesh[2];
        nocc = sys.nocc;
        enuc = sys.enuc;
        nmo = sys.nmo;
        kpts = sys.kpts;
        if (nk < 1 || nao < 1 || ng != nx * ny * nz)
            throw std::runtime_error("cuda::scf::KRHF: empty k-point system");
        if (nocc < 0
            || static_cast<long long>(nocc) > static_cast<long long>(nk) * nao)
            throw std::runtime_error(
                "cuda::scf::KRHF: occupied count exceeds the basis "
                "(pyscf.pbc.scf.khf.get_occ)");

        tolerance = tol;
        const std::size_t nmat = static_cast<std::size_t>(nk) * nao * nao;
        try {
            check_cuda(ATV::cuda::device_malloc(&d_ao, static_cast<size_t>(nk)
                                                           * ng * nao
                                                           * sizeof(Z)),
                       "ao");
            check_cuda(ATV::cuda::device_malloc(&d_H, nmat * sizeof(Z)), "H");
            check_cuda(ATV::cuda::device_malloc(&d_X, nmat * sizeof(Z)), "X");
            check_cuda(ATV::cuda::device_malloc(&d_dm, nmat * sizeof(Z)), "dm");
            check_cuda(ATV::cuda::device_malloc(&d_vj, nmat * sizeof(Z)), "vj");
            check_cuda(ATV::cuda::device_malloc(&d_vk, nmat * sizeof(Z)), "vk");
            check_cuda(ATV::cuda::device_malloc(&d_F, nmat * sizeof(Z)), "F");
            check_cuda(ATV::cuda::device_malloc(&d_vhf, nmat * sizeof(Z)),
                       "vhf");
            check_cuda(ATV::cuda::device_malloc(
                           &d_rho, static_cast<std::size_t>(ng) * sizeof(Z)),
                       "rho");
            if (static_cast<long long>(nao) * nao * ng
                > std::numeric_limits<int>::max())
                throw std::overflow_error(
                    "KRHF: FFT batch exceeds index range");
            if (static_cast<long long>(nk) * ng * nao
                > std::numeric_limits<int>::max())
                throw std::overflow_error("KRHF: AO grid exceeds index range");
            // Leave space for cuFFT scratch, other matrices and setup buffers.
            size_t available, total;
            check_cuda(cudaMemGetInfo(&available, &total), "FFT capacity");
            size_t bytes = sizeof(Z) * ng * (nao * nao + nao + 1);
            batch = std::min<size_t>(
                std::min(nk * nk,
                         std::numeric_limits<int>::max() / (nao * nao * ng)),
                std::max<size_t>(1, available / 4 / bytes));
            check_cuda(device_malloc(&d_phase, sizeof(Z) * batch * ng),
                       "phase");
            check_cuda(device_malloc(&d_points, sizeof(double) * 3 * nk),
                       "k points");
            check_cuda(cudaMemcpyAsync(d_points, kpts.data(),
                                       sizeof(double) * 3 * nk,
                                       cudaMemcpyHostToDevice, stream),
                       "k points");
            int dims[]{nx, ny, nz};
            check_fft(cufftPlan3d(&jplan, nx, ny, nz, CUFFT_Z2Z));
            check_fft(cufftPlanMany(&kplan, 3, dims, nullptr, 1, ng, nullptr, 1,
                                    ng, CUFFT_Z2Z, batch * nao * nao));
            check_fft(cufftSetStream(jplan, stream));
            check_fft(cufftSetStream(kplan, stream));
            check_cuda(
                ATV::cuda::device_malloc(
                    &d_rho1, static_cast<std::size_t>(batch * nao * nao * ng)
                                 * sizeof(Z)),
                "rho1");
            check_cuda(ATV::cuda::device_malloc(
                           &d_aodm,
                           static_cast<std::size_t>(nk * nao * ng) * sizeof(Z)),
                       "aodm");
            check_cuda(ATV::cuda::device_malloc(
                           &d_vrdm, static_cast<std::size_t>(batch * nao * ng)
                                        * sizeof(Z)),
                       "vrdm");
            check_cuda(ATV::cuda::device_malloc(&d_Hp, nmat * sizeof(Z)), "Hp");
            check_cuda(ATV::cuda::device_malloc(&d_C, nmat * sizeof(Z)), "C");
            const std::size_t norb = static_cast<std::size_t>(nk) * nao;
            check_cuda(ATV::cuda::device_malloc(&d_eps, norb * sizeof(double)),
                       "eps");
            check_cuda(ATV::cuda::device_malloc(&d_idx, norb * sizeof(int)),
                       "idx");
            check_cuda(
                ATV::cuda::device_malloc(&d_infos, static_cast<std::size_t>(nk)
                                                       * sizeof(int)),
                "infos");
            check_cuda(ATV::cuda::device_malloc(&d_occ, norb * sizeof(double)),
                       "occ");
            check_cuda(
                ATV::cuda::device_malloc(&d_coul_j, static_cast<std::size_t>(ng)
                                                        * sizeof(double)),
                "coul_j");
            check_cuda(ATV::cuda::device_malloc(
                           &d_coul_k, size_t(nk) * nk * ng * sizeof(double)),
                       "coul_k");
            check_cuda(ATV::cuda::device_malloc(
                           &d_coords, size_t(ng) * 3 * sizeof(double)),
                       "coords");
            check_cuda(ATV::cuda::device_malloc(&d_e, sizeof(double)), "e");
            check_cuda(ATV::cuda::device_malloc(&d_col,
                                                nmat * sizeof(cuDoubleComplex)),
                       "col");
            check_cuda(
                ATV::cuda::device_malloc(&d_eig, static_cast<std::size_t>(nao)
                                                     * sizeof(double)),
                "eig");
            check_sol(cusolverDnCreate(&sol), "create");
            check_sol(cusolverDnSetStream(sol, stream), "set stream");
#ifndef ATV_GPU_HIP
            check_cuda(device_malloc(&ranks, nk * sizeof(int)), "ranks");
            check_sol(cusolverDnCreateParams(&params), "solver params");
            std::size_t host_bytes = 0;
            check_sol(cusolverDnXsyevBatched_bufferSize(
                          sol, params, CUSOLVER_EIG_MODE_VECTOR,
                          CUBLAS_FILL_MODE_LOWER, nao, CUDA_C_64F, d_col, nao,
                          CUDA_R_64F, d_eps, CUDA_C_64F, &work_bytes,
                          &host_bytes, nk),
                      "batched workspace");
            if (host_bytes)
                throw std::runtime_error(
                    "KRHF requires device-only eigensolver workspace");
            if (work_bytes)
                check_cuda(device_malloc(&d_work, work_bytes),
                           "batched workspace");
#else
            if (sigma > 0)
                check_cuda(device_malloc(&d_jacobi,
                                         2ULL * nao * nao * sizeof(*d_jacobi)),
                           "Jacobi workspace");
            check_sol(cusolverDnZheevd_bufferSize(sol, CUSOLVER_EIG_MODE_VECTOR,
                                                  CUBLAS_FILL_MODE_LOWER, nao,
                                                  d_col, nao, d_eig, &lwork),
                      "buffer");
            check_cuda(ATV::cuda::device_malloc(&d_work,
                                                static_cast<std::size_t>(lwork)
                                                    * sizeof(cuDoubleComplex)),
                       "work");

#endif

#ifdef ATV_GPU_HIP
            check_cuda(cudaMemcpyAsync(d_H, sys.H.data(), nmat * sizeof(Z),
                                       cudaMemcpyHostToDevice, stream),
                       "core");
            check_cuda(cudaMemcpyAsync(d_X, sys.X.data(), nmat * sizeof(Z),
                                       cudaMemcpyHostToDevice, stream),
                       "X");
            check_cuda(cudaMemcpyAsync(d_coul_j, sys.coul_j.data(),
                                       ng * sizeof(double),
                                       cudaMemcpyHostToDevice, stream),
                       "J");
            check_cuda(cudaMemcpyAsync(d_coul_k, sys.coul_k.data(),
                                       sys.coul_k.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, stream),
                       "K");
            check_cuda(cudaMemcpyAsync(d_coords, sys.coords.data(),
                                       sys.coords.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, stream),
                       "coordinates");
            std::vector<Z> ao(sys.ao.size());
            for (int k = 0; k < nk; ++k)
                for (int g = 0; g < ng; ++g)
                    for (int i = 0; i < nao; ++i) {
                        auto v = sys.ao[(k * ng + g) * nao + i];
                        ao[(k * nao + i) * ng + g] = {v.real(), v.imag()};
                    }
            check_cuda(cudaMemcpyAsync(d_ao, ao.data(), ao.size() * sizeof(Z),
                                       cudaMemcpyHostToDevice, stream),
                       "AO");
#else
            constexpr size_t bytes_blas = 4 << 20;
            check_cuda(device_malloc(&workspace, bytes_blas), "BLAS workspace");
            if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS
                || cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS
                || cublasSetWorkspace(blas, workspace, bytes_blas)
                       != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("KRHF: BLAS setup failed");
            {
                using thrust::raw_pointer_cast;
                thrust::device_vector<double> centers(
                    grid.centers.front().data(),
                    grid.centers.front().data() + 3 * nao),
                    images(grid.images.front().data(),
                           grid.images.front().data() + 3 * grid.images.size()),

                    alpha(grid.alpha), coeff(grid.coeff);
                thrust::device_vector<int> offsets(grid.offsets);
                thrust::device_vector<double> positions(
                    grid.positions.front().data(),
                    grid.positions.front().data() + 3 * grid.positions.size()),
                    charges(grid.charges);
                if (size_t(nk) * nk * ng > std::numeric_limits<int>::max())
                    throw std::overflow_error(
                        "KRHF: Coulomb grid exceeds index range");
                k_grid<<<div_up(nk * nk * ng, 128), 128, 0, stream>>>(
                    d_coords, d_coul_j, d_coul_k, d_rho, d_points,
                    raw_pointer_cast(positions.data()),
                    raw_pointer_cast(charges.data()), grid.charges.size(), nk,
                    ng, make_int3(nx, ny, nz),
                    make_double3(grid.lengths[0], grid.lengths[1],
                                 grid.lengths[2]),
                    nk * sys.vol * grid.madelung);
                int blocks = div_up(nmat, 128);
                k_zero<<<blocks, 128, 0, stream>>>(d_H, nmat);
                k_zero<<<blocks, 128, 0, stream>>>(d_X, nmat);
                k_bloch<<<nmat * div_up(grid.images.size(), 128), 128, 0,
                          stream>>>(d_X, d_H, d_points,
                                    raw_pointer_cast(images.data()),
                                    raw_pointer_cast(centers.data()),
                                    raw_pointer_cast(offsets.data()),
                                    raw_pointer_cast(alpha.data()),
                                    raw_pointer_cast(coeff.data()),
                                    grid.images.size(), nao, nmat);
                k_hermitize<<<blocks, 128, 0, stream>>>(d_X, nk, nao);
                k_overlap<<<blocks, 128, 0, stream>>>(d_X, d_col, nao, nmat);
                eigen();
                check_cuda(cudaMemsetAsync(ranks, 0, nk * sizeof(int), stream),
                           "clear ranks");
                k_rank<<<div_up(norb, 128), 128, 0, stream>>>(d_eps, ranks, nao,
                                                              norb);
                k_canonical<<<blocks, 128, 0, stream>>>(d_col, d_eps, ranks,
                                                        d_X, nao, nmat);
                nmo.resize(nk);
                std::vector<int> status(nk);
                check_cuda(cudaMemcpyAsync(nmo.data(), ranks, nk * sizeof(int),
                                           cudaMemcpyDeviceToHost, stream),
                           "overlap ranks");
                check_cuda(cudaMemcpyAsync(status.data(), d_infos,
                                           nk * sizeof(int),
                                           cudaMemcpyDeviceToHost, stream),
                           "overlap status");
                int size = nk * ng * nao;
                k_collocate<<<div_up(size, 128), 128, 0, stream>>>(
                    d_ao, d_coords, d_points, raw_pointer_cast(images.data()),
                    raw_pointer_cast(centers.data()),
                    raw_pointer_cast(offsets.data()),
                    raw_pointer_cast(alpha.data()),
                    raw_pointer_cast(coeff.data()), grid.images.size(), ng, nao,
                    size);
                auto* nuclear = reinterpret_cast<cufftDoubleComplex*>(d_rho);
                check_fft(cufftExecZ2Z(jplan, nuclear, nuclear, CUFFT_INVERSE));
                k_j_contract<<<nmat * div_up(ng, 128), 128, 0, stream>>>(
                    d_ao, d_rho, d_H, nk, nao, ng, 1. / ng);
                k_hermitize<<<div_up(nmat, 128), 128, 0, stream>>>(d_H, nk,
                                                                   nao);
                check_cuda(cudaStreamSynchronize(stream), "collocation");
                for (int k = 0; k < nk; ++k)
                    if (status[k] || !nmo[k])
                        throw std::runtime_error(
                            "KRHF: invalid overlap eigensystem");
            }
#endif
            std::vector<int> indices;
            for (int k = 0; k < nk; ++k)
                for (int i = 0; i < nmo[k]; ++i)
                    indices.push_back(k * nao + i);
            const int count = static_cast<int>(indices.size());
            if (nocc > count || !count)
                throw std::invalid_argument(
                    "KRHF: invalid pair count for retained bands");
            check_cuda(device_malloc(&valid, count * sizeof(int)), "valid");
            bands = {nk, count, nocc, sigma, valid, d_eps, d_occ};
            if (resident)
                check_cuda(cudaMallocHost(&pinned, sizeof(*pinned)),
                           "pinned verdict");
            check_cuda(device_malloc(&bands.state, sizeof(internal::KrhfState)),
                       "state");
            check_cuda(device_malloc(&bands.snapshot, count * sizeof(double)),
                       "snapshot");
            check_cuda(device_malloc(&bands.partial, 2 * ((count - 1) / 256 + 1)
                                                         * sizeof(double)),
                       "partials");
            check_cuda(cudaMemcpyAsync(valid, indices.data(),
                                       count * sizeof(int),
                                       cudaMemcpyHostToDevice, stream),
                       "valid");
            check_cuda(cudaMemsetAsync(bands.state, 0,
                                       sizeof(internal::KrhfState), stream),
                       "clear status");
            check_cuda(cudaMemsetAsync(d_occ, 0, norb * sizeof(double), stream),
                       "clear occupations");
#ifndef ATV_GPU_HIP
            if (!sigma) {
                check_cuda(device_malloc(&keys, count * sizeof(double)),
                           "band keys");
                check_cuda(device_malloc(&sorted, count * sizeof(double)),
                           "sorted energies");
                check_cuda(cub::DeviceRadixSort::SortPairs(
                               nullptr, sort_bytes, keys, sorted, valid, d_idx,
                               count, 0, 64, stream),
                           "sort size");
                check_cuda(device_malloc(&scratch, sort_bytes),
                           "sort workspace");
            }
#endif
            check_cuda(cudaMemsetAsync(d_C, 0, nmat * sizeof(Z), stream),
                       "zero C");
            k_fill_d<<<(static_cast<int>(norb) + 127) / 128, 128, 0, stream>>>(
                d_eps, static_cast<int>(norb), 1.0e8);
            // init_guess_by_1e: occupy the core Hamiltonian (hf.kernel dm0).
            diagonalize_fock(d_H);
            density();
        } catch (...) {
            release();
            throw;
        }
        jw = sys.vol / static_cast<double>(ng);
        kw = (1.0 / static_cast<double>(nk))
             * (sys.vol / static_cast<double>(ng));
    }

#ifndef ATV_GPU_HIP
    void eigen() {
        check_sol(cusolverDnXsyevBatched(sol, params, CUSOLVER_EIG_MODE_VECTOR,
                                         CUBLAS_FILL_MODE_LOWER, nao,
                                         CUDA_C_64F, d_col, nao, CUDA_R_64F,
                                         d_eps, CUDA_C_64F, d_work, work_bytes,
                                         nullptr, 0, d_infos, nk),
                  "batched eigensystem");
    }

    // Row-major AB is (B^T A^T)^T in column-major cuBLAS storage.
    void product(const Z* a, const Z* b, Z* out,
                 cublasOperation_t op_a = CUBLAS_OP_N,
                 cublasOperation_t op_b = CUBLAS_OP_N) {
        cuDoubleComplex one{1., 0.}, zero{};
        int stride = nao * nao;
        if (cublasZgemmStridedBatched(
                blas, op_b, op_a, nao, nao, nao, &one,
                reinterpret_cast<const cuDoubleComplex*>(b), nao, stride,
                reinterpret_cast<const cuDoubleComplex*>(a), nao, stride, &zero,
                reinterpret_cast<cuDoubleComplex*>(out), nao, stride, nk)
            != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("KRHF: batched matrix product failed");
    }
#endif

    void diagonalize_fock(const Z* fock) {
#ifndef ATV_GPU_HIP
        const int count = nk * nao * nao;
        const int blocks = div_up(count, 128);
        product(fock, d_X, d_Hp);
        product(d_X, d_Hp, d_C, CUBLAS_OP_C);
        k_project<<<blocks, 128, 0, stream>>>(d_C, d_col, ranks, nao, count);
        eigen();
        k_unpack<<<blocks, 128, 0, stream>>>(d_col, d_Hp, ranks, nao, count);
        product(d_X, d_Hp, d_C);
#else
        for (int k = 0; k < nk; ++k) {
            const int m = nmo[static_cast<std::size_t>(k)];
            k_xform<<<1, 64, 0, stream>>>(d_X, fock, d_Hp, nao, m, k);
            if (bands.sigma > 0 && fock == d_F) {
                k_eigen<<<1, 1, 0, stream>>>(
                    d_Hp, d_jacobi, d_col,
                    d_eps + static_cast<std::size_t>(k) * nao, m, d_infos + k);
            } else {
                k_row_to_col<<<(m * m + 127) / 128, 128, 0, stream>>>(d_Hp,
                                                                      d_col, m);
                check_sol(cusolverDnZheevd(sol, CUSOLVER_EIG_MODE_VECTOR,
                                           CUBLAS_FILL_MODE_LOWER, m, d_col, m,
                                           d_eig, d_work, lwork, d_infos + k),
                          "zheevd");
                check_cuda(cudaMemcpyAsync(
                               d_eps + static_cast<std::size_t>(k) * nao, d_eig,
                               sizeof(double) * static_cast<std::size_t>(m),
                               cudaMemcpyDeviceToDevice, stream),
                           "D2D eig");
            }
            k_apply_x<<<m, 32, 0, stream>>>(d_X, d_col, d_C, nao, m, k);
        }
#endif
        if (resident)
            return;
        std::vector<int> info(static_cast<std::size_t>(nk));
        check_cuda(cudaMemcpyAsync(info.data(), d_infos,
                                   sizeof(int) * static_cast<std::size_t>(nk),
                                   cudaMemcpyDeviceToHost, stream),
                   "D2H info");
        check_cuda(cudaStreamSynchronize(stream), "sync zheevd");
        for (int k = 0; k < nk; ++k)
            if (info[static_cast<std::size_t>(k)] != 0)
                throw std::runtime_error(
                    "cuda::scf::KRHF: zheevd info="
                    + std::to_string(info[static_cast<std::size_t>(k)]));
    }

    void density() {
        bands.fill(d_infos, stream);
#ifndef ATV_GPU_HIP
        if (!bands.sigma) {
            int blocks = div_up(bands.count, 128);
            k_keys<<<blocks, 128, 0, stream>>>(d_eps, valid, keys, bands.count);
            check_cuda(cub::DeviceRadixSort::SortPairs(
                           scratch, sort_bytes, keys, sorted, valid, d_idx,
                           bands.count, 0, 64, stream),
                       "sort bands");
            k_integer<<<blocks, 128, 0, stream>>>(d_idx, d_occ, nocc,
                                                  bands.count);
        }
        int nmat = nk * nao * nao;
        k_weight<<<div_up(nmat, 128), 128, 0, stream>>>(d_C, d_occ, d_Hp, nao,
                                                        nmat);
        product(d_Hp, d_C, d_dm, CUBLAS_OP_N, CUBLAS_OP_C);
#else
        if (!bands.sigma)
            k_occupy<<<1, 1, 0, stream>>>(d_eps, d_idx, d_occ, nk * nao, nocc);
        k_dm_from_c<<<div_up(nk * nao * nao, 128), 128, 0, stream>>>(
            d_C, d_occ, d_dm, nao, nk);
#endif
        k_hermitize<<<div_up(nk * nao * nao, 128), 128, 0, stream>>>(d_dm, nk,
                                                                     nao);
    }

    void fock() {
        bands.save(stream);
        const int blk = 128;
        const std::size_t nmat = static_cast<std::size_t>(nk) * nao * nao;
        k_rho<<<div_up(ng, blk), blk, 0, stream>>>(d_ao, d_dm, d_rho, nk, nao,
                                                   ng);
        auto convolve = [&](cufftHandle plan, Z* rho, const double* coul,
                            int count, int products) {
            auto* grid = reinterpret_cast<cufftDoubleComplex*>(rho);
            check_fft(cufftExecZ2Z(plan, grid, grid, CUFFT_FORWARD));
            k_scale<<<div_up(count, blk), blk, 0, stream>>>(rho, coul, ng,
                                                            count, products);
            check_fft(cufftExecZ2Z(plan, grid, grid, CUFFT_INVERSE));
        };
        convolve(jplan, d_rho, d_coul_j, ng, 1);
        k_zero<<<div_up(nmat, blk), blk, 0, stream>>>(d_vj, nmat);
        k_j_contract<<<nmat * div_up(ng, blk), blk, 0, stream>>>(
            d_ao, d_rho, d_vj, nk, nao, ng, jw);
        k_hermitize<<<div_up(nk * nao * nao, 128), 128, 0, stream>>>(d_vj, nk,
                                                                     nao);

        k_zero<<<div_up(static_cast<int>(nmat), blk), blk, 0, stream>>>(
            d_vk, static_cast<int>(nmat));
        k_aodm<<<div_up(nk * nao * ng, blk), blk, 0, stream>>>(
            d_ao, d_dm, d_aodm, nao, ng, nk);
        for (int first = 0; first < nk * nk; first += batch) {
            int count = std::min(batch, nk * nk - first);
            int size = count * nao * nao * ng;
            k_phase<<<div_up(count * ng, blk), blk, 0, stream>>>(
                d_points, d_coords, d_phase, nk, ng, first, count);
            k_rho1<<<div_up(size, blk), blk, 0, stream>>>(
                d_ao, d_phase, d_rho1, nao, nk, ng, first, count);
            convolve(kplan, d_rho1, d_coul_k + static_cast<size_t>(first) * ng,
                     size, nao * nao);
            k_vrdm<<<div_up(count * nao * ng, blk), blk, 0, stream>>>(
                d_rho1, d_aodm, d_phase, d_vrdm, nao, nk, ng, first, count);
            k_k_accum<<<count * nao * nao * div_up(ng, blk), blk, 0, stream>>>(
                d_vrdm, d_ao, d_vk, nao, ng, nk, first, count, kw);
        }
        k_hermitize<<<div_up(nk * nao * nao, 128), 128, 0, stream>>>(d_vk, nk,
                                                                     nao);
        k_vhf<<<div_up(static_cast<int>(nmat), blk), blk, 0, stream>>>(
            d_vj, d_vk, d_vhf, static_cast<int>(nmat));
        check_cuda(cudaMemsetAsync(d_e, 0, sizeof(double), stream),
                   "reset trace");
        k_trace_energy<<<div_up(nmat, blk), blk, 0, stream>>>(d_dm, d_H, d_vhf,
                                                              nk, nao, d_e);
        if (!resident) {
            check_cuda(cudaMemcpyAsync(&e_ha, d_e, sizeof(double),
                                       cudaMemcpyDeviceToHost, stream),
                       "D2H e");
            check_cuda(cudaStreamSynchronize(stream), "sync e");
            e_ha += enuc;
        }
        // KSCF.get_fock, diis=None: F = H + vhf. Built after the energy so
        // the trace still sees the density that entered this iteration.
        k_fock<<<div_up(static_cast<int>(nmat), blk), blk, 0, stream>>>(
            d_H, d_vhf, d_F, static_cast<int>(nmat));
    }

    double energy() const { return e_ha; }

    double delta() {
        const double d = have_previous
                             ? std::abs(e_ha - previous)
                             : std::numeric_limits<double>::infinity();
        previous = e_ha;
        have_previous = true;
        return d;
    }
};

Engine* require_engine(Engine** slot) {
    if (!slot || !*slot)
        throw std::runtime_error("cuda::scf::KRHF: SCF engine is not open");
    return *slot;
}

/// One plan op for every SCF phase. Mix is the identity (`diis=None`).
class Stage : public cuda::Component {
  public:
    enum class Kind { Fock, Mix, Diag, Density, Check };

    Stage(Engine** slot, Kind kind) : slot_(slot), kind_(kind) {}

    std::string name() const override {
        switch (kind_) {
        case Kind::Fock:
            return "krhf_fock";
        case Kind::Mix:
            return "krhf_mix";
        case Kind::Diag:
            return "krhf_diagonalize";
        case Kind::Density:
            return "krhf_density";
        case Kind::Check:
            return "krhf_check";
        }
        throw std::logic_error("cuda::scf::KRHF: unknown stage");
    }

    void launch(const cuda::LaunchContext& ctx) override {
        if (!ctx.at(phase_of(kind_)) || kind_ == Kind::Mix)
            return;
        Engine& eng = *require_engine(slot_);
        if (kind_ == Kind::Fock) {
            eng.fock();
            return;
        }
        if (kind_ == Kind::Diag) {
            eng.diagonalize_fock(eng.d_F);
            return;
        }
        if (kind_ == Kind::Density) {
            eng.density();
            return;
        }
        if (eng.resident) {
            eng.bands.check(eng.d_e, eng.enuc, eng.tolerance, eng.stream);
            return;
        }
        if (!ctx.runtime.loop.metrics)
            throw std::runtime_error(
                "cuda::scf::KRHF: check stage has no ConvergenceMetrics");
        const double ha = eng.energy();
        const double dha = eng.delta();
        ctx.runtime.loop.metrics->energy = ha * units::kHartreeInEv;
        ctx.runtime.loop.metrics->energy_change = dha * units::kHartreeInEv;
    }

  private:
    static ATV::scf::Phase phase_of(Kind kind) {
        switch (kind) {
        case Kind::Fock:
            return ATV::scf::Phase::fock;
        case Kind::Mix:
            return ATV::scf::Phase::mix;
        case Kind::Diag:
            return ATV::scf::Phase::diagonalize;
        case Kind::Density:
            return ATV::scf::Phase::density;
        case Kind::Check:
            return ATV::scf::Phase::check;
        }
        throw std::logic_error("cuda::scf::KRHF: unknown stage");
    }

    Engine** slot_ = nullptr;
    Kind kind_ = Kind::Fock;
};

class EnergyDelta : public cuda::Criterion {
  public:
    explicit EnergyDelta(double tol_ha)
        : tol_ev_(tol_ha * units::kHartreeInEv) {}
    std::string name() const override { return "krhf_energy_delta"; }
    bool contributes_to_convergence() const override { return true; }
    ATV::Verdict verdict(const cuda::LoopState& s) override {
        if (s.metrics.energy_change < tol_ev_)
            return ATV::Verdict::Converged;
        return ATV::Verdict::Continue;
    }

  private:
    double tol_ev_ = 0.0;
};

template <typename Span>
void pull_position(Span col, const pos_t* primary, const pos_t* corr, int n,
                   cudaStream_t stream) {
    std::vector<pos_t> hi(static_cast<std::size_t>(n));
    std::vector<pos_t> lo(static_cast<std::size_t>(n), pos_t(0));
    check_cuda(cudaMemcpyAsync(hi.data(), primary,
                               sizeof(pos_t) * static_cast<std::size_t>(n),
                               cudaMemcpyDeviceToHost, stream),
               "D2H position");
    if constexpr (kPositionCorrection)
        check_cuda(cudaMemcpyAsync(lo.data(), corr,
                                   sizeof(pos_t) * static_cast<std::size_t>(n),
                                   cudaMemcpyDeviceToHost, stream),
                   "D2H position correction");
    check_cuda(cudaStreamSynchronize(stream), "sync position");
    for (int i = 0; i < n; ++i)
        col[i] = static_cast<std::decay_t<decltype(col[i])>>(
            load_position(hi.data(), lo.data(), i));
}

cpu::Frame host_geometry(const cuda::Frame& dev, cudaStream_t stream) {
    const int n = dev.n_atoms();
    if (n <= 0)
        throw std::runtime_error("cuda::scf::KRHF: device frame has no atoms");
    if (!dev.atoms.x || !dev.atoms.y || !dev.atoms.z)
        throw std::runtime_error(
            "cuda::scf::KRHF: device frame has no positions");
    if (!dev.atoms.atomic_number)
        throw std::runtime_error(
            std::string("cuda::scf::KRHF: device frame has no species "
                        "column; ")
            + atom_field_how_to("atomic_number"));
    if (!dev.box)
        throw std::runtime_error("cuda::scf::KRHF: device frame has no cell");
    if constexpr (kPositionCorrection) {
        if (!dev.atoms.x_corr || !dev.atoms.y_corr || !dev.atoms.z_corr)
            throw std::runtime_error(
                "cuda::scf::KRHF: device frame has no position correction");
    }
    cpu::Frame host(n);
    pull_position(host.span(kAtom_x), dev.atoms.x, dev.atoms.x_corr, n, stream);
    pull_position(host.span(kAtom_y), dev.atoms.y, dev.atoms.y_corr, n, stream);
    pull_position(host.span(kAtom_z), dev.atoms.z, dev.atoms.z_corr, n, stream);
    std::vector<int> types(static_cast<std::size_t>(n));
    check_cuda(cudaMemcpyAsync(types.data(), dev.atoms.atomic_number,
                               sizeof(int) * static_cast<std::size_t>(n),
                               cudaMemcpyDeviceToHost, stream),
               "D2H type");
    geom_t box[9];
    check_cuda(cudaMemcpyAsync(box, dev.box, 9 * sizeof(geom_t),
                               cudaMemcpyDeviceToHost, stream),
               "D2H cell");
    check_cuda(cudaStreamSynchronize(stream), "sync geometry");
    auto ty = host.span(kAtom_atomic_number);
    for (int i = 0; i < n; ++i)
        ty[i] = types[static_cast<std::size_t>(i)];
    Mat3 cell;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            cell(i, j) = box[i * 3 + j];
    host.box.set_cell(cell);
    return host;
}

void accumulate_energy(cuda::Frame& frame, double e_ev, cudaStream_t stream) {
    if (!frame.scalars)
        throw std::runtime_error(
            "cuda::scf::KRHF: device frame has no energy scalar");
    double e = 0.0;
    check_cuda(cudaMemcpyAsync(&e, &frame.scalars->energy, sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "D2H energy");
    check_cuda(cudaStreamSynchronize(stream), "sync energy");
    e += e_ev;
    check_cuda(cudaMemcpyAsync(&frame.scalars->energy, &e, sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "H2D energy");
    check_cuda(cudaStreamSynchronize(stream), "sync energy write");
}

} // namespace

struct KrhfLoop {
    cpu::scf::internal::KrhfFilling filling;
    Engine* eng = nullptr;
    std::unique_ptr<Engine> owned;
    Stage fock;
    Stage mix;
    Stage diag;
    Stage density;
    Stage check;
    EnergyDelta criterion;

    explicit KrhfLoop(double tol_ha)
        : fock(&eng, Stage::Kind::Fock), mix(&eng, Stage::Kind::Mix),
          diag(&eng, Stage::Kind::Diag), density(&eng, Stage::Kind::Density),
          check(&eng, Stage::Kind::Check), criterion(tol_ha) {}

    void release_engine() {
        owned.reset();
        eng = nullptr;
    }
};

KRHF::KRHF(cpu::scf::BasisSet basis_in, std::array<int, 3> k_mesh_in,
           int charge_in, double tol_in, int max_iter_in, double sigma_ha_in)
    : basis(basis_in), k_mesh(k_mesh_in), charge(charge_in), tol(tol_in),
      max_iter(max_iter_in), sigma_ha(sigma_ha_in),
      loop_(std::make_unique<KrhfLoop>(tol)) {
    if (!std::isfinite(sigma_ha) || sigma_ha < 0)
        throw std::invalid_argument(
            "KRHF: sigma_ha must be finite and nonnegative");
    this->on(ATV::scf::Phase::fock).add_ref(loop_->fock);
    this->on(ATV::scf::Phase::mix).add_ref(loop_->mix);
    this->on(ATV::scf::Phase::diagonalize).add_ref(loop_->diag);
    this->on(ATV::scf::Phase::density).add_ref(loop_->density);
    this->on(ATV::scf::Phase::check).add_ref(loop_->check);
    this->add_criterion_ref(loop_->criterion);
    this->build();
}

KRHF::~KRHF() { release_backend_(); }

KRHF::KRHF(KRHF&& other) noexcept
    : cuda::Driver<ATV::scf::Phase>(std::move(other)),
      cuda::DriverNode(std::move(other)), cuda::HF(std::move(other)),
      basis(other.basis), k_mesh(other.k_mesh), charge(other.charge),
      tol(other.tol), max_iter(other.max_iter), sigma_ha(other.sigma_ha),
      loop_(std::move(other.loop_)), energy_ha_(other.energy_ha_),
      iterations_(other.iterations_) {}

const std::vector<std::vector<double>>& KRHF::occupations() const {
    return loop_->filling.occupations;
}

std::optional<double> KRHF::chemical_potential() const {
    return loop_->filling.mu;
}
double KRHF::electron_count() const { return loop_->filling.electrons; }
double KRHF::entropy() const { return loop_->filling.entropy; }

void KRHF::build_on(cuda::Context&, cuda::Frame&) {
    if (this->plan().slots.empty())
        this->build();
}

void KRHF::destroy_on(cuda::Context&, cuda::Frame&) {
    if (loop_)
        loop_->release_engine();
}

void KRHF::release_backend_() {
    if (loop_)
        loop_->release_engine();
    if (!this->backend_)
        return;
    if (this->backend_->context().stream)
        this->backend_->sync();
    this->backend_->destroy_components();
    this->backend_->shutdown();
    this->backend_.reset();
    this->built_plugins_.clear();
}

void KRHF::step_stages_(cuda::Context& ctx, cuda::Frame& frame, int step) {
    struct Guard {
        bool& flag;
        explicit Guard(bool& f) : flag(f) { flag = true; }
        ~Guard() { flag = false; }
    } guard(this->launching_);
    for (const auto& plan_slot : this->plan().slots) {
        if (plan_slot.ops.empty())
            continue;
        for (const auto& op : plan_slot.ops) {
            if (!op.component)
                continue;
            cuda::LaunchContext lc{ctx, frame, plan_slot.phase, step};
            op.component->launch(lc);
        }
    }
}

int KRHF::drive(cuda::Context& ctx, cpu::Frame& host, cuda::Frame* device,
                int budget, Write write) {
    if (!(tol > 0.0) || max_iter < 1)
        throw std::runtime_error(
            "cuda::scf::KRHF: tol must be positive and max_iter >= 1");
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    if (!stream)
        throw std::runtime_error("cuda::scf::KRHF: no CUDA stream");
    loop_->owned = std::make_unique<Engine>();
    loop_->eng = loop_->owned.get();
    struct Release {
        KrhfLoop* loop = nullptr;
        ~Release() {
            if (loop)
                loop->release_engine();
        }
    } release{loop_.get()};
    bool capture = !device && criteria_.size() == 1
                   && criteria_.front() == &loop_->criterion;
    for (const auto& slot : plan().slots)
        capture &= slot.ops.size() == 1;
#ifdef ATV_GPU_HIP
    capture &= sigma_ha > 0;
#endif
    if (sigma_ha > 0 && !capture)
        throw std::invalid_argument(
            "KRHF: unsupported finite-temperature criterion or plan");
    loop_->owned->open(host, basis, k_mesh, charge, sigma_ha, tol, stream,
                       capture);

    const cuda::LoopServices saved = ctx.loop;
    ctx.loop.status = &this->status_;
    ctx.loop.metrics = &this->metrics_;
    struct Restore {
        cuda::Context& ctx;
        cuda::LoopServices saved;
        ~Restore() { ctx.loop = saved; }
    } restore{ctx, saved};
    this->status_.reset();
    this->metrics_ = ConvergenceMetrics{};

    const int cap = budget > 0 ? budget : max_iter;
    int executed = 0;
    bool ok = false;
    auto& e = *loop_->eng;
    std::vector<double> snapshot(e.bands.count);
    internal::KrhfState result{};
    if (capture) {
        for (const auto& slot : plan().slots) {
            if (slot.ops.size() != 1)
                throw std::invalid_argument(
                    "KRHF: expected one device stage per phase");
            const auto& op = slot.ops.front();
            if ((op.component != &loop_->fock && op.component != &loop_->mix
                 && op.component != &loop_->diag
                 && op.component != &loop_->density
                 && op.component != &loop_->check)
                || op.scheduling != Scheduling::blocking || op.frequency != 0
                || op.frequency_phase != 0)
                throw std::invalid_argument(
                    "KRHF: unsupported finite-temperature device stage");
        }
        check_cuda(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            "begin capture");
        try {
            step_stages_(ctx, backend_->frame(), 0);
            check_cuda(cudaGetLastError(), "capture stages");
        } catch (...) {
            cudaStreamEndCapture(stream, &e.graph);
            throw;
        }
        check_cuda(cudaStreamEndCapture(stream, &e.graph), "end capture");
        check_cuda(cudaGraphInstantiate(&e.exec, e.graph, 0), "instantiate");
#ifndef ATV_GPU_HIP
        check_cuda(cudaGraphUpload(e.exec, stream), "upload");
#endif
        auto publish = [](void* data) noexcept {
            auto& engine = *static_cast<Engine*>(data);
            {
                std::lock_guard lock(engine.mutex);
                engine.stopped |=
                    engine.pinned->accepted || engine.pinned->failed;
                --engine.outstanding;
            }
            engine.space.notify_one();
        };
        for (int it = 0; it < cap; ++it) {
            {
                std::unique_lock lock(e.mutex);
                e.space.wait(lock,
                             [&] { return e.stopped || e.outstanding < 2; });
                if (e.stopped)
                    break;
                ++e.outstanding;
            }
            check_cuda(cudaGraphLaunch(e.exec, stream), "replay");
            check_cuda(cudaMemcpyAsync(e.pinned, e.bands.state, sizeof(result),
                                       cudaMemcpyDeviceToHost, stream),
                       "publish verdict");
#ifdef ATV_GPU_HIP
            check_cuda(hipLaunchHostFunc(stream, publish, &e), "completion");
#else
            check_cuda(cudaLaunchHostFunc(stream, publish, &e), "completion");
#endif
        }
        check_cuda(cudaMemcpyAsync(&result, e.bands.state, sizeof(result),
                                   cudaMemcpyDeviceToHost, stream),
                   "retrieve status");
    } else {
        for (int it = 0; it < cap; ++it) {
            this->mutable_outer_status().reset();
            // Standalone walks the plan the backend loaded in setup_pass.
            // Nested has no backend, so the plan is walked here.
            if (device)
                step_stages_(ctx, *device, it);
            else
                this->step_once(it);
            ++executed;
            const ATV::Verdict verdict =
                device ? this->poll_criteria_(it, *device, ctx)
                       : this->poll_criteria_(it);
            if (verdict != ATV::Verdict::Continue) {
                ok = this->converged();
                break;
            }
        }
    }
    check_cuda(cudaMemcpyAsync(snapshot.data(), e.bands.snapshot,
                               snapshot.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "retrieve occupations");
    check_cuda(cudaStreamSynchronize(stream), "retrieve");
    if (capture) {
        if (result.failed)
            throw std::runtime_error(
                "KRHF: eigensolver, energy or Fermi filling failure");
        metrics_.energy = result.energy * units::kHartreeInEv;
        metrics_.energy_change = result.delta * units::kHartreeInEv;
        metrics_.residual = result.residual;
        executed = result.iteration;
        ok = result.accepted
             && poll_criteria_(executed - 1) == ATV::Verdict::Converged;
    }
    if (!ok)
        throw std::runtime_error("cuda::scf::KRHF: SCF did not converge in "
                                 + std::to_string(cap) + " iterations");
    auto& filling = loop_->filling;
    filling.occupations.resize(e.nk);
    auto band = snapshot.begin();
    for (int k = 0; k < e.nk; ++k) {
        filling.occupations[k].assign(band, band + e.nmo[k]);
        band += e.nmo[k];
    }
    if (sigma_ha > 0 && e.nocc < e.bands.count)
        filling.mu = result.evaluated.mu;
    else
        filling.mu.reset();
    filling.entropy = result.evaluated.entropy;
    filling.electrons =
        sigma_ha > 0 ? result.evaluated.electrons : 2. * e.nocc / e.nk;
    energy_ha_ = capture ? result.energy : e.energy();
    iterations_ = executed;
    if (write == Write::Accumulate) {
        if (!device)
            throw std::runtime_error(
                "cuda::scf::KRHF: nested run has no device frame");
        accumulate_energy(*device, energy_ha_ * units::kHartreeInEv, stream);
    } else if (write == Write::Overwrite) {
        const double e_ev = energy_ha_ * units::kHartreeInEv;
        host.meta.get(kEnergy) = e_ev;
        host.meta.get(kEnergyElectronic) = e_ev;
    }
    return executed;
}

void KRHF::run(const cpu::Frame& frame) {
    if (units::needs_conversion(frame, "electronic")) {
        auto native = units::convert(frame, "electronic");
        run(std::as_const(native));
        return;
    }
    cpu::Frame scratch(frame);
    this->setup_pass(scratch);
    try {
        drive(this->backend_->context(), scratch, nullptr, max_iter,
              Write::None);
        release_backend_();
    } catch (...) {
        release_backend_();
        throw;
    }
}

void KRHF::run(cpu::Frame& frame) {
    if (units::needs_conversion(frame, "electronic")) {
        units::evaluate_in(frame, "electronic",
                           [&](cpu::Frame& native) { run(native); });
        return;
    }
    this->setup_pass(frame);
    try {
        drive(this->backend_->context(), frame, nullptr, max_iter,
              Write::Overwrite);
        release_backend_();
    } catch (...) {
        release_backend_();
        throw;
    }
}

int KRHF::run_nested_erased(cuda::Context& ctx, cuda::Frame& frame,
                            int budget) {
    if (sigma_ha > 0)
        throw std::invalid_argument(
            "KRHF: Fermi filling requires standalone run(Frame)");
    auto* stream = static_cast<cudaStream_t>(ctx.stream);
    cpu::Frame host = host_geometry(frame, stream);
    return drive(ctx, host, &frame, budget, Write::Accumulate);
}

cpu::scf::GradientResult KRHF::forces(cpu::Frame& /*frame*/) {
    throw std::runtime_error(
        "cuda::scf::KRHF::forces: analytic k-point nuclear forces are not "
        "implemented (missing kernel krhf_nuclear_forces)");
}

} // namespace scf
} // namespace cuda
} // namespace ATV
