/// @file cuda/semiempirical/gfn1_geometry.cu
/// @brief GFN1 geometry and stationary free-energy derivative excluding D3.
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/ipea_tables.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_geometry.cuh"
#include <cmath>
#include <numbers>

namespace ATV::cuda::semiempirical::internal {
namespace {
using G = Gfn1Geometry;
using namespace ATV::cpu::semiempirical::basis_data;
static_assert(kGfn1GExp == 2 && kGfn1RepKExp == 1.5);
static_assert(kIpeaGExp == 1 && kIpeaRepKExp == kGfn1RepKExp
              && kIpeaD3k1 == kGfn1D3k1);
using Sum = cub::BlockReduce<double, kDefaultBlock>;

__device__ double separation(G g, int a, int b, G::Vector& d) {
    double rr = 0;
    for (int k = 0; k < 3; ++k) {
        d.x[k] = g.xyz[a].x[k] - g.xyz[b].x[k];
        rr += d.x[k] * d.x[k];
    }
    return rr;
}

__device__ double coordination(double r, double rcov) {
    return 1. / (1. + exp(-kGfn1D3k1 * (rcov / r - 1.)));
}

__device__ double repulsive(G::Atom a, G::Atom b, double r, double& exponent) {
    exponent = sqrt(a.alpha * b.alpha * r) * r;
    return a.zeff * b.zeff * exp(-exponent) / r;
}

__global__ void onsite_terms(G g, int nat) {
    const int a = blockIdx.x;
    double cn = 0, rep = 0;
    for (int b = threadIdx.x; b < nat; b += kDefaultBlock) {
        if (a == b)
            continue;
        G::Vector d;
        const double r = sqrt(separation(g, a, b, d));
        if (!g.ipea.count || r <= 25.)
            cn += coordination(r, g.atoms[a].rcov + g.atoms[b].rcov);
        double exponent;
        rep += repulsive(g.atoms[a], g.atoms[b], r, exponent);
    }
    __shared__ Sum::TempStorage buf;
    const double total = Sum(buf).Sum(cn);
    __syncthreads();
    const double energy = Sum(buf).Sum(rep);
    if (!threadIdx.x) {
        g.repulsion[a] = 0.5 * energy;
        for (int i = g.ipea.first(a); i < g.ipea.first(a + 1); ++i)
            g.onsite[i] = g.shells[i].level - g.shells[i].kcn * total;
    }
}

// One thread per lower triangular shell pair. Each AO pair shares its
// Gaussian factor across the overlap and all three derivatives.
template <bool deriv>
__global__ void matrices(G g, int m, int n) {
    const int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= m * m)
        return;
    const int i = ij / m, j = ij % m;
    if (i < j)
        return;
    const auto u = g.shells[i], v = g.shells[j];
    const int a = g.ipea.atom(i), b = g.ipea.atom(j);
    G::Vector d;
    const double rr = separation(g, a, b, d);
    const double inv = 0.5 * (1 / u.hardness + 1 / v.hardness);
    g.gamma[ij] = g.gamma[j * m + i] =
        g.ipea.count ? 1 / (sqrt(rr) + inv) : 1 / sqrt(rr + inv * inv);
    double scale = 1;
    if (a != b) {
        const double t =
            sqrt(sqrt(rr) / (g.atoms[a].radius + g.atoms[b].radius));
        scale = g.hscale[ij] * (1 + u.poly * t) * (1 + v.poly * t);
    }
    g.scale[ij] = g.scale[j * m + i] = scale;
    const double h = 0.5 * (g.onsite[i] + g.onsite[j]) * scale;
    for (int x = 0; x < u.size; ++x)
        for (int y = 0; y < v.size; ++y) {
            if (i == j && x < y)
                continue;
            double s = 0;
            G::Vector ds{};
            for (int l = u.first; l < u.first + u.count; ++l) {
                const auto p = g.primitives[l];
                for (int z = v.first; z < v.first + v.count; ++z) {
                    const auto q = g.primitives[z];
                    if (g.ipea.count
                        && p.exponent * q.exponent * rr
                               > 25. * (p.exponent + q.exponent))
                        continue;
                    const double invsum = 1 / (p.exponent + q.exponent);
                    const double mu = p.exponent * q.exponent * invsum;
                    const double norm = std::numbers::pi * invsum;
                    const double base = p.coefficient * q.coefficient * norm
                                        * sqrt(norm) * exp(-mu * rr);
                    const double left = u.size == 1 ? 0. : -q.exponent * invsum;
                    const double right = v.size == 1 ? 0. : p.exponent * invsum;
                    const double X = u.size == 1 ? 1. : left * d.x[x];
                    const double Y = v.size == 1 ? 1. : right * d.x[y];
                    const double term =
                        base
                        * (X * Y
                           + (u.size == 3 && v.size == 3 && x == y
                                  ? 0.5 * invsum
                                  : 0.));
                    s += term;
                    if constexpr (deriv) {
                        for (int k = 0; k < 3; ++k)
                            ds.x[k] -= 2 * mu * d.x[k] * term;
                        ds.x[x] += base * left * Y;
                        ds.x[y] += base * right * X;
                    }
                }
            }
            const int ab = (u.ao + x) * n + v.ao + y,
                      ba = (v.ao + y) * n + u.ao + x;
            g.overlap[ab] = g.overlap[ba] = s;
            g.h0[ab] = g.h0[ba] = s * h;
            if constexpr (deriv) {
                g.ds[ab] = ds;
                for (int k = 0; k < 3; ++k)
                    g.ds[ba].x[k] = -ds.x[k];
            }
        }
}

__global__ void cn_response(G g, int m, int n, const double* p,
                            double* response) {
    const int a = blockIdx.x;
    double value = 0;
    for (int j = threadIdx.x; j < m; j += kDefaultBlock) {
        const auto v = g.shells[j];
        for (int i = g.ipea.first(a); i < g.ipea.first(a + 1); ++i) {
            const auto u = g.shells[i];
            double ps = 0;
            for (int x = u.ao; x < u.ao + u.size; ++x)
                for (int y = v.ao; y < v.ao + v.size; ++y)
                    ps += p[x * n + y] * g.overlap[x * n + y];
            value -= u.kcn * g.scale[i * m + j] * ps;
        }
    }
    __shared__ Sum::TempStorage buf;
    const double total = Sum(buf).Sum(value);
    if (!threadIdx.x)
        response[a] = total;
}

// An isolated AO forms its own exact block in S and H. The off-block
// density and energy-weighted density vanish even when dS is nonzero.
__global__ void coupled_rows(G g, int n) {
    int i = blockIdx.x;
    bool coupled = false;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        coupled |= i != j && g.overlap[i * n + j] != 0;
    int any = __syncthreads_or(coupled);
    if (!threadIdx.x)
        g.coupled[i] = any;
}

__global__ void contract_gradient(G g, int nat, int n, const double* p,
                                  const double* w, const double* potential,
                                  const double* q, const double* response,
                                  G::Vector* result) {
    const int a = blockIdx.x;
    const auto A = g.atoms[a];
    using Vec = ::cuda::std::array<double, 3>;
    Vec grad{};
    for (int b = threadIdx.x; b < nat; b += kDefaultBlock) {
        if (a == b)
            continue;
        const auto B = g.atoms[b];
        G::Vector d;
        const double rr = separation(g, a, b, d), r = sqrt(rr);
        const double rcov = A.rcov + B.rcov;
        const double f = g.ipea.count && r > 25. ? 0. : coordination(r, rcov);
        double exponent;
        const double rep = repulsive(A, B, r, exponent);
        // Radial derivatives divided by r, multiplied by A-B below.
        double radial = -(response[a] + response[b]) * f * (1 - f) * kGfn1D3k1
                            * rcov / (rr * r)
                        - rep * (1 + kGfn1RepKExp * exponent) / rr;
        const double t = sqrt(r / (A.radius + B.radius));
        for (int i = g.ipea.first(a); i < g.ipea.first(a + 1); ++i)
            for (int j = g.ipea.first(b); j < g.ipea.first(b + 1); ++j) {
                const auto u = g.shells[i], v = g.shells[j];
                const int ij = i * (g.ipea.count ? g.ipea.count : 2 * nat) + j;
                const double gamma = g.gamma[ij];
                radial -= q[i] * q[j] * gamma * gamma
                          * (g.ipea.count ? 1 / r : gamma);
                const double h = 0.5 * (g.onsite[i] + g.onsite[j]);
                const double slope =
                    g.hscale[ij] * (u.poly + v.poly + 2 * u.poly * v.poly * t)
                    * 0.5 * t / rr;
                const double coeff =
                    h * g.scale[ij] + 0.5 * (potential[i] + potential[j]);
                for (int x = u.ao; x < u.ao + u.size; ++x)
                    for (int y = v.ao; y < v.ao + v.size; ++y) {
                        if (g.coupled && (!g.coupled[x] || !g.coupled[y]))
                            continue;
                        const int xy = x * n + y;
                        radial += 2 * p[xy] * h * slope * g.overlap[xy];
                        for (int k = 0; k < 3; ++k)
                            grad[k] +=
                                2 * (p[xy] * coeff - w[xy]) * g.ds[xy].x[k];
                    }
            }
        for (int k = 0; k < 3; ++k)
            grad[k] += radial * d.x[k];
    }
    using Reduce = cub::BlockReduce<Vec, kDefaultBlock>;
    __shared__ Reduce::TempStorage buf;
    const auto total = Reduce(buf).Reduce(grad, SumComponents<double, 3>{});
    if (!threadIdx.x)
        for (int k = 0; k < 3; ++k)
            result[a].x[k] = total[k];
}
} // namespace

void Gfn1Geometry::update(int nat, int nao, cudaStream_t stream) const {
    onsite_terms<<<nat, kDefaultBlock, 0, stream>>>(*this, nat);
    ATV_CUDA_CHECK(cudaGetLastError());
    const int m = ipea.count ? ipea.count : 2 * nat;
    const int blocks = grid_size(m * m);
    if (ds)
        matrices<true><<<blocks, kDefaultBlock, 0, stream>>>(*this, m, nao);
    else
        matrices<false><<<blocks, kDefaultBlock, 0, stream>>>(*this, m, nao);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1Geometry::gradient(int nat, int nao, const double* p, const double* w,
                            const double* v, const double* q, double* scratch,
                            Vector* result, cudaStream_t stream) const {
    if (coupled) {
        coupled_rows<<<nao, kDefaultBlock, 0, stream>>>(*this, nao);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    cn_response<<<nat, kDefaultBlock, 0, stream>>>(
        *this, ipea.count ? ipea.count : 2 * nat, nao, p, scratch);
    ATV_CUDA_CHECK(cudaGetLastError());
    contract_gradient<<<nat, kDefaultBlock, 0, stream>>>(*this, nat, nao, p, w,
                                                         v, q, scratch, result);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::semiempirical::internal
