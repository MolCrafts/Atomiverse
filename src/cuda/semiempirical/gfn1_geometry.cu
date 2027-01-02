/// @file cuda/semiempirical/gfn1_geometry.cu
/// @brief GFN1 geometry and stationary free-energy derivative excluding D3.
#include "atomiverse/cpu/semiempirical/basis_data/gfn1_tables.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn1_geometry.cuh"
#include "atomiverse/electronic/internal/gfn1_range.h"
#include "gfn1_overlap.cuh"

#include <cmath>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
using ATV::electronic::internal::kShortRangeBohr;

using G = Gfn1Geometry;
using namespace ATV::cpu::semiempirical::basis_data;
static_assert(kGfn1GExp == 2 && kGfn1RepKExp == 1.5);
using Sum = cub::BlockReduce<double, kDefaultBlock>;

__device__ double separation(G g, int a, int b, G::Vector& d)
{
    double rr = 0;
    for (int k = 0; k < 3; ++k)
    {
        d.x[k] = g.xyz[a].x[k] - g.xyz[b].x[k];
        rr += d.x[k] * d.x[k];
    }
    return rr;
}

__device__ double coordination(double r, double rcov) { return 1. / (1. + exp(-kGfn1D3k1 * (rcov / r - 1.))); }

__device__ double repulsive(G::Atom a, G::Atom b, double r, double& exponent)
{
    exponent = sqrt(a.alpha * b.alpha * r) * r;
    return a.zeff * b.zeff * exp(-exponent) / r;
}

__global__ void onsite_terms(G g, int nat)
{
    const int a = blockIdx.x;
    double cn = 0;
    double rep = 0;
    for (int slot = threadIdx.x; slot < nat; slot += kDefaultBlock)
    {
        const int b = g.partner(a, slot, nat);
        if (a == b)
            continue;
        G::Vector d;
        const double r = sqrt(separation(g, a, b, d));
        if (!g.ipea && r > kShortRangeBohr)
            continue;
        if (r <= kShortRangeBohr)
            cn += coordination(r, g.atoms[a].rcov + g.atoms[b].rcov);
        double exponent = 0.0;
        rep += repulsive(g.atoms[a], g.atoms[b], r, exponent);
    }
    __shared__ Sum::TempStorage buf;
    const double total = Sum(buf).Sum(cn);
    __syncthreads();
    const double energy = Sum(buf).Sum(rep);
    if (!threadIdx.x)
    {
        g.repulsion[a] = 0.5 * energy;
        for (int i = g.layout.first[a]; i < g.layout.first[a + 1]; ++i)
            g.onsite[i] = g.shells[i].level - g.shells[i].kcn * total;
    }
}

// One thread per lower triangular shell pair. Each AO pair shares its
// Gaussian factor across the overlap and all three derivatives.
template <bool deriv, bool field>
__global__ void matrices(G g, int m, int n, int nat)
{
    const int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= m * m)
        return;
    const int i = ij / m;
    const int j = ij % m;
    if (i < j)
        return;
    const auto u = g.shells[i];
    const auto v = g.shells[j];
    const int a = g.layout.atom[i];
    const int b = g.partner(a, g.layout.atom[j], nat);
    G::Vector d;
    const double rr = separation(g, a, b, d);
    const double inv = 0.5 * (1 / u.hardness + 1 / v.hardness);
    g.gamma[ij] = g.gamma[j * m + i] = g.ipea ? 1 / (sqrt(rr) + inv) : 1 / sqrt(rr + inv * inv);
    double scale = 1;
    if (a != b)
    {
        const double t = sqrt(sqrt(rr) / (g.atoms[a].radius + g.atoms[b].radius));
        scale = g.hscale[ij] * (1 + u.poly * t) * (1 + v.poly * t);
    }
    g.scale[ij] = g.scale[j * m + i] = scale;
    const double h = 0.5 * (g.onsite[i] + g.onsite[j]) * scale;
    const Gfn1Overlap overlap(g.primitives, u, v, rr);
    for (int x = 0; x < u.size; ++x)
    {
        for (int y = 0; y < v.size; ++y)
        {
            if (i == j && x < y)
                continue;
            G::Vector ds{};
            const double s = overlap.value<deriv>(u.size, v.size, x, y, d, ds);
            double shift = 0;
            G::Vector dshift{};
            if constexpr (field)
                shift = field_moment<deriv>(g.primitives, u, v, x, y, d, rr, g.field, dshift);
            const int ab = (u.ao + x) * n + v.ao + y;
            const int ba = (v.ao + y) * n + u.ao + x;
            g.overlap[ab] = g.overlap[ba] = s;
            g.h0[ab] = g.h0[ba] = s * h + shift;
            if constexpr (deriv)
            {
                g.ds[ab] = ds;
                // Both derivatives are antisymmetric. Use the redundant
                // triangle for the field derivative without another AO matrix.
                for (int k = 0; k < 3; ++k)
                    g.ds[ba].x[k] = field ? dshift.x[k] : -ds.x[k];
            }
        }
    }
}

__global__ void cn_response(G g, int m, int n, const double* p, double* response)
{
    const int a = blockIdx.x;
    double value = 0;
    for (int j = threadIdx.x; j < m; j += kDefaultBlock)
    {
        const auto v = g.shells[j];
        for (int i = g.layout.first[a]; i < g.layout.first[a + 1]; ++i)
        {
            const auto u = g.shells[i];
            double ps = 0;
            for (int x = u.ao; x < u.ao + u.size; ++x)
            {
                for (int y = v.ao; y < v.ao + v.size; ++y)
                    ps += p[x * n + y] * g.overlap[x * n + y];
            }
            value -= u.kcn * g.scale[i * m + j] * ps;
        }
    }
    __shared__ Sum::TempStorage buf;
    const double total = Sum(buf).Sum(value);
    if (!threadIdx.x)
        response[a] = total;
}

// The field derivative and dS change sign together on exchanging centers.
__device__ void contract_derivatives(G g, int n, int x, int y, double p, double w, double coeff,
                                     ::cuda::std::array<double, 3>& grad)
{
    const int xy = x * n + y;
    const double weight = 2 * (p * coeff - w);
    if (g.has_field())
    {
        const int yx = y * n + x;
        const auto ds = g.ds[x > y ? xy : yx];
        const auto dshift = g.ds[x > y ? yx : xy];
        for (int k = 0; k < 3; ++k)
            grad[k] += (x > y ? 1. : -1.) * (weight * ds.x[k] + 2 * p * dshift.x[k]);
    }
    else
    {
        for (int k = 0; k < 3; ++k)
            grad[k] += weight * g.ds[xy].x[k];
    }
}

__global__ void contract_gradient(G g, int nat, int n, const double* p, const double* w, const double* potential,
                                  const double* q, const double* response, G::Vector* result)
{
    const int a = blockIdx.x;
    const auto A = g.atoms[a];
    using Vec = ::cuda::std::array<double, 3>;
    Vec grad{};
    for (int slot = threadIdx.x; slot < nat; slot += kDefaultBlock)
    {
        const int b = g.partner(a, slot, nat);
        if (a == b)
            continue;
        const auto B = g.atoms[b];
        G::Vector d;
        const double rr = separation(g, a, b, d);
        const double r = sqrt(rr);
        double radial = 0;
        if (g.ipea || r <= kShortRangeBohr)
        {
            const double rcov = A.rcov + B.rcov;
            const double f = r <= kShortRangeBohr ? coordination(r, rcov) : 0.;
            double exponent = 0.0;
            const double rep = repulsive(A, B, r, exponent);
            // Radial derivatives divided by r, multiplied by A-B below.
            radial = -(response[a] + response[b]) * f * (1 - f) * kGfn1D3k1 * rcov / (rr * r) -
                     rep * (1 + kGfn1RepKExp * exponent) / rr;
        }
        const double t = sqrt(r / (A.radius + B.radius));
        for (int i = g.layout.first[a]; i < g.layout.first[a + 1]; ++i)
        {
            for (int j = g.layout.first[b]; j < g.layout.first[b + 1]; ++j)
            {
                const auto u = g.shells[i];
                const auto v = g.shells[j];
                const int ij = i * g.layout.count + j;
                const double gamma = g.gamma[ij];
                radial -= q[i] * q[j] * gamma * gamma * (g.ipea ? 1 / r : gamma);
                const double h = 0.5 * (g.onsite[i] + g.onsite[j]);
                const double slope = g.hscale[ij] * (u.poly + v.poly + 2 * u.poly * v.poly * t) * 0.5 * t / rr;
                const double coeff = h * g.scale[ij] + 0.5 * (potential[i] + potential[j]);
                for (int x = u.ao; x < u.ao + u.size; ++x)
                {
                    for (int y = v.ao; y < v.ao + v.size; ++y)
                    {
                        const int xy = x * n + y;
                        radial += 2 * p[xy] * h * slope * g.overlap[xy];
                        contract_derivatives(g, n, x, y, p[xy], w[xy], coeff, grad);
                    }
                }
            }
        }
        for (int k = 0; k < 3; ++k)
            grad[k] += radial * d.x[k];
    }
    using Reduce = cub::BlockReduce<Vec, kDefaultBlock>;
    __shared__ Reduce::TempStorage buf;
    const auto total = Reduce(buf).Reduce(grad, SumComponents<double, 3>{});
    if (!threadIdx.x)
    {
        // The potential already includes the overlap response. Differentiate
        // the site potential itself with the accepted electron excess.
        double excess = 0;
        for (int i = g.layout.first[a]; i < g.layout.first[a + 1]; ++i)
            excess += q[i];
        for (int k = 0; k < 3; ++k)
            result[a].x[k] = total[k] + excess * g.field.x[k];
    }
}
} // namespace

void Gfn1Geometry::update(int nat, int nao, cudaStream_t stream) const
{
    onsite_terms<<<nat, kDefaultBlock, 0, stream>>>(*this, nat);
    ATV_CUDA_CHECK(cudaGetLastError());
    const int m = layout.count;
    const int blocks = grid_size(m * m);
    const auto launch = [&]<bool deriv>() {
        if (has_field())
        {
            matrices<deriv, true><<<blocks, kDefaultBlock, 0, stream>>>(*this, m, nao, nat);
        }
        else
        {
            matrices<deriv, false><<<blocks, kDefaultBlock, 0, stream>>>(*this, m, nao, nat);
        }
    };
    if (ds)
    {
        launch.template operator()<true>();
    }
    else
    {
        launch.template operator()<false>();
    }
    ATV_CUDA_CHECK(cudaGetLastError());
}

void Gfn1Geometry::gradient(int nat, int nao, const double* p, const double* w, const double* v, const double* q,
                            double* scratch, Vector* result, cudaStream_t stream) const
{
    cn_response<<<nat, kDefaultBlock, 0, stream>>>(*this, layout.count, nao, p, scratch);
    ATV_CUDA_CHECK(cudaGetLastError());
    contract_gradient<<<nat, kDefaultBlock, 0, stream>>>(*this, nat, nao, p, w, v, q, scratch, result);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::semiempirical::internal
