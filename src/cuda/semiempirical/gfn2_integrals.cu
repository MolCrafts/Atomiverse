/// @file cuda/semiempirical/gfn2_integrals.cu
/// @brief Cartesian s/p Gaussian products and the molecular GFN2 reference Hamiltonian.
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "gfn2_integrals.cuh"
#include <cmath>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
using G = Gfn2Data;

struct Moments
{
    double overlap;
    G::Vector dip;
    G::Tensor quad;
};

// P is the Gaussian product center relative to A. Integration by parts
// supplies one correction for each p factor. The isotropic second moment
// drops out of the traceless quadrupole at either center.
__device__ Moments contract(const G::Product& product, const G::Shell& u, const G::Shell& v, int i, int j, G::Vector ab,
                            double rr)
{
    Moments m{};
    const int lane = warp::lane();
    if (lane < 16)
    {
        const double t = product.variance[lane];
        const double w = product.weight[lane] * exp(product.exponent[lane] * rr);
        const double shift = product.center[lane];
        const double x = u.l ? shift * ab.x[i] : 1.;
        const double y = v.l ? (1. + shift) * ab.x[j] : 1.;
        const double s = x * y + (u.l && v.l && i == j ? t : 0.);
        m.overlap += w * s;
        double center[3];
        double correction[3];
#pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            center[k] = shift * ab.x[k];
            correction[k] = t * ((u.l && i == k ? y : 0.) + (v.l && j == k ? x : 0.));
            m.dip.x[k] += w * (s * center[k] + correction[k]);
        }
#pragma unroll
        for (int k = 0; k < 3; ++k)
        {
#pragma unroll
            for (int l = 0; l <= k; ++l)
            {
                const int second =
                    u.l && v.l ? static_cast<int>(i == k && j == l) + static_cast<int>(j == k && i == l) : 0;
                const double value =
                    center[k] * (s * center[l] + correction[l]) + center[l] * correction[k] + t * t * second;
                m.quad.x[k * (k + 1) / 2 + l] += w * value;
            }
        }
    }
    const auto group = warp::subgroup();
    m.overlap = warp::reduce(group, m.overlap, warp::Plus<double>{});
#pragma unroll
    for (double& x : m.dip.x)
        x = warp::reduce(group, x, warp::Plus<double>{});
#pragma unroll
    for (double& x : m.quad.x)
        x = warp::reduce(group, x, warp::Plus<double>{});
    return m;
}

__device__ void store(G g, int index, Moments m, double h)
{
    g.overlap[index] = m.overlap;
    g.h0[index] = h * m.overlap;
    g.dipole[index] = m.dip;
    const double trace = 0.5 * (m.quad.x[0] + m.quad.x[2] + m.quad.x[5]);
#pragma unroll
    for (int k = 0; k < 6; ++k)
        g.quadrupole[index].x[k] = 1.5 * m.quad.x[k] - (k == 0 || k == 2 || k == 5 ? trace : 0.);
}

// One subgroup per lower-triangle AO pair, one lane per primitive product.
// Translate the contracted moments once for the reverse pair.
__global__ void integrals(G g)
{
    const int mu = blockIdx.y;
    const int slot = (blockIdx.x * blockDim.x + threadIdx.x) / warp::kSubgroupSize;
    if (slot >= 4 * g.atoms || *g.error)
        return;
    const int a = g.ao_atom[mu];
    const int b = g.partners[a * g.atoms + slot / 4];
    const int nu = g.atom[b].first_ao + slot % 4;
    if ((g.atom[b].z == 1 && slot % 4) || nu > mu)
        return;
    const int i = g.ao_shell[mu];
    const int j = g.atom[b].first_shell + (slot % 4 ? 1 : 0);
    const auto& u = g.shell[i];
    const auto& v = g.shell[j];
    G::Vector ab;
    double rr = 0.;
#pragma unroll
    for (int k = 0; k < 3; ++k)
    {
        ab.x[k] = g.xyz[a].x[k] - g.xyz[b].x[k];
        rr += ab.x[k] * ab.x[k];
    }
    const auto& product = g.product[u.kind * G::kinds + v.kind];
    const double r = sqrt(sqrt(rr) * product.inverse_radius);
    const double poly = (1. + u.poly * r) * (1. + v.poly * r);
    const double h = 0.5 * (g.onsite[i] + g.onsite[j]) * (a == b ? 1. : product.coupling * poly);
    auto m = contract(product, u, v, mu - u.ao, nu - v.ao, ab, rr);
    if (warp::lane())
        return;
    store(g, mu * g.orbitals + nu, m, h);
    if (mu == nu)
        return;
#pragma unroll
    for (int k = 0; k < 3; ++k)
    {
#pragma unroll
        for (int l = 0; l <= k; ++l)
        {
            m.quad.x[k * (k + 1) / 2 + l] +=
                ab.x[k] * m.dip.x[l] + ab.x[l] * m.dip.x[k] + ab.x[k] * ab.x[l] * m.overlap;
        }
    }
#pragma unroll
    for (int k = 0; k < 3; ++k)
        m.dip.x[k] += ab.x[k] * m.overlap;
    store(g, nu * g.orbitals + mu, m, h);
}
} // namespace

void gfn2_integrals(Gfn2Data data, cudaStream_t stream)
{
    constexpr int block = 2 * warp::kSubgroupSize;
    const dim3 grid(grid_size(4 * data.atoms, block / warp::kSubgroupSize), data.orbitals);
    integrals<<<grid, block, 0, stream>>>(data);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace ATV::cuda::semiempirical::internal
