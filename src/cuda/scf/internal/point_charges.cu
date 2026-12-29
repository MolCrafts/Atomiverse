/// @file cuda/scf/internal/point_charges.cu
/// @brief Embedding of an RHF calculation in point charges on the device.

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/point_charges.cuh"
#include "gto_primitives.cuh"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cuda::scf::internal
{
namespace
{
constexpr int site_threads = 64;
using SiteReduce = cub::BlockReduce<double, site_threads>;

// Each block owns an unordered AO pair. Each lane contracts a strided
// sequence of sites. Only the final reduced matrix element is published.
template <bool forces>
__global__ void embedding_ao(SCFWorkspace ws, const cpu::EmbeddingSite* sites, int count, cpu::EmbeddingForce* reaction)
{
    const int pair = blockIdx.x;
    const int i = static_cast<int>((sqrt(8.0 * pair + 1) - 1) * 0.5);
    const int j = pair - i * (i + 1) / 2;
    const int si = ws.d_ao_shell[i];
    const int sj = ws.d_ao_shell[j];
    const int p = ws.n_prim;
    int a[3];
    int b[3];
    cart_ang_device(ws.d_shell_L[si], ws.d_ao_cart[i], a);
    cart_ang_device(ws.d_shell_L[sj], ws.d_ao_cart[j], b);
    double potential = 0;
    double da[3]{};
    double db[3]{};
    double weight = 0;
    if constexpr (forces)
        weight = -(i == j ? 1 : 2) * ws.P[i + j * ws.n] * units::kHartreePerBohrInEvPerAngstrom;
    for (int c = threadIdx.x; c < count; c += site_threads)
    {
        const auto site = sites[c];
        const double pos[] = {site.x, site.y, site.z};
        double dc[3]{};
        potential += sp_attraction<forces ? Attraction::AllCenters : Attraction::Value>(
            a, b, ws.d_shell_alpha + si * p, ws.d_shell_coeff + si * p, ws.d_shell_center + 3 * si,
            ws.d_shell_alpha + sj * p, ws.d_shell_coeff + sj * p, ws.d_shell_center + 3 * sj, p, pos, site.q, dc, da,
            db);
        if constexpr (forces)
        {
            atomicAdd(&reaction[c].fx, weight * dc[0]);
            atomicAdd(&reaction[c].fy, weight * dc[1]);
            atomicAdd(&reaction[c].fz, weight * dc[2]);
        }
    }
    __shared__ SiteReduce::TempStorage scratch;
    if constexpr (forces)
    {
        for (int d = 0; d < 3; ++d)
        {
            const double fa = SiteReduce(scratch).Sum(weight * da[d]);
            __syncthreads();
            const double fb = SiteReduce(scratch).Sum(weight * db[d]);
            __syncthreads();
            if (threadIdx.x == 0)
            {
                atomicAdd(ws.d_gradient + d * ws.natm + ws.d_shell_atom[si], fa);
                atomicAdd(ws.d_gradient + d * ws.natm + ws.d_shell_atom[sj], fb);
            }
        }
    }
    else
    {
        const double v = SiteReduce(scratch).Sum(potential);
        if (threadIdx.x == 0)
        {
            ws.Hcore[i + j * ws.n] += v;
            if (i != j)
                ws.Hcore[j + i * ws.n] += v;
        }
    }
}

// One block per site visits all nuclei and optionally the lower site triangle.
template <bool forces>
__global__ void embedding_coulomb(SCFWorkspace ws, const cpu::EmbeddingSite* sites, bool self,
                                  cpu::EmbeddingForce* reaction, int* singular)
{
    const int c = blockIdx.x;
    const auto site = sites[c];
    double energy = 0;
    for (int k = threadIdx.x; k < ws.natm + (self ? c : 0); k += site_threads)
    {
        const int j = k - ws.natm;
        const auto other = j >= 0 ? sites[j]
                                  : cpu::EmbeddingSite{ws.d_atom_pos[3 * k], ws.d_atom_pos[3 * k + 1],
                                                       ws.d_atom_pos[3 * k + 2], static_cast<double>(ws.d_atom_Z[k])};
        const double x = site.x - other.x;
        const double y = site.y - other.y;
        const double z = site.z - other.z;
        const double r2 = x * x + y * y + z * z;
        if (r2 == 0)
        {
            atomicExch(singular, 1);
            continue;
        }
        const double e = site.q * other.q / sqrt(r2);
        if constexpr (forces)
        {
            const double scale = e / r2 * units::kHartreePerBohrInEvPerAngstrom;
            atomicAdd(&reaction[c].fx, scale * x);
            atomicAdd(&reaction[c].fy, scale * y);
            atomicAdd(&reaction[c].fz, scale * z);
            if (j >= 0)
            {
                atomicAdd(&reaction[j].fx, -scale * x);
                atomicAdd(&reaction[j].fy, -scale * y);
                atomicAdd(&reaction[j].fz, -scale * z);
            }
            else
            {
                atomic_add_grad3(ws.d_gradient, ws.d_gradient + ws.natm, ws.d_gradient + 2 * ws.natm, k, -scale * x,
                                 -scale * y, -scale * z);
            }
        }
        else
        {
            energy += e;
        }
    }
    if constexpr (!forces)
    {
        __shared__ SiteReduce::TempStorage scratch;
        const double total = SiteReduce(scratch).Sum(energy);
        if (threadIdx.x == 0)
            atomicAdd(ws.d_V_nuc, total);
    }
}
} // namespace

PointCharges::~PointCharges()
{
    cudaFree(sites_);
    cudaFree(forces_);
    cudaFree(singular_);
}

void PointCharges::prepare(const SCFWorkspace& ws, const std::vector<cpu::EmbeddingSite>& sites, bool self,
                           void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    if (sites.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() - ws.natm - site_threads))
        throw std::invalid_argument("Too many embedding sites");
    count_ = static_cast<int>(sites.size());
    self_ = self;
    auto packed = sites;
    for (auto& site : packed)
    {
        site.x *= units::kAngstromInBohr;
        site.y *= units::kAngstromInBohr;
        site.z *= units::kAngstromInBohr;
        if (!std::isfinite(site.x) || !std::isfinite(site.y) || !std::isfinite(site.z) || !std::isfinite(site.q))
            throw std::invalid_argument("Non-finite embedding site position or charge");
    }
    ATV_CUDA_CHECK(device_malloc(&sites_, sites.size() * sizeof(*sites_)));
    ATV_CUDA_CHECK(device_malloc(&forces_, sites.size() * sizeof(*forces_)));
    ATV_CUDA_CHECK(device_malloc(&singular_, sizeof(int)));
    ATV_CUDA_CHECK(cudaMemcpyAsync(sites_, packed.data(), sites.size() * sizeof(*sites_), cudaMemcpyHostToDevice, s));
    ATV_CUDA_CHECK(cudaMemsetAsync(singular_, 0, sizeof(int), s));
    ATV_CUDA_CHECK(cudaMemsetAsync(forces_, 0, sites.size() * sizeof(*forces_), s));
    embedding_coulomb<false><<<count_, site_threads, 0, s>>>(ws, sites_, self_, forces_, singular_);
    int singular = 0;
    ATV_CUDA_CHECK(cudaMemcpyAsync(&singular, singular_, sizeof(int), cudaMemcpyDeviceToHost, s));
    ATV_CUDA_CHECK(cudaStreamSynchronize(s));
    if (singular)
        throw std::invalid_argument("Coincident embedding site and nucleus or self-energy pair");
    embedding_ao<false><<<ws.n*(ws.n + 1) / 2, site_threads, 0, s>>>(ws, sites_, count_, forces_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void PointCharges::add_forces(const SCFWorkspace& ws, void* stream)
{
    auto* s = static_cast<cudaStream_t>(stream);
    embedding_coulomb<true><<<count_, site_threads, 0, s>>>(ws, sites_, self_, forces_, singular_);
    embedding_ao<true><<<ws.n*(ws.n + 1) / 2, site_threads, 0, s>>>(ws, sites_, count_, forces_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void PointCharges::retrieve(std::vector<cpu::EmbeddingForce>& forces, void* stream) const
{
    forces.resize(count_);
    ATV_CUDA_CHECK(cudaMemcpyAsync(forces.data(), forces_, forces.size() * sizeof(*forces_), cudaMemcpyDeviceToHost,
                                   static_cast<cudaStream_t>(stream)));
}
} // namespace ATV::cuda::scf::internal
