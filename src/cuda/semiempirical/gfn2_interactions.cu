/// @file cuda/semiempirical/gfn2_interactions.cu
/// @brief Fixed-state molecular GFN2-xTB energy and first derivatives.
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/gfn2_interactions.cuh"
#include "gfn2_dispersion.cuh"
#include "gfn2_multipoles.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
using namespace ATV::cpu::semiempirical::basis_data;
using Energy = Gfn2Interactions::Energy;

struct Site
{
    int z, first, count;
    double hardness[2], cubic[2], dipole, quadrupole, radius, valence, rcov;
};

Site site(int z, int first)
{
    if (z != 1 && z != 6 && z != 7 && z != 8)
        throw std::invalid_argument("GFN2 molecular interactions require H/C/N/O");
    const auto& e = *std::ranges::find(kGfn2Elements, z, &Gfn2ElementRow::z);
    Site a{};
    a.z = z;
    a.first = first;
    a.count = e.n_shell;
    for (int k = 0; k < a.count; ++k)
    {
        a.hardness[k] = e.hubbard * e.lgam[k];
        a.cubic[k] = e.gam3 * kGfn2ThirdOrder[e.l[k]];
    }
    a.dipole = e.dkernel;
    a.quadrupole = e.qkernel;
    a.radius = e.mprad;
    a.valence = e.mpvcn;
    a.rcov = e.rcov * units::kAngstromInBohr;
    return a;
}

constexpr int threads = 128;
struct View
{
    int n, shells;
    const Site* sites;
    const gfn2::Dispersion* table;
    const double* xyz;
    const int* partners;
    unsigned* seen;
    int* error;
    gfn2::Weights* weights;
    double* projected;
    double *radius, *q, *aes, *d4, *potential;
    Energy* energy;

    __device__ double separation(int i, int j, double* d) const
    {
        double r2 = 0.;
        for (int k = 0; k < 3; ++k)
        {
            d[k] = xyz[3 * i + k] - xyz[3 * j + k];
            r2 += d[k] * d[k];
        }
        return r2;
    }
};

// CN' for the AES radius and the electronegativity-weighted D4 CN are
// different functions. Compute both once when the geometry changes.
__global__ void geometry(View s)
{
    const int i = blockIdx.x;
    const auto& a = s.sites[i];
    const auto& u = s.table->elements[a.z];
    if (threadIdx.x < 3 && !isfinite(s.xyz[3 * i + threadIdx.x]))
        atomicExch(s.error, 1);
    ::cuda::std::array<double, 2> cn{};
    const auto row = static_cast<std::size_t>(i) * (s.n - 1);
    auto* seen = s.seen + static_cast<std::size_t>(i) * ((s.n + 31) / 32);
    for (int p = threadIdx.x; p < s.n - 1; p += threads)
    {
        const int j = s.partners[row + p];
        if (j < 0 || j >= s.n || j == i || (atomicOr(seen + j / 32, 1u << (j % 32)) & (1u << (j % 32))))
        {
            atomicExch(s.error, 1);
            continue;
        }
        const auto& b = s.sites[j];
        double d[3];
        const double r = sqrt(s.separation(i, j, d));
        if (!isfinite(r) || r < 1.e-12)
        {
            atomicExch(s.error, 1);
            continue;
        }
        const double rc = (4. / 3.) * (a.rcov + b.rcov);
        const double fa = 1. / (1 + exp(-kGfn2CnKa * (rc / r - 1)));
        const double fb = 1. / (1 + exp(-kGfn2CnKb * ((rc + kGfn2CnShift) / r - 1)));
        cn[0] += fa * fb;
        cn[1] += gfn2::coordination(u, s.table->elements[b.z], r);
    }
    using Sum = cub::BlockReduce<decltype(cn), threads>;
    __shared__ Sum::TempStorage temp;
    const auto total = Sum(temp).Reduce(cn, SumComponents<double, 2>{});
    if (!threadIdx.x)
    {
        const double x = exp(-kGfn2AesKexp * (total[0] - a.valence - kGfn2AesShift));
        s.radius[i] = a.radius + (kGfn2AesRmax - a.radius) / (1 + x);
        gfn2::interpolate(u, total[1], s.weights[i]);
    }
}

__global__ void charges(View s, const double* state)
{
    static_assert(gfn2::Dispersion::states <= warp::kSubgroupSize);
    const int i = blockIdx.x;
    const auto& a = s.sites[i];
    double q = 0.;
    for (int k = 0; k < a.count; ++k)
        q -= state[a.first + k];
    if (!threadIdx.x)
        s.q[i] = q;
    gfn2::project(*s.table, s.table->elements[a.z], q, s.weights[i], s.projected + i, s.n);
}

// The isotropic kernel uses arithmetic mean hardness, including
// different shells on the same centre.
__device__ void coulomb(const Site& a, const Site& b, const double* state, double r2, double* v)
{
    static_assert(kGfn2Gexp == 2);
    for (int k = 0; k < a.count; ++k)
    {
        for (int l = 0; l < b.count; ++l)
        {
            const double h = 2. / (a.hardness[k] + b.hardness[l]);
            v[k] += state[b.first + l] / sqrt(r2 + h * h);
        }
    }
}

// Accumulate each complete row without scattering to other centres.
// Slots 0:10 are multipole potentials, 10:12 shell Coulomb shifts,
// 12:14 the D4 energy and its derivative with respect to q_i.
__global__ void interactions(View s, const double* state)
{
    if (*s.error)
        return;
    const int i = blockIdx.x;
    const auto& a = s.sites[i];
    const auto* mu = state + s.shells;
    const auto* theta = mu + 3 * s.n;
    ::cuda::std::array<double, 14> v{};
    const auto row = static_cast<std::size_t>(i) * (s.n - 1);
    for (int p = threadIdx.x; p < s.n - 1; p += threads)
    {
        const int j = s.partners[row + p];
        const auto& b = s.sites[j];
        double d[3];
        const double r2 = s.separation(i, j, d);
        coulomb(a, b, state, r2, v.data() + 10);
        gfn2::multipoles(d, r2, 0.5 * (s.radius[i] + s.radius[j]), s.q[j], mu + 3 * j, theta + 6 * j, v.data());
        gfn2::dispersion(s.table->elements[a.z], s.table->elements[b.z], s.weights[i], s.projected + j, s.n, r2, v[12],
                         v[13]);
    }
    using Sum = cub::BlockReduce<decltype(v), threads>;
    __shared__ Sum::TempStorage temp;
    auto total = Sum(temp).Reduce(v, SumComponents<double, 14>{});
    if (threadIdx.x)
        return;
    s.aes[i] = total[0];
    s.d4[i] = total[13];
    auto* vmu = s.potential + s.shells;
    const double aes = gfn2::local_moments(s.q[i], mu + 3 * i, theta + 6 * i, a.dipole, a.quadrupole, total.data(),
                                           vmu + 3 * i, vmu + 3 * s.n + 6 * i);
    coulomb(a, a, state, 0., total.data() + 10);
    double ies = 0.;
    double cubic = 0.;
    for (int k = 0; k < a.count; ++k)
    {
        const int l = a.first + k;
        const double dn = state[l];
        const double third = -a.cubic[k] * dn * dn;
        ies += 0.5 * dn * total[10 + k];
        cubic += dn * third / 3.;
        s.potential[l] = total[10 + k] + third - total[0] - total[13];
    }
    atomicAdd(&s.energy->isotropic, ies);
    atomicAdd(&s.energy->cubic, cubic);
    atomicAdd(&s.energy->anisotropic, aes);
    atomicAdd(&s.energy->dispersion, total[12]);
}
} // namespace

struct Gfn2Interactions::Workspace
{
    View view{};
    std::size_t words = 0;
    std::vector<void*> allocations;
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace()
    {
        for (auto* p : allocations)
            cudaFree(p);
    }

    template <class T>
    T* reserve(std::size_t count, const T* initial = nullptr)
    {
        T* p = nullptr;
        allocations.push_back(nullptr);
        ATV_CUDA_CHECK(device_malloc(&p, count * sizeof(T)));
        allocations.back() = p;
        if (initial)
            ATV_CUDA_CHECK(cudaMemcpy(p, initial, count * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};

Gfn2Interactions::Gfn2Interactions(std::span<const int> numbers) : workspace_(std::make_unique<Workspace>())
{
    if (numbers.empty() || numbers.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / 11))
        throw std::invalid_argument("GFN2 requires a nonempty molecule with addressable SCC state");
    auto& w = *workspace_;
    auto& s = w.view;
    s.n = static_cast<int>(numbers.size());
    std::vector<Site> sites;
    sites.reserve(numbers.size());
    for (int z : numbers)
    {
        sites.push_back(site(z, s.shells));
        s.shells += sites.back().count;
    }
    const gfn2::Dispersion table;
    s.sites = w.reserve(s.n, sites.data());
    s.table = w.reserve(1, &table);
    w.words = numbers.size() * ((s.n + 31) / 32);
    s.seen = w.reserve<unsigned>(w.words);
    s.error = w.reserve<int>(1);
    s.weights = w.reserve<gfn2::Weights>(s.n);
    s.projected = w.reserve<double>(numbers.size() * gfn2::Dispersion::states);
    s.radius = w.reserve<double>(s.n);
    s.q = w.reserve<double>(s.n);
    s.aes = w.reserve<double>(s.n);
    s.d4 = w.reserve<double>(s.n);
    s.potential = w.reserve<double>(s.shells + 9 * s.n);
    s.energy = w.reserve<Energy>(1);
}

Gfn2Interactions::~Gfn2Interactions() = default;

void Gfn2Interactions::prepare(std::span<const double> xyz, std::span<const int> partners, cudaStream_t stream)
{
    auto& s = workspace_->view;
    const auto n = static_cast<std::size_t>(s.n);
    s.xyz = nullptr;
    if (xyz.size() != 3 * n || !xyz.data() || partners.size() != n * (n - 1) || (n > 1 && !partners.data()))
        throw std::invalid_argument("GFN2 requires xyz per atom and complete registered NeighborList rows");
    s.xyz = xyz.data();
    s.partners = partners.data();
    ATV_CUDA_CHECK(cudaMemsetAsync(s.seen, 0, workspace_->words * sizeof(unsigned), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(s.error, 0, sizeof(int), stream));
    geometry<<<s.n, threads, 0, stream>>>(s);
    ATV_CUDA_CHECK(cudaGetLastError());
}

Gfn2Interactions::Result Gfn2Interactions::evaluate(std::span<const double> state, cudaStream_t stream) const
{
    const auto& s = workspace_->view;
    if (!s.xyz)
        throw std::logic_error("GFN2: prepare the molecular geometry and NeighborList before evaluating");
    if (state.size() != static_cast<std::size_t>(s.shells) + 9 * s.n || !state.data())
        throw std::invalid_argument("GFN2 requires shell excesses, dipoles and packed quadrupoles");
    ATV_CUDA_CHECK(cudaMemsetAsync(s.energy, 0, sizeof(Energy), stream));
    charges<<<s.n, warp::kSubgroupSize, 0, stream>>>(s, state.data());
    ATV_CUDA_CHECK(cudaGetLastError());
    interactions<<<s.n, threads, 0, stream>>>(s, state.data());
    ATV_CUDA_CHECK(cudaGetLastError());
    return {s.energy, s.q, s.aes, s.d4, s.potential, s.error};
}
} // namespace ATV::cuda::semiempirical::internal
