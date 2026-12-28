#include "atomiverse/cpu/planewave/rounded_units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/cub.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/planewave/internal/ts_dispersion.cuh"

namespace ATV::cuda::pw::internal
{
namespace
{
constexpr int block = 128;
using Offset = long long;
using Sum = cub::BlockReduce<double, block>;
struct Mesh
{
    int n, nr, np;
    double dv, reduced, tolerance, cell[9];
    Offset size, *order;
    int* sorted_grid;
    int dims[3], blocks, capacity, tiles;
    double height, *cache, *partial, *total, *drift;
    int *grid, *atom, *a, *b;
    double *q, *weight, *direct, *response, *dx[3], *offset[3], *c6, *free_volume, *radius0;
    double *density, *u, *shell_energy, *volume, *ratio, *radius, *adjoint, *pair, *site, *energy, *delta;
    int *shell, *failed;
};
using Radial = cpu::pw::internal::TsRadial;
namespace ts = ATV::pw::internal::ts;
struct Site
{
    ts::Element element;
    Radial::CutoffBox box;
    double cutoff, spacing;
    Offset first;
    const Radial::Sample* table;
};

// Each candidate belongs to one periodic cutoff box. The scan preserves
// site order so the density update can reduce contiguous site segments.
template <bool fill>
__global__ void screen(Mesh m, const Site* sites, Offset count, Offset* scan, Offset* indices)
{
    Offset i = static_cast<Offset>(blockIdx.x) * block + threadIdx.x;
    if (i >= count)
        return;
    if (fill && scan[i] == scan[i + 1])
        return;
    int a = 0;
    int end = m.n;
    while (end - a > 1)
    {
        int mid = (a + end) / 2;
        if (sites[mid].first <= i)
        {
            a = mid;
        }
        else
        {
            end = mid;
        }
    }
    const auto& site = sites[a];
    Offset j = i - site.first;
    int g = 0;
    int stride = 1;
    int parity = 0;
    double frac[3];
    double d[3];
    double r2 = 0;
    for (int k = 0; k < 3; ++k)
    {
        int n = m.dims[k];
        int image = site.box.lo[k] + static_cast<int>(j % site.box.width[k]);
        int x = (image % n + n) % n;
        j /= site.box.width[k];
        g += x * stride;
        stride *= n;
        parity |= x;
        frac[k] = static_cast<double>(image) / n - site.box.pos[k];
    }
    for (int k = 0; k < 3; ++k)
    {
        d[k] = 0;
        for (int l = 0; l < 3; ++l)
            d[k] += m.cell[3 * k + l] * frac[l];
        r2 += d[k] * d[k];
    }
    double r = sqrt(r2);
    if (!fill)
        scan[i] = r <= site.cutoff;
    if (r > site.cutoff)
        return;
    double x = r / site.spacing;
    int t = static_cast<int>(x);
    auto left = site.table[t];
    auto right = site.table[t + 1];
    double rho = left.rho + (x - t) * (right.rho - left.rho);
    if (!fill)
    {
        atomicAdd(m.u + g, rho);
        return;
    }
    double s = m.u[g];
    if (!(s > 0))
        atomicExch(m.failed, 1);
    double slope = left.slope + (x - t) * (right.slope - left.slope);
    Offset p = scan[i];
    indices[p] = p;
    m.grid[p] = g;
    m.atom[p] = a;
    for (int k = 0; k < 3; ++k)
        m.dx[k][p] = d[k];
    m.q[p] = r2 * r * rho / s;
    m.weight[p] = (parity & 1) ? 0 : m.q[p];
    m.direct[p] = (3 * r2 * rho + r2 * r * slope) / s;
    m.response[p] = slope / s;
}

__global__ void geometry(Mesh m, const Site* sites)
{
    int p = blockIdx.x * block + threadIdx.x;
    if (p >= m.np)
        return;
    int a = static_cast<int>((sqrt(8. * p + 1) - 1) * .5);
    int b = static_cast<int>(p - static_cast<Offset>(a) * (a + 1) / 2);
    m.a[p] = a;
    m.b[p] = b;
    m.c6[p] = ts::mixed_c6(sites[a].element, sites[b].element);
    for (int k = 0; k < 3; ++k)
    {
        double d = 0;
        for (int l = 0; l < 3; ++l)
        {
            double x = sites[a].box.pos[l] - sites[b].box.pos[l];
            d += m.cell[k * 3 + l] * (x - round(x));
        }
        m.offset[k][p] = d;
    }
}
__device__ double sum(double x)
{
    __shared__ Sum::TempStorage temp;
    double total = Sum(temp).Sum(x);
    __syncthreads();
    return total;
}
// Sorted keys give contiguous runs within each warp. Only the head of
// each run updates its destination. A long run spans as many blocks as
// it needs, including when one atom covers the entire mesh.
__device__ void accumulate(const int* keys, Offset i, Offset size, double value, double* out)
{
    using Warp = cub::WarpReduce<double, 32>;
    __shared__ Warp::TempStorage temp[block / 32];
    bool head = ((threadIdx.x % 32) == 0u) || i >= size || keys[i] != keys[i - 1];
    double v = Warp(temp[threadIdx.x / 32]).HeadSegmentedSum(value, head);
    if (head && i < size)
        atomicAdd(out + keys[i], v);
    __syncwarp();
}
__global__ void contributions(Mesh m)
{
    Offset i = static_cast<Offset>(blockIdx.x) * block + threadIdx.x;
    double v = i < m.size ? m.weight[i] * m.density[m.grid[i]] : 0;
    accumulate(m.atom, i, m.size, v, m.volume);
}
__global__ void scale(Mesh m)
{
    int i = blockIdx.x * block + threadIdx.x;
    if (i >= m.n)
        return;
    double v = m.volume[i] * m.reduced;
    if (!(v > 0) || !isfinite(v))
        atomicExch(m.failed, 1);
    m.volume[i] = v;
    m.ratio[i] = v / m.free_volume[i];
    m.radius[i] = m.radius0[i] * cbrt(m.ratio[i]);
}
#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
__global__ void start(Mesh m, cudaGraphConditionalHandle handle)
{
    *m.shell = 0;
    *m.energy = 0;
    cudaGraphSetConditional(handle, static_cast<unsigned int>(*m.failed == 0));
}
// A cache entry holds unit-C6 moments only when damping is exactly saturated.
// A new density may enlarge the radii, so test the bound again on every use.
__device__ double* moments(Mesh m, int p, int s, double radii)
{
    namespace d2 = ATV::pw::internal::d2;
    if (s >= m.capacity || (s - .5) * m.height < .94 * radii * (1 + d2::kSaturation / d2::kSteepness))
        return nullptr;
    return m.cache + 10 * (static_cast<Offset>(s) * m.np + p);
}
// Each face pair excludes edges already covered by earlier axes.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over the images of a pair
__global__ void images(Mesh m)
{
    int p = blockIdx.x / m.tiles;
    int a = m.a[p];
    int b = m.b[p];
    int s = *m.shell;
    Offset width = 2LL * s + 1;
    Offset count = s ? 24LL * s * s + 2 : 1;
    double radii = m.radius[a] + m.radius[b];
    auto* cache = moments(m, p, s, radii);
    int tile = blockIdx.x % m.tiles;
    if ((cache && (cache[0] != 0.0)) || static_cast<Offset>(tile) * block >= count)
        return;
    const ATV::pw::internal::d2::D2Pair scaled{cache ? 1. : m.c6[p] * m.ratio[a] * m.ratio[b], .94 * radii};
    double part[12] = {};
    for (Offset i = static_cast<Offset>(tile) * block + threadIdx.x; i < count;
         i += static_cast<Offset>(m.tiles) * block)
    {
        int xyz[3] = {};
        if (s)
        {
            Offset j = i / 2;
            for (int k = 0; k < 3; ++k)
            {
                Offset u = width - (k > 0 ? 2 : 0);
                Offset v = width - (k > 1 ? 2 : 0);
                if (j >= u * v)
                {
                    j -= u * v;
                    continue;
                }
                xyz[k] = (i & 1) ? s : -s;
                xyz[k == 0 ? 1 : 0] = static_cast<int>(j % u) - s + static_cast<int>(k > 0);
                xyz[k == 2 ? 1 : 2] = static_cast<int>(j / u) - s + static_cast<int>(k > 1);
                break;
            }
        }
        if (a == b && (xyz[0] ? xyz[0] : xyz[1] ? xyz[1] : xyz[2]) <= 0)
            continue;
        double d[3];
        double r2 = 0;
        for (int k = 0; k < 3; ++k)
        {
            d[k] = m.offset[k][p];
            for (int l = 0; l < 3; ++l)
                d[k] += m.cell[3 * k + l] * xyz[l];
            r2 += d[k] * d[k];
        }
        const auto t = ATV::pw::internal::d2::pair(scaled, r2);
        part[0] += t.energy;
        part[1] += ATV::pw::internal::ts::volume_derivative(t, r2, m.radius[a] / radii, m.volume[a]);
        part[2] += ATV::pw::internal::ts::volume_derivative(t, r2, m.radius[b] / radii, m.volume[b]);
        // A self image exerts no force, but its distance follows the cell.
        int lane = 6;
        for (int k = 0; k < 3; ++k)
        {
            double f = -2 * t.derivative * d[k];
            if (a != b)
                part[3 + k] += f;
            for (int l = k; l < 3; ++l)
                part[lane++] += f * d[l];
        }
    }
    for (int k = 0; k < 12; ++k)
    {
        double v = sum(part[k]);
        if (!threadIdx.x)
            atomicAdd(m.partial + static_cast<Offset>(k) * m.np + p, v);
    }
}
__global__ void combine(Mesh m)
{
    int p = blockIdx.x * block + threadIdx.x;
    if (p < m.np)
    {
        int a = m.a[p];
        int b = m.b[p];
        int s = *m.shell;
        auto* cache = moments(m, p, s, m.radius[a] + m.radius[b]);
        double c6 = m.c6[p] * m.ratio[a] * m.ratio[b];
        if (cache && (cache[0] == 0.0))
        {
            cache[0] = m.partial[p];
            for (int k = 3; k < 12; ++k)
                cache[k - 2] = m.partial[static_cast<Offset>(k) * m.np + p];
        }
        for (int k = 0; k < 12; ++k)
        {
            Offset j = static_cast<Offset>(k) * m.np + p;
            double v = m.partial[j];
            if (cache)
            {
                v = c6 * cache[k < 3 ? 0 : k - 2];
                if (k == 1 || k == 2)
                    v /= m.volume[k == 1 ? a : b];
            }
            m.pair[j] = (s ? m.pair[j] : 0) + v;
            if (!k)
                m.shell_energy[p] = v;
            m.partial[j] = 0;
        }
    }
}
__global__ void advance(Mesh m, cudaGraphConditionalHandle handle)
{
    double e = *m.total;
    *m.energy += e;
    int s = *m.shell;
    // 24s²+2 must fit the signed image index including the final stride.
    if (!isfinite(*m.energy) || s >= 619925131)
        *m.failed = 1;
    *m.shell = s + 1;
    cudaGraphSetConditional(handle, static_cast<unsigned int>(*m.failed == 0 && ((s == 0) || fabs(e) > m.tolerance)));
}
#endif
__global__ void gather_pairs(Mesh m)
{
    int p = blockIdx.x * block + threadIdx.x;
    if (p >= m.np)
        return;
    int a = m.a[p];
    int b = m.b[p];
    atomicAdd(m.adjoint + a, m.pair[m.np + p]);
    atomicAdd(m.adjoint + b, m.pair[2LL * m.np + p]);
    for (int k = 0; k < 9; ++k)
    {
        double x = m.pair[static_cast<Offset>(k + 3) * m.np + p];
        atomicAdd(m.site + k * m.n + a, x);
        if (k < 3)
            atomicAdd(m.site + k * m.n + b, -x);
    }
}
__global__ void potential(Mesh m)
{
    Offset i = static_cast<Offset>(blockIdx.x) * block + threadIdx.x;
    Offset j = i < m.size ? m.order[i] : 0;
    double v = i < m.size ? m.adjoint[m.atom[j]] * m.q[j] : 0;
    accumulate(m.sorted_grid, i, m.size, v, m.u);
}
__global__ void correction_energy(Mesh m)
{
    int i = blockIdx.x * block + threadIdx.x;
    double dot = sum(i < m.nr ? m.u[i] * m.density[i] : 0.);
    if (!threadIdx.x)
        atomicAdd(m.delta, dot);
}
__global__ void finalize(Mesh m) { *m.delta = *m.failed ? NAN : *m.energy - m.dv * (*m.delta); }
__global__ void response(Mesh m)
{
    Offset i = static_cast<Offset>(blockIdx.x) * block + threadIdx.x;
    double terms[9] = {};
    if (i < m.size)
    {
        int a = m.atom[i];
        int g = m.grid[i];
        double r2 = 0;
        // NOLINTNEXTLINE(modernize-loop-convert): the index loop unrolls, a walk over the pointers does not
        for (int k = 0; k < 3; ++k)
            r2 += m.dx[k][i] * m.dx[k][i];
        double r = sqrt(r2);
        double factor = m.dv * m.density[g] * (m.adjoint[a] * m.direct[i] - m.u[g] * m.response[i]);
        int lane = 3;
        for (int k = 0; k < 3; ++k)
        {
            double f = factor * (r < 1e-12 ? 1 : m.dx[k][i] / r);
            terms[k] = f;
            for (int l = k; l < 3; ++l)
                terms[lane++] = -f * m.dx[l][i];
        }
    }
    for (int k = 0; k < 9; ++k)
        accumulate(m.atom, i, m.size, terms[k], m.site + k * m.n);
}
__global__ void publish_terms(Mesh m, double* force, double* virial)
{
    int i = blockIdx.x * block + threadIdx.x;
    if (i >= m.n)
        return;
    if (force)
    {
        for (int k = 0; k < 3; ++k)
        {
            force[3 * i + k] += m.site[k * m.n + i];
            atomicAdd(m.drift + k, force[3 * i + k]);
        }
    }
    constexpr int index[] = {0, 1, 2, 4, 5, 8};
    if (virial)
    {
        for (int k = 0; k < 6; ++k)
        {
            int j = index[k];
            double x = m.site[(k + 3) * m.n + i];
            atomicAdd(virial + j, x);
            if (j % 4)
                atomicAdd(virial + 3 * (j % 3) + j / 3, x);
        }
    }
}
__global__ void center(Mesh m, double* force)
{
    int i = blockIdx.x * block + threadIdx.x;
    if (i < m.n)
    {
        for (int k = 0; k < 3; ++k)
            force[3 * i + k] -= m.drift[k] / m.n;
    }
}
} // namespace
struct TsDispersion::Storage
{
    Mesh m{};
    cudaStream_t stream{};
    cufftDoubleComplex* ug{};
    double* host{};
    void* scratch{};
    size_t bytes{};
    std::vector<void*> allocations;
    template <class T>
    T* allocate(size_t n)
    {
        if (n > SIZE_MAX / sizeof(T))
            throw std::length_error("PW TS workspace overflow");
        T* ptr{};
        allocations.push_back(nullptr);
        ATV_CUDA_CHECK(device_malloc(&ptr, std::max<size_t>(n, 1) * sizeof(T)));
        allocations.back() = ptr;
        return ptr;
    }
    template <class T>
    T* upload(const std::vector<T>& v)
    {
        auto* ptr = allocate<T>(v.size());
        if (!v.empty())
            ATV_CUDA_CHECK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
    void reduce_shell()
    {
        ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch, bytes, m.shell_energy, m.total, m.np, stream));
    }
    Storage() = default;
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    ~Storage()
    {
        if (host)
            cudaFreeHost(host);
        for (auto* p : allocations)
            cudaFree(p);
    }
};
TsDispersion::~TsDispersion() = default;
TsDispersion::TsDispersion(const cpu::Frame& frame, const cpu::pw::internal::PWSetup& setup, double tolerance,
                           cudaStream_t stream)
    : data_(std::make_unique<Storage>())
{
    auto& d = *data_;
    d.stream = stream;
    auto& m = d.m;
    const auto& ions = setup.ions;
    m.n = frame.nlocal();
    m.dims[0] = setup.gv0.nx;
    m.dims[1] = setup.gv0.ny;
    m.dims[2] = setup.gv0.nz;
    Offset grid = static_cast<Offset>(m.dims[0]) * m.dims[1] * m.dims[2];
    if (m.n <= 0 || !(frame.box.volume() > 0) || grid <= 0 || !(tolerance > 0) || !std::isfinite(tolerance))
    {
        throw std::invalid_argument("PW TS requires atoms, periodic grid and "
                                    "positive finite tolerance");
    }
    if (grid > INT_MAX || static_cast<Offset>(m.n) * (m.n + 1LL) / 2 > INT_MAX)
        throw std::length_error("TS grid overflow");
    m.nr = static_cast<int>(grid);
    m.np = static_cast<int>(static_cast<Offset>(m.n) * (m.n + 1) / 2);
    m.dv = ions.vol_bohr / grid;
    m.reduced = ions.vol_bohr;
    m.tolerance = tolerance;
    constexpr double bohr = cpu::pw::rounded_units::angstrom_to_bohr;
    m.height = INFINITY;
    for (int k = 0; k < 3; ++k)
    {
        const int half = (m.dims[k] + 1) / 2;
        m.reduced /= half;
        m.height = std::min(m.height, frame.box.face_height(k) * bohr);
        for (int j = 0; j < 3; ++j)
            m.cell[3 * k + j] = frame.box.cell()(k, j) * bohr;
    }
    std::vector<Radial> profiles;
    std::vector<const Radial::Sample*> tables;
    for (const auto& nc : ions.species)
    {
        profiles.emplace_back(*nc);
        tables.push_back(d.upload(profiles.back().table));
    }
    std::vector<Site> sites(m.n);
    std::vector<double> free;
    std::vector<double> radius;
    Offset count = 0;
    double max_c6 = 0;
    for (int a = 0; a < m.n; ++a)
    {
        auto kind = ions.atom_species[a];
        auto& site = sites[a];
        site.element = ts::element(ions.species[kind]->atomic_number);
        max_c6 = std::max(max_c6, site.element.c6);
        site.first = count;
        auto& profile = profiles[kind];
        site.table = tables[kind];
        site.spacing = profile.spacing;
        site.cutoff = profile.cutoff;
        free.push_back(profile.free_volume);
        radius.push_back(site.element.radius);
        site.box = profile.cutoff_box(frame.box, ions.positions[a], m.dims);
        const auto& width = site.box.width;
        count += static_cast<Offset>(width[0]) * width[1] * width[2];
    }
    if (!count || count >= INT_MAX)
        throw std::length_error("PW TS invalid cutoff box capacity");
    auto* device_sites = d.upload(sites);
    m.free_volume = d.upload(free);
    m.radius0 = d.upload(radius);
    m.a = d.allocate<int>(m.np);
    m.b = d.allocate<int>(m.np);
    m.c6 = d.allocate<double>(m.np);
    for (auto& x : m.offset)
        x = d.allocate<double>(m.np);
    m.energy = d.allocate<double>(1 + 2 * m.n);
    m.volume = m.energy + 1;
    m.ratio = m.volume + m.n;
    m.delta = d.allocate<double>(1);
    m.shell = d.allocate<int>(2);
    m.failed = m.shell + 1;
    m.radius = d.allocate<double>(m.n);
    m.adjoint = d.allocate<double>(m.n);
    m.site = d.allocate<double>(9 * m.n);
    m.pair = d.allocate<double>(12LL * m.np);
    m.u = d.allocate<double>(m.nr);
    m.density = d.allocate<double>(m.nr);
    auto* scan = d.allocate<Offset>(count + 1);
    ATV_CUDA_CHECK(cudaMemsetAsync(m.u, 0, m.nr * sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(m.failed, 0, sizeof(int), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(scan + count, 0, sizeof(Offset), stream));
    int blocks = static_cast<int>((count + block - 1) / block);
    screen<false><<<blocks, block, 0, stream>>>(m, device_sites, count, scan, nullptr);
    size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, scan, scan, int(count + 1), stream));
    auto* temp = d.allocate<char>(bytes);
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp, bytes, scan, scan, int(count + 1), stream));
    geometry<<<(m.np - 1) / block + 1, block, 0, stream>>>(m, device_sites);
    Offset size = 0;
    ATV_CUDA_CHECK(cudaMemcpyAsync(&size, scan + count, sizeof(size), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    m.blocks = static_cast<int>(std::max<Offset>(1, (size + block - 1) / block));
    m.grid = d.allocate<int>(size);
    m.atom = d.allocate<int>(size);
    m.q = d.allocate<double>(size);
    m.weight = d.allocate<double>(size);
    m.direct = d.allocate<double>(size);
    m.response = d.allocate<double>(size);
    for (auto& x : m.dx)
        x = d.allocate<double>(size);
    m.size = size;
    auto* indices = d.allocate<Offset>(size);
    m.order = d.allocate<Offset>(size);
    m.sorted_grid = d.allocate<int>(size);
    screen<true><<<blocks, block, 0, stream>>>(m, device_sites, count, scan, indices);
    // Atom order comes from the stable scan. Sort a permutation for
    // the transpose contraction without disturbing that order.
    size_t sort_bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, m.grid, m.sorted_grid, indices, m.order,
                                                   int(size), 0, 32, stream));
    auto* sort_temp = sort_bytes <= bytes ? temp : d.allocate<char>(sort_bytes);
    ATV_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(sort_temp, sort_bytes, m.grid, m.sorted_grid, indices, m.order,
                                                   int(size), 0, 32, stream));
    int failed = 0;
    ATV_CUDA_CHECK(cudaMemcpyAsync(&failed, m.failed, sizeof(int), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (failed)
        throw std::invalid_argument("PW TS: nonpositive promolecule density");
    // Capacity only. Larger shells still traverse every image by grid stride.
    double estimate = 2 + std::ceil(std::pow(26 * max_c6 * m.np / (tolerance * std::pow(m.height, 6)), .25));
    const auto budget = static_cast<int>((64LL << 20) / (10 * sizeof(double) * m.np));
    m.capacity = static_cast<int>(std::min(estimate, static_cast<double>(budget)));
    m.tiles = static_cast<int>(
        std::min(ceil((24 * estimate * estimate + 2) / block), static_cast<double>(std::max(1, 65536 / m.np))));
    size_t entries = 10LL * m.capacity * m.np;
    m.cache = d.allocate<double>(entries);
    ATV_CUDA_CHECK(cudaMemsetAsync(m.cache, 0, entries * sizeof(double), stream));
    m.partial = d.allocate<double>(12LL * m.np);
    m.total = d.allocate<double>(1);
    m.drift = d.allocate<double>(3);
    d.ug = d.allocate<cufftDoubleComplex>(setup.gv0.count());
    m.shell_energy = d.allocate<double>(m.np);
    d.reduce_shell();
    d.scratch = d.allocate<char>(d.bytes);
    ATV_CUDA_CHECK(cudaMallocHost(&d.host, (1 + 2 * m.n) * sizeof(double)));
}
double* TsDispersion::evaluate(double* valence)
{
#if !defined(ATV_GPU_HIP) && CUDART_VERSION >= 12040
    auto& d = *data_;
    auto m = d.m;
    auto* stream = d.stream;
    cudaGraph_t graph{};
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph));
    cudaGraphConditionalHandle handle = 0;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault));
    ATV_CUDA_CHECK(cudaMemcpyAsync(m.density, valence, m.nr * sizeof(double), cudaMemcpyDeviceToDevice, stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(m.failed, 0, sizeof(int), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(m.partial, 0, 12LL * m.np * sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(m.volume, 0, m.n * sizeof(double), stream));
    contributions<<<m.blocks, block, 0, stream>>>(m);
    scale<<<(m.n + block - 1) / block, block, 0, stream>>>(m);
    start<<<1, 1, 0, stream>>>(m, handle);
    const cudaGraphNode_t* tails = nullptr;
    size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &tails, nullptr, &count));
    std::vector<cudaGraphNode_t> deps(tails, tails + count);
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.handle = handle;
    params.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    ATV_CUDA_CHECK(cudaGraphAddNode(&node, graph, deps.data(), nullptr, count, &params));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeThreadLocal));
    images<<<m.np * m.tiles, block, 0, stream>>>(m);
    combine<<<(m.np - 1) / block + 1, block, 0, stream>>>(m);
    d.reduce_shell();
    advance<<<1, 1, 0, stream>>>(m, handle);
    cudaGraph_t sub{};
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &sub));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, graph, &node, nullptr, 1, cudaStreamCaptureModeThreadLocal));
    ATV_CUDA_CHECK(cudaMemsetAsync(m.adjoint, 0, m.n * sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(m.site, 0, 9LL * m.n * sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(m.u, 0, m.nr * sizeof(double), stream));
    ATV_CUDA_CHECK(cudaMemsetAsync(m.delta, 0, sizeof(double), stream));
    gather_pairs<<<(m.np - 1) / block + 1, block, 0, stream>>>(m);
    potential<<<m.blocks, block, 0, stream>>>(m);
    correction_energy<<<(m.nr - 1) / block + 1, block, 0, stream>>>(m);
    finalize<<<1, 1, 0, stream>>>(m);
    return m.u;
#else
    throw std::runtime_error("TS requires CUDA 12.4");
#endif
}
cufftDoubleComplex* TsDispersion::potential_g() { return data_->ug; }
const double* TsDispersion::correction() const { return data_->m.delta; }
void TsDispersion::add_derivatives(double* forces, double* virial)
{
    auto& d = *data_;
    int blocks = (d.m.n + block - 1) / block;
    ATV_CUDA_CHECK(cudaMemsetAsync(d.m.drift, 0, 3 * sizeof(double), d.stream));
    response<<<d.m.blocks, block, 0, d.stream>>>(d.m);
    publish_terms<<<blocks, block, 0, d.stream>>>(d.m, forces, virial);
    if (forces)
        center<<<blocks, block, 0, d.stream>>>(d.m, forces);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void TsDispersion::stage()
{
    auto& d = *data_;
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(d.host, d.m.energy, (1 + 2 * d.m.n) * sizeof(double), cudaMemcpyDeviceToHost, d.stream));
}
void TsDispersion::publish(cpu::pw::PWResult& result) const
{
    auto& d = *data_;
    result.ts_energy_ha = d.host[0];
    result.ts_volumes.assign(d.host + 1, d.host + 1 + d.m.n);
    result.ts_ratios.assign(d.host + 1 + d.m.n, d.host + 1 + 2 * d.m.n);
}
} // namespace ATV::cuda::pw::internal
