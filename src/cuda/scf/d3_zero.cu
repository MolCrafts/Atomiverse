/// @file cuda/scf/d3_zero.cu
/// @brief Directed cluster evaluation of the molecular D3 coordination numbers,
///        C6 model and zero/rational damping. See the molecular D3 pins.
#include "atomiverse/core/dispersion/internal/d3_zero.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/warp.cuh"
#include "atomiverse/cuda/frame/internal/open_positions.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/scf/d3_zero.cuh"
#include "atomiverse/cuda/scf/dftd3.cuh"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ATV::cuda::scf
{
namespace
{
constexpr int elements = cpu::gpw::kD3MolecularMaxElem + 1;
constexpr int threads = 128;
constexpr int width = kNeighborClusterSize;
static_assert(width == warp::kSubgroupSize);

struct Element
{
    double radius, cn[7];
    int count;
};

struct Atom
{
    double x, y, z;
    int species;
};

using ZeroPair = dispersion::internal::D3ZeroPair;

struct BJPair
{
    double q, radius6, radius8;

    __device__ ZeroPair::Radial radial(double r2, double s6, double s8) const
    {
        const double r4 = r2 * r2;
        const double t6 = 1 / (r4 * r2 + radius6);
        const double t8 = 1 / (r4 * r4 + radius8);
        return {s6 * t6 + s8 * q * t8, -6 * s6 * r4 * t6 * t6 - 8 * s8 * q * r4 * r2 * t8 * t8};
    }
};

template <class Pair>
struct Data
{
    int n;
    dispersion::internal::D3Units units;
    Element* element;
    Pair* damping;
    double* c6;
    Atom* atom;
    double3* force;
    double *cn, *weight, *derivative, *dedcn, *energy;
};

__device__ Atom read_atom(Frame::Atoms a, const Box& cell, int i)
{
    const auto r = cuda::internal::open_position(a, cell, i);
    return {r.x, r.y, r.z, a.atomic_number[i]};
}

template <class Pair>
__global__ void prepare(Data<Pair> d, Frame::Atoms a, Box box, double search, ForceFault* fault)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.n)
        return;
    const auto cell = box.current();
    const auto p = read_atom(a, cell, i);
    const auto origin = read_atom(a, cell, 0);
    // The diameter along each axis is bounded by twice the largest
    // displacement from the first atom, independent of global translation.
    if (p.species < 1 || p.species >= elements || !cell.ortho ||
        !(2 * fabs(p.x - origin.x) + search < cell.length(0) && 2 * fabs(p.y - origin.y) + search < cell.length(1) &&
          2 * fabs(p.z - origin.z) + search < cell.length(2)))
    {
        raise_force_fault(fault, ForceFault::kMolecule, i);
        d.atom[i] = {0, 0, 0, 0};
        return;
    }
    d.atom[i] = {p.x * d.units.to_bohr, p.y * d.units.to_bohr, p.z * d.units.to_bohr, p.species};
}

template <class Pair>
__global__ void weights(Data<Pair> d)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.n)
        return;
    const auto& ref = d.element[d.atom[i].species];
    double delta[7];
    double w[7];
    double lowest = INFINITY;
    for (int a = 0; a < ref.count; ++a)
    {
        delta[a] = ref.cn[a] - d.cn[i];
        lowest = fmin(lowest, delta[a] * delta[a]);
    }
    double norm = 0;
    double mean = 0;
    for (int a = 0; a < ref.count; ++a)
    {
        w[a] = exp(-4 * (delta[a] * delta[a] - lowest));
        norm += w[a];
    }
    for (int a = 0; a < ref.count; ++a)
    {
        w[a] /= norm;
        mean += w[a] * 8 * delta[a];
    }
    for (int a = 0; a < ref.count; ++a)
    {
        d.weight[a * d.n + i] = w[a];
        d.derivative[a * d.n + i] = w[a] * (8 * delta[a] - mean);
    }
}

enum class Pass
{
    coordination,
    direct,
    chain
};

// All lanes participate in the J broadcasts, including padded I rows.
// The classical mask excludes zero distances and bonded pairs. Only the
// CSR candidate set and live slot mapping apply to molecular D3.
template <Pass pass, class Pair>
__global__ void walk(Data<Pair> d, PairList list, double cutoff2, double s6, double s8, Frame::Atoms atoms,
                     ForceFault* fault)
{
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int cluster = slot / width;
    if (cluster >= list.num_clusters)
        return;
    const int i = list.cl_orig_index[slot];
    const Atom p = i >= 0 ? d.atom[i] : Atom{};
    const auto& ei = d.element[p.species];
    double sum = 0;
    double gradient = 0;
    double3 f{};
    if constexpr (pass == Pass::chain)
    {
        if (i >= 0)
            f = d.force[i];
    }
    for (int t = list.cl_row_ptr[cluster]; t < list.cl_row_ptr[cluster + 1]; ++t)
    {
        const int row = list.cl_orig_index[list.cl_col_idx[t] * width + slot % width];
        const Atom q = row >= 0 ? d.atom[row] : Atom{};
        for (int lane = 0; lane < width; ++lane)
        {
            const int j = warp::shuffle(row, lane);
            const int z = warp::shuffle(q.species, lane);
            const double x = p.x - warp::shuffle(q.x, lane);
            const double y = p.y - warp::shuffle(q.y, lane);
            const double h = p.z - warp::shuffle(q.z, lane);
            if (i < 0 || j < 0 || j == i || !z || !p.species)
                continue;
            const double r2 = x * x + y * y + h * h;
            if (r2 < 1e-12)
            {
                if constexpr (pass == Pass::coordination)
                    raise_force_fault(fault, ForceFault::kMolecule, i);
                continue;
            }
            if (r2 > cutoff2)
                continue;
            const auto& ej = d.element[z];
            double factor = 0;
            if constexpr (pass == Pass::direct)
            {
                const int pair = p.species * elements + z;
                const auto term = d.damping[pair].radial(r2, s6, s8);
                double c6 = 0;
                double di = 0;
                for (int a = 0; a < ei.count; ++a)
                {
                    double contracted = 0;
                    for (int b = 0; b < ej.count; ++b)
                        contracted += d.weight[b * d.n + j] * d.c6[49 * pair + 7 * a + b];
                    c6 += d.weight[a * d.n + i] * contracted;
                    di += d.derivative[a * d.n + i] * contracted;
                }
                sum -= 0.5 * c6 * term.value;
                gradient -= di * term.value;
                factor = c6 * term.slope;
            }
            else
            {
                const double rc = ei.radius + ej.radius;
                const double r = sqrt(r2);
                const double count = 1 / (1 + exp(-16 * (rc / r - 1)));
                if constexpr (pass == Pass::coordination)
                {
                    sum += count;
                }
                else
                {
                    factor = (d.dedcn[i] + d.dedcn[j]) * count * (1 - count) * 16 * rc / (r2 * r);
                }
            }
            if constexpr (pass != Pass::coordination)
            {
                f.x += factor * x;
                f.y += factor * y;
                f.z += factor * h;
            }
        }
    }
    if (i < 0)
        return;
    if constexpr (pass == Pass::coordination)
        d.cn[i] = sum;
    if constexpr (pass == Pass::direct)
    {
        d.energy[i] = sum;
        d.dedcn[i] = gradient;
        d.force[i] = f;
    }
    if constexpr (pass == Pass::chain)
    {
        add_force_owned(atoms.fx, i, d.units.from_atomic_force * f.x, fault);
        add_force_owned(atoms.fy, i, d.units.from_atomic_force * f.y, fault);
        add_force_owned(atoms.fz, i, d.units.from_atomic_force * f.z, fault);
    }
}

__global__ void publish(int n, const double* energies, double from_hartree, double* energy)
{
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ Reduce::TempStorage temp;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double total = Reduce(temp).Sum(i < n ? energies[i] : 0.0);
    if (threadIdx.x == 0)
        atomicAdd(energy, total * from_hartree);
}

template <class Pair>
struct Workspace
{
    Data<Pair> data{};
    void build(const BuildContext& ctx, double cutoff, double a, double b);
    void launch(const LaunchContext& ctx, double cn_cutoff_, double pair_cutoff_, double s6_, double s8_) const;
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace()
    {
        cudaFree(data.element);
        cudaFree(data.damping);
        cudaFree(data.c6);
        cudaFree(data.atom);
        cudaFree(data.force);
        cudaFree(data.cn);
    }
};

template <class Pair>
void Workspace<Pair>::build(const BuildContext& ctx, double cutoff, double a, double b)
{
    auto& d = data;
    d.n = ctx.frame.n_atoms();
    if (!d.n)
        return;
    if (!ctx.frame.atoms.atomic_number)
    {
        throw std::invalid_argument("Molecular D3: populate Frame.span(kAtom_atomic_number) with "
                                    "elemental Z");
    }
    d.units.prepare(ctx.runtime.units.physical());
    const auto* list = ctx.runtime.md.pair_list;
    if (!list || !(list->skin > 0 && list->cutoff >= cutoff / d.units.to_bohr))
    {
        throw std::invalid_argument("Molecular D3: set NeighborList covering both "
                                    "cutoffs with positive skin");
    }
    list->hooks->require_cluster_pairs();
    const auto& box = ctx.runtime.host_box;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (!box.ortho || !(box.length(axis) > 2 * (list->cutoff + list->skin)))
        {
            throw std::invalid_argument("Molecular D3: pad an orthorhombic box "
                                        "beyond twice the neighbor "
                                        "search radius");
        }
    }
    const auto& ref = cpu::gpw::d3_molecular_reference();
    Element table[elements]{};
    for (int z = 1; z < elements; ++z)
    {
        table[z].radius = ref.rcov[z];
        table[z].count = ref.reference_count[z];
        std::copy_n(ref.reference_cn[z].data(), 7, table[z].cn);
    }
    // Keep all ordered Z blocks so Frame edits never require a species
    // readback. Only the processed singleton data crosses the boundary.
    auto upload = [](auto*& ptr, const void* src, size_t bytes) {
        ATV_CUDA_CHECK(device_malloc(&ptr, bytes));
        ATV_CUDA_CHECK(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice));
    };
    upload(d.element, table, sizeof(table));
    if constexpr (std::is_same_v<Pair, ZeroPair>)
    {
        const cpu::gpw::D3ZeroDamping zero(a, b);
        upload(d.damping, zero.pairs.data(), elements * sizeof(zero.pairs[0]));
    }
    else
    {
        // C8/C6 is independent of coordination. Keep the BJ radii local
        // to this evaluator so different functionals may share a stream.
        std::vector<BJPair> pairs(elements * elements);
        for (int i = 1; i < elements; ++i)
        {
            for (int j = 1; j < elements; ++j)
            {
                const double q = 3 * ref.r2r4[i] * ref.r2r4[j];
                const double r = a * std::sqrt(q) + b;
                const double r2 = r * r;
                const double r6 = r2 * r2 * r2;
                pairs[i * elements + j] = {q, r6, r6 * r2};
            }
        }
        upload(d.damping, pairs.data(), pairs.size() * sizeof(BJPair));
    }
    upload(d.c6, ref.c6.data(), elements * sizeof(ref.c6[0]));
    ATV_CUDA_CHECK(device_malloc(&d.atom, d.n * sizeof(Atom)));
    ATV_CUDA_CHECK(device_malloc(&d.force, d.n * sizeof(double3)));
    ATV_CUDA_CHECK(device_malloc(&d.cn, 17ULL * d.n * sizeof(double)));
    d.dedcn = d.cn + d.n;
    d.energy = d.dedcn + d.n;
    d.weight = d.energy + d.n;
    d.derivative = d.weight + 7 * d.n;
}

template <class Pair>
void Workspace<Pair>::launch(const LaunchContext& ctx, double cn_cutoff_, double pair_cutoff_, double s6_,
                             double s8_) const
{
    const auto& d = data;
    if (!d.n)
        return;
    auto* const stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const auto& list = *ctx.runtime.md.pair_list;
    const auto a = ctx.frame.atoms;
    auto* fault = ctx.frame.force_fault;
    const int blocks = (d.n + threads - 1) / threads;
    prepare<<<blocks, threads, 0, stream>>>(d, a, ctx.runtime.host_box, list.cutoff + list.skin, fault);
    const double cn2 = cn_cutoff_ * cn_cutoff_;
    walk<Pass::coordination><<<blocks, threads, 0, stream>>>(d, list, cn2, s6_, s8_, a, fault);
    weights<<<blocks, threads, 0, stream>>>(d);
    walk<Pass::direct><<<blocks, threads, 0, stream>>>(d, list, pair_cutoff_ * pair_cutoff_, s6_, s8_, a, fault);
    if (ctx.forces_requested && ctx.runtime.exec.forces_requested)
        walk<Pass::chain><<<blocks, threads, 0, stream>>>(d, list, cn2, s6_, s8_, a, fault);
    if (ctx.energy_requested)
        publish<<<blocks, threads, 0, stream>>>(d.n, d.energy, d.units.from_hartree, &ctx.frame.scalars->energy);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace

struct D3Zero::Impl : Workspace<ZeroPair>
{
};
struct D3BJ::Impl : Workspace<BJPair>
{
};

D3Zero::D3Zero(double s6, double s8, double rs6, double rs8, double cn_cutoff, double pair_cutoff)
    : s6_(s6), s8_(s8), rs6_(rs6), rs8_(rs8), cn_cutoff_(cn_cutoff), pair_cutoff_(pair_cutoff)
{
    dispersion::internal::validate_d3_zero(s6, s8, rs6, rs8, cn_cutoff, pair_cutoff);
}

D3Zero::~D3Zero() = default;
D3Zero::D3Zero(D3Zero&&) noexcept = default;
void D3Zero::destroy(const DestroyContext& /*ctx*/) { impl_.reset(); }

double D3Zero::neighbor_cutoff() const { return std::max(cn_cutoff_, pair_cutoff_) * units::kBohrInAngstrom; }

void D3Zero::build(const BuildContext& ctx)
{
    impl_ = std::make_unique<Impl>();
    impl_->build(ctx, std::max(cn_cutoff_, pair_cutoff_), rs6_, rs8_);
}

void D3Zero::launch(const LaunchContext& ctx) { impl_->launch(ctx, cn_cutoff_, pair_cutoff_, s6_, s8_); }

D3BJ::D3BJ(double s6, double s8, double a1, double a2, double cn_cutoff, double pair_cutoff)
    : s6_(s6), s8_(s8), a1_(a1), a2_(a2), cn_cutoff_(cn_cutoff), pair_cutoff_(pair_cutoff)
{
    dispersion::internal::validate_d3_bj(s6, s8, a1, a2, cn_cutoff, pair_cutoff);
}

D3BJ::~D3BJ() = default;
D3BJ::D3BJ(D3BJ&&) noexcept = default;
void D3BJ::destroy(const DestroyContext& /*ctx*/) { impl_.reset(); }

double D3BJ::neighbor_cutoff() const { return std::max(cn_cutoff_, pair_cutoff_) * units::kBohrInAngstrom; }

void D3BJ::build(const BuildContext& ctx)
{
    impl_ = std::make_unique<Impl>();
    impl_->build(ctx, std::max(cn_cutoff_, pair_cutoff_), a1_, a2_);
}

void D3BJ::launch(const LaunchContext& ctx) { impl_->launch(ctx, cn_cutoff_, pair_cutoff_, s6_, s8_); }
} // namespace ATV::cuda::scf
