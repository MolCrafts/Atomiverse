/// @file cuda/semiempirical/gfn2_geometry.cu
/// @brief GFN2-xTB coordination and repulsion over directed molecular rows.
#include "../../cpu/semiempirical/xtb_basis.h"
#include "../neighbor/nlist_memory.cuh"
#include "atomiverse/cpu/semiempirical/basis_data/gfn2_xtb_tables.h"
#include "atomiverse/cpu/semiempirical/basis_data/xtb_units.h"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "gfn2_integrals.cuh"
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
using G = Gfn2Data;
using namespace ATV::cpu::semiempirical::basis_data;
using md::nlist::DeviceVector;
constexpr int width = kNeighborClusterSize;
constexpr double epsilon = std::numeric_limits<double>::epsilon();

template <class T>
T* upload(DeviceVector<T>& dst, const std::vector<T>& src)
{
    dst.resize(src.size());
    ATV_CUDA_CHECK(cudaMemcpy(dst.data(), src.data(), dst.bytes(), cudaMemcpyHostToDevice));
    return dst.data();
}

const Gfn2ElementRow& element(int z)
{
    for (const auto& row : kGfn2Elements)
    {
        if (row.z == z && (z == 1 || z == 6 || z == 7 || z == 8))
            return row;
    }
    throw std::invalid_argument("GFN2: supply H/C/N/O atomic numbers");
}

// These factors depend only on the element tables. Tabulate the Gaussian
// product theorem for the seven s/p shell types once at setup.
void tabulate(G::Product& out, const G::Shell& u, const G::Shell& v, const std::vector<G::Atom>& atoms)
{
    const auto& left = atoms[u.atom];
    const auto& right = atoms[v.atom];
    const double den = left.en - right.en;
    const double ratio = 2. * std::sqrt(u.zeta * v.zeta) / (u.zeta + v.zeta);
    out.coupling = std::pow(ratio, kGfn2Wexp) * kGfn2Coupling[u.l][v.l] * (1. + kGfn2Enscale * den * den);
    out.inverse_radius = 1. / (left.rpoly + right.rpoly);
    for (int i = 0; i < u.count; ++i)
    {
        for (int j = 0; j < v.count; ++j)
        {
            const int k = i * 4 + j;
            const double a = u.exponent[i];
            const double b = v.exponent[j];
            const double inv = 1. / (a + b);
            const double norm = std::numbers::pi * inv;
            out.weight[k] = u.coefficient[i] * v.coefficient[j] * norm * std::sqrt(norm);
            out.exponent[k] = -a * b * inv;
            out.center[k] = -b * inv;
            out.variance[k] = 0.5 * inv;
        }
    }
}

__device__ void reject(G g, ForceFault* fault, int a, int code)
{
    atomicCAS(g.error, 0, code);
    raise_force_fault(fault, ForceFault::kMolecule, a);
}

__device__ G::Vector endpoint(const Frame::Atoms& atoms, int i)
{
    return {{load_position(atoms.x, atoms.x_corr, i), load_position(atoms.y, atoms.y_corr, i),
             load_position(atoms.z, atoms.z_corr, i)}};
}

// Keep image differences exact before multiplication by a possibly large cell.
__device__ G::Vector relative(G g, const Frame& f, const Box& cell, int i)
{
    G::Vector position;
    const auto& a = f.atoms;
    const auto point = endpoint(a, i);
    const auto origin = endpoint(a, 0);
    bool valid = a.atomic_number[i] == g.atom[i].z;
    for (int k = 0; k < 3; ++k)
    {
        double shift = 0.;
        for (int j = 0; j < 3; ++j)
            shift += cell.cell[3 * k + j] * (static_cast<double>(a.image[3 * i + j]) - a.image[j]);
        const double delta = point.x[k] - origin.x[k] + shift;
        position.x[k] = delta;
        valid = valid && isfinite(delta);
    }
    if (!valid)
        reject(g, f.force_fault, i, 1);
    return position;
}

__device__ G::Vector to_bohr(G::Vector position, double scale)
{
    for (double& x : position.x)
        x = x * scale * units::kAngstromInBohr;
    return position;
}

__global__ void coordinates(G g, Frame f, Box box, double scale)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.atoms)
        g.xyz[i] = to_bohr(relative(g, f, box.current(), i), scale);
}

// One block per occupied cluster slot. The list omits self interactions.
// Each owner claims one row in cluster order. A second claim is an error.
__global__ void molecular_rows(G g, PairList list, ForceFault* fault)
{
    const int slot = blockIdx.x;
    const int a = list.cl_orig_index[slot];
    const int cluster = slot / width;
    const int first = list.cl_row_ptr[cluster];
    const int end = list.cl_row_ptr[cluster + 1];
    if (a < 0 || a >= g.atoms || first < 0 || end < first || end > list.cluster_pair_capacity ||
        end - first != list.num_clusters)
    {
        if (!threadIdx.x)
            reject(g, fault, slot, 2);
        return;
    }
    int* row = g.partners + a * g.atoms;
    for (int index = threadIdx.x; index < list.num_clusters * width; index += blockDim.x)
    {
        const int p = first + index / width;
        const int other = list.cl_col_idx[p];
        if (other < 0 || other >= list.num_clusters)
        {
            reject(g, fault, a, 2);
            continue;
        }
        const int lane = index % width;
        const int target = other * width + lane;
        if (target >= g.atoms)
            continue;
        const int b = list.cl_orig_index[target];
        const auto mask = cluster_mask_jbits(list.cl_mask, p, slot % width);
        if (b < 0 || b >= g.atoms || (target != slot && !(mask & (1u << lane))) || atomicCAS(row + target, -1, b) != -1)
            reject(g, fault, a, 2);
    }
}

// FastTwoSum retains the nonzero parts of an expansion in increasing
// magnitude. The last part gives its sign even after cancellation.
template <int Capacity>
class Expansion
{
    double parts_[Capacity];
    int size_ = 0;

  public:
    __device__ void add(double term)
    {
        int kept = 0;
        for (int i = 0; i < size_; ++i)
        {
            double other = parts_[i];
            if (fabs(term) < fabs(other))
            {
                const double tmp = term;
                term = other;
                other = tmp;
            }
            const double sum = term + other;
            const double low = other - (sum - term);
            if (low != 0.)
                parts_[kept++] = low;
            term = sum;
        }
        if (term != 0.)
            parts_[kept++] = term;
        size_ = kept;
    }

    __device__ void add_product(double x, double y)
    {
        const double product = fma(x, y, 0.);
        add(fma(x, y, -product));
        add(product);
    }

    [[nodiscard]] __device__ int size() const { return size_; }
    [[nodiscard]] __device__ double operator[](int i) const { return parts_[i]; }
};

// Each displacement has two endpoints and at most three split image
// products. Include every square, even that of the subtraction residual.
// Each diagonal or cross product contributes at most two parts.
__device__ bool within_radius(G::Vector a, G::Vector b, const Box& cell, const double* image, double cutoff)
{
    constexpr int terms = 2 + 3 * 2;
    constexpr int products = terms * (terms + 1) / 2;
    Expansion<2 * (3 * products + 1)> gap;
    int exponent = 0;
    const double radius = frexp(cutoff, &exponent);
    gap.add_product(-radius, radius);
    for (int k = 0; k < 3; ++k)
    {
        Expansion<terms> delta;
        delta.add(a.x[k]);
        delta.add(-b.x[k]);
        for (int j = 0; j < 3; ++j)
        {
            const double length = cell.cell[3 * k + j];
            if (image[j] != 0. && length != 0.)
                delta.add_product(length, image[j]);
        }
        for (int i = 0; i < delta.size(); ++i)
        {
            const double x = scalbn(delta[i], -exponent);
            gap.add_product(x, x);
            for (int j = 0; j < i; ++j)
                gap.add_product(2. * x, scalbn(delta[j], -exponent));
        }
    }
    return gap.size() == 0 || gap[gap.size() - 1] < 0.;
}

// Check the original endpoints. Translating each endpoint to atom zero
// first can round a skin pair onto the cutoff. A cell shift may cancel
// the displacement, so only use the fast comparison for equal images.
__device__ bool covered(const Frame::Atoms& atoms, const Box& cell, int a, int b, double cutoff)
{
    const auto pa = endpoint(atoms, a);
    const auto pb = endpoint(atoms, b);
    double image[3];
    bool same = true;
    double raw = 0.;
    for (int k = 0; k < 3; ++k)
    {
        image[k] = static_cast<double>(atoms.image[3 * a + k]) - atoms.image[3 * b + k];
        same = same && image[k] == 0.;
        const double dx = pa.x[k] - pb.x[k];
        raw += dx * dx;
    }
    const double limit = cutoff * cutoff;
    if (same && fabs(raw - limit) > 8. * epsilon * limit)
        return raw < limit;

    return within_radius(pa, pb, cell, image, cutoff);
}

using Pair = ::cuda::std::array<double, 2>;

__device__ void add_pair(G g, int a, int b, G::Vector xa, G::Vector xb, double cutoff, const Frame& f, const Box& cell,
                         Pair& sum)
{
    const auto& left = g.atom[a];
    const auto& right = g.atom[b];
    double rr = 0.;
    for (int d = 0; d < 3; ++d)
    {
        const double dx = xa.x[d] - xb.x[d];
        rr += dx * dx;
    }
    if (!covered(f.atoms, cell, a, b, cutoff) || !(rr > 0.) || !isfinite(rr))
    {
        reject(g, f.force_fault, a, 3);
        return;
    }
    const double r = sqrt(rr);
    const double contact = (4. / 3.) * (left.rcov + right.rcov);
    const double fa = 1. + exp(-kGfn2CnKa * (contact / r - 1.));
    const double fb = 1. + exp(-kGfn2CnKb * ((contact + kGfn2CnShift) / r - 1.));
    sum[0] += 1. / (fa * fb);
    static_assert(kGfn2Kexp == 1.5 && kGfn2KexpLight == 1 && kGfn2Rexp == 1);
    const double power = left.z == 1 && right.z == 1 ? r : r * sqrt(r);
    sum[1] += left.zeff * right.zeff * exp(-sqrt(left.alpha * right.alpha) * power) / r;
}

__device__ void finish(G g, int a, Pair total)
{
    const auto& left = g.atom[a];
    g.cn[a] = total[0];
    g.repulsion[a] = 0.5 * total[1];
    const double ex = exp(-kGfn2AesKexp * (total[0] - left.mpvcn - kGfn2AesShift));
    g.radius[a] = left.mprad + (kGfn2AesRmax - left.mprad) / (1. + ex);
    const int end = left.first_shell + (left.z == 1 ? 1 : 2);
    for (int s = left.first_shell; s < end; ++s)
        g.onsite[s] = g.shell[s].level - g.shell[s].kcn * total[0];
}

// A single tile already has all its partners in the subgroup. Validate
// the permutation and the directed mask before accumulating any pair.
__global__ void single_tile(G g, Frame f, Box box, PairList list, double scale)
{
    const int slot = blockIdx.x;
    const int lane = warp::lane();
    const auto group = warp::subgroup();
    const int b = lane < g.atoms ? list.cl_orig_index[lane] : -1;
    const auto owners = warp::reduce(group, b >= 0 && b < g.atoms ? warp::lane_bit(b) : 0u, warp::BitOr<unsigned>{});
    const auto active = warp::ballot(lane < g.atoms);
    if (owners != active || list.cl_row_ptr[0] != 0 || list.cl_row_ptr[1] != 1 || list.cluster_pair_capacity < 1 ||
        list.cl_col_idx[0] != 0 || cluster_mask_jbits(list.cl_mask, 0, slot) != (active ^ warp::lane_bit(slot)))
    {
        if (!lane)
            reject(g, f.force_fault, slot, 2);
        return;
    }
    const int a = warp::shuffle(b, slot);
    const auto cell = box.current();
    const auto pb = b >= 0 ? relative(g, f, cell, b) : G::Vector{};
    G::Vector pa;
    for (int k = 0; k < 3; ++k)
        pa.x[k] = warp::shuffle(pb.x[k], slot);
    const auto xa = to_bohr(pa, scale);
    Pair sum{};
    if (b >= 0)
    {
        g.partners[a * g.atoms + lane] = b;
        if (a != b)
            add_pair(g, a, b, xa, to_bohr(pb, scale), list.cutoff, f, cell, sum);
    }
    for (double& x : sum)
        x = warp::reduce(group, x, warp::Plus<double>{});
    if (!lane)
    {
        g.xyz[a] = xa;
        finish(g, a, sum);
    }
}

__global__ void coordination(G g, Frame f, Box box, double cutoff)
{
    const auto cell = box.current();
    const int a = blockIdx.x;
    Pair sum{};
    for (int k = threadIdx.x; k < g.atoms; k += blockDim.x)
    {
        const int b = g.partners[a * g.atoms + k];
        if (b < 0)
        {
            reject(g, f.force_fault, a, 2);
            continue;
        }
        if (b == a)
            continue;
        add_pair(g, a, b, g.xyz[a], g.xyz[b], cutoff, f, cell, sum);
    }
    using Reduce = cub::BlockReduce<Pair, kDefaultBlock>;
    __shared__ Reduce::TempStorage temp;
    const auto total = Reduce(temp).Reduce(sum, SumComponents<double, 2>{});
    if (!threadIdx.x)
        finish(g, a, total);
}
} // namespace

struct Gfn2Geometry::Storage
{
    DeviceVector<G::Atom> atom;
    DeviceVector<G::Shell> shell;
    DeviceVector<G::Product> product;
    DeviceVector<int> offset, ao_atom, ao_shell, partners, error;
    DeviceVector<double> neutral, cn, radius, repulsion, onsite, overlap, h0;
    DeviceVector<G::Vector> xyz, dipole;
    DeviceVector<G::Tensor> quadrupole;
};

Gfn2Geometry::~Gfn2Geometry() = default;

Gfn2Geometry::Gfn2Geometry(const BuildContext& ctx) : storage_(std::make_unique<Storage>())
{
    if (!ctx.runtime.md.pair_list)
        throw std::invalid_argument("GFN2 requires a registered NeighborList covering the molecule");
    ctx.runtime.md.pair_list->hooks->require_cluster_pairs();
    const int n = ctx.frame.n_atoms();
    if (n <= 0 || n > std::numeric_limits<int>::max() / n || !ctx.frame.atoms.atomic_number || ctx.frame.n_ghost() ||
        ctx.frame.row_counts)
    {
        throw std::invalid_argument(
            "GFN2 requires one nonempty molecular Frame with atomic_number and 32-bit matrices");
    }
    std::vector<int> z(n);
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    ATV_CUDA_CHECK(
        cudaMemcpyAsync(z.data(), ctx.frame.atoms.atomic_number, n * sizeof(int), cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<G::Atom> atoms;
    std::vector<G::Shell> shells;
    std::array<int, G::kinds> representative{};
    representative.fill(-1);
    std::vector<int> offset{0};
    std::vector<int> ao_atom;
    std::vector<int> ao_shell;
    std::vector<double> neutral;
    for (int a = 0; a < n; ++a)
    {
        const auto& e = element(z[a]);
        atoms.push_back({e.z, static_cast<int>(shells.size()), offset.back(), e.rcov * units::kAngstromInBohr,
                         e.rpoly * units::kAngstromInBohr, e.alpha_rep, e.zeff, e.en, e.mprad, e.mpvcn, e.dkernel,
                         e.qkernel});
        for (int j = 0; j < e.n_shell; ++j)
        {
            const int l = e.l[j];
            G::Shell s{a,
                       offset.back(),
                       l,
                       e.n_prim[j],
                       e.z == 1 ? 0 : 1 + 2 * (e.z - 6) + l,
                       e.zeta[j],
                       e.level[j] * kXtbEvInHartree,
                       e.kcn[j] * kXtbEvInHartree,
                       e.shpoly[j],
                       e.hubbard * e.lgam[j],
                       e.gam3 * kGfn2ThirdOrder[l],
                       {},
                       {}};
            cpu::semiempirical::internal::basis::sto_ng(s.count, e.pqn[j], l, s.zeta, s.exponent, s.coefficient);
            const int size = 2 * l + 1;
            ao_atom.insert(ao_atom.end(), size, a);
            ao_shell.insert(ao_shell.end(), size, static_cast<int>(shells.size()));
            representative[s.kind] = static_cast<int>(shells.size());
            shells.push_back(s);
            offset.push_back(s.ao + size);
            neutral.push_back(e.refocc[j]);
        }
    }
    data_.electrons = static_cast<int>(std::accumulate(neutral.begin(), neutral.end(), 0.));
    const int m = offset.back();
    if (m > std::numeric_limits<int>::max() / m)
        throw std::invalid_argument("GFN2 AO matrix exceeds the 32-bit index range");
    std::vector<G::Product> products(G::kinds * G::kinds);
    for (int i = 0; i < G::kinds; ++i)
    {
        for (int j = 0; j < G::kinds; ++j)
        {
            if (representative[i] >= 0 && representative[j] >= 0)
                tabulate(products[i * G::kinds + j], shells[representative[i]], shells[representative[j]], atoms);
        }
    }
    auto& s = *storage_;
    data_.atoms = n;
    data_.shells = static_cast<int>(shells.size());
    data_.orbitals = m;
    data_.atom = upload(s.atom, atoms);
    data_.shell = upload(s.shell, shells);
    data_.product = upload(s.product, products);
    data_.ao_atom = upload(s.ao_atom, ao_atom);
    data_.ao_shell = upload(s.ao_shell, ao_shell);
    data_.offset = upload(s.offset, offset);
    data_.neutral = upload(s.neutral, neutral);
    auto reserve = [](auto& array, int count) {
        array.resize(count);
        return array.data();
    };
    data_.partners = reserve(s.partners, n * n);
    data_.xyz = reserve(s.xyz, n);
    data_.cn = reserve(s.cn, n);
    data_.radius = reserve(s.radius, n);
    data_.repulsion = reserve(s.repulsion, n);
    data_.onsite = reserve(s.onsite, data_.shells);
    data_.overlap = reserve(s.overlap, m * m);
    data_.h0 = reserve(s.h0, m * m);
    data_.dipole = reserve(s.dipole, m * m);
    data_.quadrupole = reserve(s.quadrupole, m * m);
    data_.error = reserve(s.error, 1);
    // Match Frame fault lifetime. Later graph replays cannot erase an earlier
    // failure before the parent has observed it and decided to retry.
    ATV_CUDA_CHECK(cudaMemsetAsync(data_.error, 0, sizeof(int), stream));
}

void Gfn2Geometry::update(const LaunchContext& ctx, double angstrom_per_unit) const
{
    const auto* list = ctx.runtime.md.pair_list;
    const int n = data_.atoms;
    if (!list || !list->cl_row_ptr || !list->cl_col_idx || !list->cl_mask || !list->cl_orig_index ||
        list->num_clusters != (n + width - 1) / width || !(list->cutoff > 0.) || !std::isfinite(list->cutoff))
        throw std::invalid_argument("GFN2 requires complete NeighborList rows and a finite positive cutoff");
    const auto& a = ctx.frame.atoms;
    if (ctx.frame.n_atoms() != n || !a.atomic_number || !a.x || !a.y || !a.z || !a.image ||
        (kPositionCorrection && (!a.x_corr || !a.y_corr || !a.z_corr)) || !(angstrom_per_unit > 0.) ||
        !std::isfinite(angstrom_per_unit))
        throw std::invalid_argument("GFN2 requires the original Frame layout and a finite positive length conversion");
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    if (list->num_clusters == 1)
    {
        single_tile<<<n, width, 0, stream>>>(data_, ctx.frame, ctx.runtime.host_box, *list, angstrom_per_unit);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    else
    {
        ATV_CUDA_CHECK(cudaMemsetAsync(data_.partners, -1, storage_->partners.bytes(), stream));
        coordinates<<<grid_size(n), kDefaultBlock, 0, stream>>>(data_, ctx.frame, ctx.runtime.host_box,
                                                                angstrom_per_unit);
        ATV_CUDA_CHECK(cudaGetLastError());
        molecular_rows<<<n, kDefaultBlock, 0, stream>>>(data_, *list, ctx.frame.force_fault);
        ATV_CUDA_CHECK(cudaGetLastError());
        coordination<<<n, kDefaultBlock, 0, stream>>>(data_, ctx.frame, ctx.runtime.host_box, list->cutoff);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    gfn2_integrals(data_, stream);
}
} // namespace ATV::cuda::semiempirical::internal
