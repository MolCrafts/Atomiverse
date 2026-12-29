/// @file cuda/potentials/periodic_torsion.cu
/// @brief Shared CUDA traversal for periodic torsions and harmonic impropers.

#include "atomiverse/core/internal/cvff_force.h"
#include "atomiverse/core/internal/improper_harmonic.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/box.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/potentials/improper_harmonic.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"

#include "internal/topology_types.cuh"

#include <algorithm>
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::cuda
{
DihedralCharmm::DihedralCharmm(const std::vector<double>& K, const std::vector<int>& n,
                               const std::vector<double>& delta, std::vector<double> weights,
                               const std::vector<LJTypeCoeff>& lj14)
    : DihedralCharmm(K, n, delta)
{
    set_.endpoint_ = ATV::internal::Charmm14(K.size(), std::move(weights), lj14);
}

namespace
{

constexpr int kTorsionBlock = 128;

struct TupleView
{
    const int *i, *j, *k, *l, *type;
};

// Each thread evaluates one tuple in FP64, sums its terms and projects
// dE/dφ onto four forces. Energy and
// the six virial components reduce in one CUB collective.
struct EndpointView
{
    const double* weights;
    const ATV::internal::LJ14* pairs;
    int stride;
    const int* types;
    const force_t* charge;
    double constant;
};

template <class Law, bool Weighted>
__global__ __launch_bounds__(kTorsionBlock,
                             4) void torsion_k(const pos_t* __restrict__ x, const pos_t* __restrict__ y,
                                               const pos_t* __restrict__ z, fixed_t* __restrict__ fx,
                                               fixed_t* __restrict__ fy, fixed_t* __restrict__ fz, ForceFault* fault,
                                               EnergyTerm energy, acc_t* __restrict__ stress, TupleView tuples,
                                               Law table, EndpointView endpoint, EnergyTerm pair, cuda::Box box_arg,
                                               int n_tuples, const int* __restrict__ live, const int* enabled)
{
    if (enabled && !*enabled)
        return;
    const auto box = box_arg.current().as<double>();
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    acc_t v = 0;
    acc_t epair = 0;
    acc_t my_v[6] = {};
    DeferredForceAdds<12> adds;
    if (q < n_tuples && q < *live &&
        (table.enabled(tuples.type[q]) || (Weighted && endpoint.weights[tuples.type[q]] > 0)))
    {
        const int i1 = tuples.i[q];
        const int i2 = tuples.j[q];
        const int i3 = tuples.k[q];
        const int i4 = tuples.l[q];
        const int t = tuples.type[q];
        dihedral_geom::Geometry g;
        auto min_image = [&box](double& ax, double& ay, double& az) { box.min_image(ax, ay, az); };
        double f1x = 0;
        double f1y = 0;
        double f1z = 0;
        double f2x = 0;
        double f2y = 0;
        double f2z = 0;
        double f3x = 0;
        double f3y = 0;
        double f3z = 0;
        double f4x = 0;
        double f4y = 0;
        double f4z = 0;
        if (dihedral_geom::fill(x[i1], y[i1], z[i1], x[i2], y[i2], z[i2], x[i3], y[i3], z[i3], x[i4], y[i4], z[i4],
                                min_image, g))
        {

            v = acc_t(
                ATV::internal::torsion_force(table, t, g, f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z, f4x, f4y, f4z));
            // CPU Voigt6: (−b1, F1) + (b2, F3 + F4) + (b3, F4).
            const double g34x = f3x + f4x;
            const double g34y = f3y + f4y;
            const double g34z = f3z + f4z;
            my_v[0] = static_cast<acc_t>(-g.b1x * f1x + g.b2x * g34x + g.b3x * f4x);
            my_v[1] = static_cast<acc_t>(-g.b1y * f1y + g.b2y * g34y + g.b3y * f4y);
            my_v[2] = static_cast<acc_t>(-g.b1z * f1z + g.b2z * g34z + g.b3z * f4z);
            my_v[3] = static_cast<acc_t>(-g.b1x * f1y + g.b2x * g34y + g.b3x * f4y);
            my_v[4] = static_cast<acc_t>(-g.b1x * f1z + g.b2x * g34z + g.b3x * f4z);
            my_v[5] = static_cast<acc_t>(-g.b1y * f1z + g.b2y * g34z + g.b3y * f4z);
        }
        if constexpr (Weighted)
        {
            if (double w = endpoint.weights[t]; w != 0)
            {
                const auto e = ATV::internal::charmm_endpoint(
                    g, endpoint.pairs[endpoint.types[i1] * endpoint.stride + endpoint.types[i4]], w,
                    endpoint.constant * endpoint.charge[i1] * endpoint.charge[i4]);
                epair = static_cast<acc_t>(e.energy);
                f1x += e.fx;
                f1y += e.fy;
                f1z += e.fz;
                f4x -= e.fx;
                f4y -= e.fy;
                f4z -= e.fz;
                my_v[0] += e.dx * e.fx;
                my_v[1] += e.dy * e.fy;
                my_v[2] += e.dz * e.fz;
                my_v[3] += e.dx * e.fy;
                my_v[4] += e.dx * e.fz;
                my_v[5] += e.dy * e.fz;
            }
        }
        if (fx)
        {
            adds.add(0, fx, i1, f1x, fault);
            adds.add(1, fy, i1, f1y, fault);
            adds.add(2, fz, i1, f1z, fault);
            adds.add(3, fx, i2, f2x, fault);
            adds.add(4, fy, i2, f2y, fault);
            adds.add(5, fz, i2, f2z, fault);
            adds.add(6, fx, i3, f3x, fault);
            adds.add(7, fy, i3, f3y, fault);
            adds.add(8, fz, i3, f3z, fault);
            adds.add(9, fx, i4, f4x, fault);
            adds.add(10, fy, i4, f4y, fault);
            adds.add(11, fz, i4, f4z, fault);
        }
    }
    // Null energy/stress: the step has no eflag/vflag.
    if (energy || stress != nullptr)
    {
        constexpr int N = Weighted ? 8 : 7;
        ::cuda::std::array<acc_t, N> my_vals = {v, my_v[0], my_v[1], my_v[2], my_v[3], my_v[4], my_v[5]};
        if constexpr (Weighted)
            my_vals[7] = epair;
        using Reduce = cub::BlockReduce<::cuda::std::array<acc_t, N>, kTorsionBlock>;
        __shared__ typename Reduce::TempStorage reduction;
        const auto out = Reduce(reduction).Reduce(my_vals, SumComponents<acc_t, N>{});
        if (threadIdx.x == 0)
        {
            if (energy)
                energy.add(out[0]);
            if constexpr (Weighted)
            {
                if (pair)
                    pair.add(out[7]);
            }
            if (stress != nullptr)
            {
#pragma unroll
                for (int c = 0; c < 6; ++c)
                    atomicAdd(&stress[c], out[c + 1]);
            }
        }
    }
    adds.check(fault);
}

template <class T>
using DevicePtr = std::unique_ptr<T, decltype(&cudaFree)>;

template <class T>
DevicePtr<T> upload(const std::vector<T>& host)
{
    T* device = nullptr;
    const std::size_t bytes = std::max<std::size_t>(1, host.size()) * sizeof(T);
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, bytes));
    DevicePtr<T> owner(device, cudaFree);
    if (!host.empty())
        ATV_CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return owner;
}

template <bool Weighted = false, class Law>
void launch_torsion(const LaunchContext& ctx, bool improper, Law table, EndpointView endpoint = {})
{
    auto& f = ctx.frame;
    const int count = improper ? f.n_impropers() : f.n_dihedrals();
    if (count == 0)
        return;
    const TupleView tuples =
        improper
            ? TupleView{f.impropers.atomi, f.impropers.atomj, f.impropers.atomk, f.impropers.atoml, f.impropers.type}
            : TupleView{f.dihedrals.atomi, f.dihedrals.atomj, f.dihedrals.atomk, f.dihedrals.atoml, f.dihedrals.type};
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    torsion_k<Law, Weighted><<<grid_size(count, kTorsionBlock), kTorsionBlock, 0, stream>>>(
        f.atoms.x, f.atoms.y, f.atoms.z, ctx.forces_requested ? f.atoms.fx : nullptr, f.atoms.fy, f.atoms.fz,
        f.force_fault,
        energy_term(f.scalars, improper ? EnergyKind::Improper : EnergyKind::Dihedral, ctx.energy_requested),
        ctx.stress_requested ? &f.scalars->stress[0] : nullptr, tuples, table, endpoint,
        energy_term(f.scalars, EnergyKind::Pair, Weighted && ctx.energy_requested), ctx.runtime.host_box, count,
        improper ? f.impropers.n_impropers : f.dihedrals.n_dihedrals, ctx.runtime.opt.enabled);
    ATV_CUDA_CHECK(cudaGetLastError());
}

} // namespace

struct PeriodicTorsionSet::State
{
    DevicePtr<int> offset;
    DevicePtr<double> K;
    DevicePtr<int> n;
    DevicePtr<double> cos_delta, sin_delta;
    DevicePtr<char> active;

    DevicePtr<double> weights{nullptr, cudaFree};
    DevicePtr<ATV::internal::LJ14> pairs{nullptr, cudaFree};
    explicit State(const TorsionTable& table)
        : offset(upload(table.offset)), K(upload(table.K)), n(upload(table.n)), cos_delta(upload(table.cos_delta)),
          sin_delta(upload(table.sin_delta)), active(upload(table.active))
    {
    }
};

PeriodicTorsionSet::PeriodicTorsionSet(const std::vector<std::vector<TorsionTerm>>& terms, Topology topology,
                                       const char* style)
    : table_(terms, style), topology_(topology), style_(style)
{
}

PeriodicTorsionSet::~PeriodicTorsionSet() = default;
PeriodicTorsionSet::PeriodicTorsionSet(PeriodicTorsionSet&&) noexcept = default;
PeriodicTorsionSet& PeriodicTorsionSet::operator=(PeriodicTorsionSet&&) noexcept = default;

void PeriodicTorsionSet::build(const BuildContext& ctx)
{
    const auto& f = ctx.frame;
    const bool improper = topology_ == Topology::Improper;
    internal::require_topology_types(style_, improper ? f.impropers.type : f.dihedrals.type,
                                     improper ? f.n_impropers() : f.n_dihedrals(), table_.n_types());
    state_ = std::make_unique<State>(table_);
    if (!endpoint_.weight.empty())
    {
        state_->weights = upload(endpoint_.weight);
        state_->pairs = upload(endpoint_.pairs);
    }
}

void PeriodicTorsionSet::compute(const LaunchContext& ctx)
{
    if (!state_)
        throw std::logic_error(std::string(style_) + ": launch before build");
    const ATV::internal::PeriodicView table{state_->offset.get(),    state_->K.get(),         state_->n.get(),
                                            state_->cos_delta.get(), state_->sin_delta.get(), state_->active.get()};
    if (topology_ == Topology::Improper)
    {
        launch_torsion(ctx, true, ATV::internal::CvffView{table});
    }
    else if (state_->weights)
    {
        launch_torsion<true>(ctx, false, table,
                             {state_->weights.get(), state_->pairs.get(), endpoint_.stride, ctx.frame.atoms.type,
                              ctx.frame.atoms.charge, ctx.runtime.units.coulomb_constant()});
    }
    else
    {
        launch_torsion(ctx, false, table);
    }
}

void PeriodicTorsionSet::destroy() { state_.reset(); }

DihedralCharmm::DihedralCharmm(const std::vector<double>& K, const std::vector<int>& n,
                               const std::vector<double>& delta)
    : set_(charmm_torsion_terms(K, n, delta), PeriodicTorsionSet::Topology::Dihedral, "DihedralCharmm")
{
}

void DihedralCharmm::build(const BuildContext& ctx)
{
    if (const auto* respa = ctx.runtime.md.respa;
        respa && (respa->level(ATV::md::RespaTerm::dihedral) != respa->level(ATV::md::RespaTerm::pair)))
    {
        throw std::invalid_argument("DihedralCharmm: pair and dihedral "
                                    "require the same rRESPA level");
    }
    set_.build(ctx);
}

void DihedralCharmm::check_endpoints(const Frame& f, const std::vector<const ATV::internal::Charmm14*>& terms)
{
    const auto& a = f.atoms;
    const int n = f.n_atoms();
    if (!a.type || !a.charge || !a.nspecial || !a.special || !a.tag || !a.maxspecial || n != f.n_local())
    {
        throw std::invalid_argument("DihedralCharmm: provide complete Frame, "
                                    "types, charges and build_special_list()");
    }
    auto read = []<typename T>(const T* src, size_t count) {
        std::vector<T> host(count);
        if (count)
            ATV_CUDA_CHECK(cudaMemcpy(host.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    };
    const auto tags = read(a.tag, n);
    if (std::set<std::int64_t>(tags.begin(), tags.end()).size() != tags.size())
        throw std::invalid_argument("DihedralCharmm: expected unique tags");
    const auto types = read(a.type, n);
    const auto counts = read(a.nspecial, 3 * n);
    const auto partners = read(a.special, static_cast<size_t>(n) * a.maxspecial);
    ATV::internal::CharmmGraph graph(n);
    const auto bi = read(f.bonds.atomi, f.n_bonds());
    const auto bj = read(f.bonds.atomj, f.n_bonds());
    for (int b = 0; b < f.n_bonds(); ++b)
        graph.bond(bi[b], bj[b]);
    const auto& d = f.dihedrals;
    const int nd = f.n_dihedrals();
    const auto i = read(d.atomi, nd);
    const auto j = read(d.atomj, nd);
    const auto k = read(d.atomk, nd);
    const auto l = read(d.atoml, nd);
    const auto t = read(d.type, nd);
    for (int m = 0; m < nd; ++m)
    {
        for (const auto* p : terms)
        {
            graph.check(*p, t[m], i[m], j[m], k[m], l[m], types.data(), tags.data(), counts.data(), partners.data(),
                        a.maxspecial);
        }
    }
}

DihedralFourier::DihedralFourier(const std::vector<std::vector<TorsionTerm>>& terms)
    : set_(terms, PeriodicTorsionSet::Topology::Dihedral, "DihedralFourier")
{
}

ImproperCvff::ImproperCvff(const std::vector<double>& K, const std::vector<int>& d, const std::vector<int>& n)
    : set_(cvff_torsion_terms(K, d, n), PeriodicTorsionSet::Topology::Improper, "ImproperCvff")
{
}

struct ImproperHarmonic::State
{
    DevicePtr<double> K, chi0;

    State(const std::vector<double>& k, const std::vector<double>& angles) : K(upload(k)), chi0(upload(angles)) {}
};

ImproperHarmonic::ImproperHarmonic(std::vector<double> K, std::vector<double> chi0)
    : K_(std::move(K)), chi0_(std::move(chi0))
{
    ATV::internal::validate_improper_harmonic(K_, chi0_);
}
ImproperHarmonic::~ImproperHarmonic() = default;
ImproperHarmonic::ImproperHarmonic(ImproperHarmonic&&) noexcept = default;
ImproperHarmonic& ImproperHarmonic::operator=(ImproperHarmonic&&) noexcept = default;

void ImproperHarmonic::build(const BuildContext& ctx)
{
    internal::require_topology_types("ImproperHarmonic", ctx.frame.impropers.type, ctx.frame.n_impropers(),
                                     static_cast<int>(K_.size()));
    state_ = std::make_unique<State>(K_, chi0_);
}

void ImproperHarmonic::launch(const LaunchContext& ctx)
{
    if (!state_)
        throw std::logic_error("ImproperHarmonic: launch before build");
    launch_torsion(ctx, true, ATV::internal::HarmonicImproperView{state_->K.get(), state_->chi0.get()});
}

void ImproperHarmonic::destroy(const DestroyContext& /*ctx*/) { state_.reset(); }

} // namespace ATV::cuda
