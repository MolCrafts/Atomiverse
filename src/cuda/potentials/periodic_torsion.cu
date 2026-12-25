/// @file cuda/potentials/periodic_torsion.cu
/// @brief Shared CUDA traversal for periodic torsions and harmonic impropers.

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

namespace ATV {
namespace cuda {

namespace {

constexpr int kTorsionBlock = 128;

struct TableView {
    const int* offset;
    const double* K;
    const int* n;
    const double* cos_delta;
    const double* sin_delta;
    const char* active;

    __device__ bool enabled(int t) const { return active[t]; }
    __device__ void evaluate(int t, const dihedral_geom::Geometry& g, double& e,
                             double& first) const {
        double second;
        torsion_sum(offset[t], offset[t + 1], K, n, cos_delta, sin_delta,
                    g.cos_phi, g.sin_phi, e, first, second);
    }
};

struct TupleView {
    const int *i, *j, *k, *l, *type;
};

// Each thread evaluates one tuple in FP64, sums its terms and projects
// dE/dφ onto four forces. Energy and
// the six virial components reduce in one CUB collective.
template <class Law>
__global__ __launch_bounds__(kTorsionBlock, 4) void torsion_k(
    const pos_t* __restrict__ x, const pos_t* __restrict__ y,
    const pos_t* __restrict__ z, fixed_t* __restrict__ fx,
    fixed_t* __restrict__ fy, fixed_t* __restrict__ fz, ForceFault* fault,
    EnergyTerm energy, acc_t* __restrict__ stress, TupleView tuples, Law table,
    cuda::Box box_arg, int n_tuples, const int* __restrict__ live) {
    const auto box = box_arg.current().as<double>();
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    acc_t v = 0;
    acc_t my_v[6] = {};
    DeferredForceAdds<12> adds;
    if (q < n_tuples && q < *live && table.enabled(tuples.type[q])) {
        const int i1 = tuples.i[q], i2 = tuples.j[q], i3 = tuples.k[q],
                  i4 = tuples.l[q], t = tuples.type[q];
        dihedral_geom::Geometry g;
        auto min_image = [&box](double& ax, double& ay, double& az) {
            box.min_image(ax, ay, az);
        };
        if (dihedral_geom::fill(x[i1], y[i1], z[i1], x[i2], y[i2], z[i2], x[i3],
                                y[i3], z[i3], x[i4], y[i4], z[i4], min_image,
                                g)) {
            double e, dE_dphi;
            table.evaluate(t, g, e, dE_dphi);
            double f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z, f4x, f4y, f4z;
            dihedral_geom::forces_from_dE_dphi(g, dE_dphi, f1x, f1y, f1z, f2x,
                                               f2y, f2z, f3x, f3y, f3z, f4x,
                                               f4y, f4z);
            v = acc_t(e);
            if (fx) {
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
            // CPU Voigt6: (−b1, F1) + (b2, F3 + F4) + (b3, F4).
            const double g34x = f3x + f4x, g34y = f3y + f4y, g34z = f3z + f4z;
            my_v[0] = acc_t(-g.b1x * f1x + g.b2x * g34x + g.b3x * f4x);
            my_v[1] = acc_t(-g.b1y * f1y + g.b2y * g34y + g.b3y * f4y);
            my_v[2] = acc_t(-g.b1z * f1z + g.b2z * g34z + g.b3z * f4z);
            my_v[3] = acc_t(-g.b1x * f1y + g.b2x * g34y + g.b3x * f4y);
            my_v[4] = acc_t(-g.b1x * f1z + g.b2x * g34z + g.b3x * f4z);
            my_v[5] = acc_t(-g.b1y * f1z + g.b2y * g34z + g.b3y * f4z);
        }
    }
    // Null energy/stress: the step has no eflag/vflag (LAMMPS ev_set).
    if (energy || stress != nullptr) {
        ::cuda::std::array<acc_t, 7> my_vals = {
            v, my_v[0], my_v[1], my_v[2], my_v[3], my_v[4], my_v[5]};
        using Reduce =
            cub::BlockReduce<::cuda::std::array<acc_t, 7>, kTorsionBlock>;
        __shared__ typename Reduce::TempStorage reduction;
        const auto out =
            Reduce(reduction).Reduce(my_vals, SumComponents<acc_t, 7>{});
        if (threadIdx.x == 0) {
            if (energy)
                energy.add(out[0]);
            if (stress != nullptr) {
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
DevicePtr<T> upload(const std::vector<T>& host) {
    T* device = nullptr;
    const std::size_t bytes = std::max<std::size_t>(1, host.size()) * sizeof(T);
    ATV_CUDA_CHECK(ATV::cuda::device_malloc(&device, bytes));
    DevicePtr<T> owner(device, cudaFree);
    if (!host.empty())
        ATV_CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T),
                                  cudaMemcpyHostToDevice));
    return owner;
}

template <class Law>
void launch_torsion(const LaunchContext& ctx, bool improper, Law table) {
    auto& f = ctx.frame;
    const int count = improper ? f.n_impropers() : f.n_dihedrals();
    if (count == 0)
        return;
    const TupleView tuples =
        improper
            ? TupleView{f.impropers.atomi, f.impropers.atomj, f.impropers.atomk,
                        f.impropers.atoml, f.impropers.type}
            : TupleView{f.dihedrals.atomi, f.dihedrals.atomj, f.dihedrals.atomk,
                        f.dihedrals.atoml, f.dihedrals.type};
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    torsion_k<Law>
        <<<grid_size(count, kTorsionBlock), kTorsionBlock, 0, stream>>>(
            f.atoms.x, f.atoms.y, f.atoms.z,
            ctx.forces_requested ? f.atoms.fx : nullptr, f.atoms.fy, f.atoms.fz,
            f.force_fault,
            energy_term(f.scalars,
                        improper ? EnergyKind::Improper : EnergyKind::Dihedral,
                        ctx.energy_requested),
            ctx.stress_requested ? &f.scalars->stress[0] : nullptr, tuples,
            table, ctx.runtime.host_box, count,
            improper ? f.impropers.n_impropers : f.dihedrals.n_dihedrals);
    ATV_CUDA_CHECK(cudaGetLastError());
}

} // namespace

struct PeriodicTorsionSet::State {
    DevicePtr<int> offset;
    DevicePtr<double> K;
    DevicePtr<int> n;
    DevicePtr<double> cos_delta, sin_delta;
    DevicePtr<char> active;

    explicit State(const TorsionTable& table)
        : offset(upload(table.offset)), K(upload(table.K)), n(upload(table.n)),
          cos_delta(upload(table.cos_delta)),
          sin_delta(upload(table.sin_delta)), active(upload(table.active)) {}
};

PeriodicTorsionSet::PeriodicTorsionSet(
    std::vector<std::vector<TorsionTerm>> terms, Topology topology,
    const char* style)
    : table_(terms, style), topology_(topology), style_(style) {}

PeriodicTorsionSet::~PeriodicTorsionSet() = default;
PeriodicTorsionSet::PeriodicTorsionSet(PeriodicTorsionSet&&) noexcept = default;
PeriodicTorsionSet&
PeriodicTorsionSet::operator=(PeriodicTorsionSet&&) noexcept = default;

void PeriodicTorsionSet::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    const bool improper = topology_ == Topology::Improper;
    internal::require_topology_types(
        style_, improper ? f.impropers.type : f.dihedrals.type,
        improper ? f.n_impropers() : f.n_dihedrals(), table_.n_types());
    state_ = std::make_unique<State>(table_);
}

void PeriodicTorsionSet::compute(const LaunchContext& ctx) {
    if (!state_)
        throw std::logic_error(std::string(style_) + ": launch before build");
    const TableView table{state_->offset.get(),    state_->K.get(),
                          state_->n.get(),         state_->cos_delta.get(),
                          state_->sin_delta.get(), state_->active.get()};
    launch_torsion(ctx, topology_ == Topology::Improper, table);
}

void PeriodicTorsionSet::destroy() { state_.reset(); }

DihedralCharmm::DihedralCharmm(std::vector<double> K, std::vector<int> n,
                               std::vector<double> delta)
    : set_(charmm_torsion_terms(K, n, delta),
           PeriodicTorsionSet::Topology::Dihedral, "DihedralCharmm") {}

DihedralFourier::DihedralFourier(std::vector<std::vector<TorsionTerm>> terms)
    : set_(std::move(terms), PeriodicTorsionSet::Topology::Dihedral,
           "DihedralFourier") {}

ImproperCvff::ImproperCvff(std::vector<double> K, std::vector<int> d,
                           std::vector<int> n)
    : set_(cvff_torsion_terms(K, d, n), PeriodicTorsionSet::Topology::Improper,
           "ImproperCvff") {}

struct ImproperHarmonic::State {
    DevicePtr<double> K, chi0;

    State(const std::vector<double>& k, const std::vector<double>& angles)
        : K(upload(k)), chi0(upload(angles)) {}
};

ImproperHarmonic::ImproperHarmonic(std::vector<double> K,
                                   std::vector<double> chi0)
    : K_(std::move(K)), chi0_(std::move(chi0)) {
    ATV::internal::validate_improper_harmonic(K_, chi0_);
}
ImproperHarmonic::~ImproperHarmonic() = default;
ImproperHarmonic::ImproperHarmonic(ImproperHarmonic&&) noexcept = default;
ImproperHarmonic&
ImproperHarmonic::operator=(ImproperHarmonic&&) noexcept = default;

void ImproperHarmonic::build(const BuildContext& ctx) {
    internal::require_topology_types(
        "ImproperHarmonic", ctx.frame.impropers.type, ctx.frame.n_impropers(),
        static_cast<int>(K_.size()));
    state_ = std::make_unique<State>(K_, chi0_);
}

void ImproperHarmonic::launch(const LaunchContext& ctx) {
    if (!state_)
        throw std::logic_error("ImproperHarmonic: launch before build");
    launch_torsion(ctx, true,
                   ATV::internal::HarmonicImproperView{state_->K.get(),
                                                       state_->chi0.get()});
}

void ImproperHarmonic::destroy(const DestroyContext&) { state_.reset(); }

} // namespace cuda
} // namespace ATV
