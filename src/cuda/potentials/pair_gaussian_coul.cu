/// @file cuda/potentials/pair_gaussian_coul.cu
#include "atomiverse/cuda/potentials/pair_gaussian_coul.cuh"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "internal/cluster_tile.cuh"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ATV::cuda {
namespace {

struct Gaussian {
    const force_t* charge;
    const int* type;
    const force_t* widths;
    force_t k;

    struct Param {
        force_t q, eta;
    };
    __device__ Param param(int row) const {
        return {charge[row], widths ? widths[type[row]] : force_t(0)};
    }
    // Slot parameters survive neighbor reuse, BO charges change each step.
    __device__ Param live(Param p, int row) const {
        if (row >= 0)
            p.q = charge[row];
        return p;
    }
    __device__ static Param shfl(Param p, int lane) {
        return {warp::shuffle_converged(p.q, lane),
                warp::shuffle_converged(p.eta, lane)};
    }
    __device__ potentials::PairContribution<acc_t> pair(force_t r2, Param a,
                                                        Param b) const {
        const force_t r = sqrt(r2);
        const force_t pref = k * a.q * b.q;
        const force_t scale = pref / r;
        const force_t hi = fmax(a.eta, b.eta);
        if (hi <= 0)
            return {scale / r2, scale};
        const force_t lo = fmin(a.eta, b.eta);
        // A diffuse pair can nearly cancel its two self energies. Keep
        // the effective width and the small-x energy in tally precision.
        acc_t eta = hi;
        if (lo > 0) {
            const acc_t ratio = acc_t(lo) / hi;
            eta = lo / sqrt(1 + ratio * ratio);
        }
        const force_t x = force_t(eta) * r;
        // Beyond x=27 the Gaussian correction is below double precision.
        if (x > 27)
            return {scale / r2, scale};
        const force_t t = x * x;
        constexpr acc_t c = 1.12837916709551257390; // 2/sqrt(pi)
        constexpr force_t small =
            sizeof(force_t) == sizeof(float) ? 0.25 : 0.05;
        if (x < small) {
            // GaussianChargeKernel::dgreens_dr, cancelling r³ analytically.
            const force_t series =
                force_t(1. / 3)
                - t * (force_t(1. / 5) - t * (force_t(1. / 14) - t / 54));
            const acc_t u = eta * eta * r2;
            // erf(x)/x through x^8. The next term is -2x^10/(1320 sqrt(pi)).
            const acc_t polynomial =
                1 - u * (1. / 3 - u * (1. / 10 - u * (1. / 42 - u / 216)));
            const acc_t energy = c * k * a.q * b.q * eta * polynomial;
            return {2 * c * pref * eta * eta * eta * series, energy};
        }
        const force_t g = erf(x);
        return {scale * (g - force_t(c) * x * exp(-t)) / r2, scale * g};
    }
};

// The diagonal is independent of both neighbor occupancy and cell geometry.
__global__ void add_self(Gaussian term, int owned, const int* counts,
                         EnergyTerm energy) {
    using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage tmp;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    acc_t value = 0;
    if (i < (counts ? counts[0] : owned)) {
        const auto p = term.param(i);
        if (p.eta > 0)
            value = acc_t(0.39894228040143267794) * term.k * p.q * p.q * p.eta;
    }
    const acc_t sum = Reduce(tmp).Sum(value);
    if (threadIdx.x == 0)
        energy.add(sum);
}
} // namespace

struct PairGaussianCoul::State {
    internal::ClusterTileEngine<Gaussian> tiles;
    force_t* widths = nullptr;
    Gaussian term{};
    ~State() { cudaFree(widths); }
};

PairGaussianCoul::PairGaussianCoul(double cutoff,
                                   std::vector<double> eta_by_type,
                                   bool include_self)
    : Pair(cutoff), eta_by_type_(std::move(eta_by_type)),
      include_self_(include_self), state_(std::make_unique<State>()) {
    if (!(cutoff > 0))
        throw std::invalid_argument("PairGaussianCoul: cutoff must be > 0 [Å]");
    for (double eta : eta_by_type_)
        if (!std::isfinite(eta)
            || (eta > 0 && (!std::isfinite(force_t(eta)) || force_t(eta) == 0)))
            throw std::invalid_argument(
                "PairGaussianCoul: provide finite widths representable in "
                "force precision [Å^-1]");
}
PairGaussianCoul::~PairGaussianCoul() = default;
PairGaussianCoul::PairGaussianCoul(PairGaussianCoul&&) noexcept = default;
PairGaussianCoul&
PairGaussianCoul::operator=(PairGaussianCoul&&) noexcept = default;

void PairGaussianCoul::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    if (f.n_ghost() != 0)
        throw std::invalid_argument(
            "PairGaussianCoul requires a single GPU without ghost rows");
    if (f.n_atoms() && (!f.atoms.type || !f.atoms.charge))
        throw std::invalid_argument("PairGaussianCoul: supply kAtom_type and "
                                    "kAtom_charge on the Frame");
    cudaFree(state_->widths);
    state_->widths = nullptr;
    if (!eta_by_type_.empty() && f.n_atoms()) {
        std::vector<int> types(f.n_atoms());
        ATV_CUDA_CHECK(cudaMemcpy(types.data(), f.atoms.type,
                                  types.size() * sizeof(int),
                                  cudaMemcpyDeviceToHost));
        for (int t : types)
            if (t < 0 || static_cast<std::size_t>(t) >= eta_by_type_.size())
                throw std::out_of_range(
                    "PairGaussianCoul: provide a width for atom type "
                    + std::to_string(t));
        const std::vector<force_t> widths(eta_by_type_.begin(),
                                          eta_by_type_.end());
        const auto bytes = widths.size() * sizeof(force_t);
        ATV_CUDA_CHECK(device_malloc(&state_->widths, bytes));
        ATV_CUDA_CHECK(cudaMemcpy(state_->widths, widths.data(), bytes,
                                  cudaMemcpyHostToDevice));
    }
    state_->term = {f.atoms.charge, f.atoms.type, state_->widths,
                    force_t(ctx.runtime.units.coulomb_constant())};
    state_->tiles.build(ctx, state_->term, 0);
}

void PairGaussianCoul::invalidate_inputs(InputChange changes,
                                         const BuildContext& ctx) {
    if (has_input_change(changes, InputChange::Charge))
        state_->tiles.gather(static_cast<cudaStream_t>(ctx.runtime.stream));
}

void PairGaussianCoul::compute(const LaunchContext& ctx) {
    state_->tiles.compute(ctx, force_t(cutoff_) * force_t(cutoff_));
    const auto& f = ctx.frame;
    if (include_self_ && ctx.energy_requested && state_->widths
        && f.capacity() > 0) {
        add_self<<<grid_size(f.capacity()), kDefaultBlock, 0,
                   static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            state_->term, f.n_local(), f.row_counts,
            energy_term(f.scalars, EnergyKind::Pair, true));
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

void PairGaussianCoul::destroy(const DestroyContext&) {
    state_->tiles.destroy();
    cudaFree(state_->widths);
    state_->widths = nullptr;
}
} // namespace ATV::cuda
