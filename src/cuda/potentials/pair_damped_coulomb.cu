#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/potentials/pair_damped_coulomb.cuh"
#include "atomiverse/potentials/internal/damped_coulomb.h"
#include "internal/coulomb_pair.cuh"

namespace ATV::cuda::internal {
namespace {
template <bool DSF>
struct DampedTerm {
    using Sites = CoulombPair<false>;
    using Param = Sites::Param;
    Sites sites;
    potentials::internal::DampedCoulomb<DSF> law{0, 1};

    __device__ Param param(int row) const { return sites.param(row); }
    __device__ static Param shfl(Param p, int lane) {
        return Sites::shfl(p, lane);
    }
    __device__ potentials::PairContribution<double> pair(force_t r2, Param a,
                                                         Param b) const {
        const double r = sqrt(double(r2));
        const double inv = 1 / r;
        const double x = law.alpha * r;
        const double g = exp(-x * x);
        const double screened = DSF ? law.dsf_erfc(x, g) : erfc(x);
        const auto factors = law.factors(double(r2), r, inv, screened, g);
        const double qq = sites.base.kernel.qqr2e * a.q * b.q;
        // A zero shell weight still leaves the screening and shift terms.
        const double bare = (1.0 - sites.scale(a.row, b.row)) * qq * inv;
        return {qq * factors.fpair - bare / r2, qq * factors.energy - bare};
    }
};

// Include isolated owners even when no tile survives the cutoff.
__global__ void add_damped_self(const force_t* q, double coefficient, int owned,
                                const int* counts, EnergyTerm energy) {
    using Reduce = cub::BlockReduce<acc_t, kDefaultBlock>;
    __shared__ typename Reduce::TempStorage tmp;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const acc_t charge = i < (counts ? counts[0] : owned) ? q[i] : 0;
    const acc_t sum = Reduce(tmp).Sum(charge * charge);
    if (threadIdx.x == 0)
        energy.add(coefficient * sum);
}
} // namespace

template <bool DSF>
struct DampedPair<DSF>::State {
    potentials::internal::DampedCoulomb<DSF> law;
    CoulombWeights weights;
    double constant = 0;
    double self = 0;
    ClusterTileEngine<DampedTerm<DSF>> tiles;

    State(double alpha, double cutoff) : law(alpha, cutoff) {}
};

template <bool DSF>
DampedPair<DSF>::DampedPair(double alpha, double cutoff)
    : Pair(cutoff), state_(std::make_unique<State>(alpha, cutoff)) {}
template <bool DSF>
DampedPair<DSF>::~DampedPair() = default;
template <bool DSF>
DampedPair<DSF>::DampedPair(DampedPair&&) noexcept = default;
template <bool DSF>
DampedPair<DSF>& DampedPair<DSF>::operator=(DampedPair&&) noexcept = default;

template <bool DSF>
DampedPair<DSF>& DampedPair<DSF>::set_special_bonds(double s12, double s13,
                                                    double s14) & {
    for (double s : {s12, s13, s14})
        if (!(s >= 0 && s <= 1))
            throw std::invalid_argument(
                "Coulomb shell weights must be in [0,1]");
    state_->weights.set(s12, s13, s14);
    return *this;
}
template <bool DSF>
DampedPair<DSF>& DampedPair<DSF>::set_coulomb_constant(double k) & {
    if (!(k > 0) || !std::isfinite(k))
        throw std::invalid_argument(
            "Coulomb constant must be finite and positive");
    state_->constant = k;
    return *this;
}

template <bool DSF>
void DampedPair<DSF>::build(const BuildContext& ctx) {
    auto& s = *state_;
    const double k =
        s.constant > 0 ? s.constant : ctx.runtime.units.coulomb_constant();
    s.self = k * s.law.self;
    s.tiles.build(
        ctx, {{ctx.frame, {k, s.law.alpha, s.law.cutoff_sq}, s.weights}, s.law},
        0);
}

template <bool DSF>
void DampedPair<DSF>::invalidate_inputs(InputChange changes,
                                        const BuildContext& ctx) {
    if (has_input_change(changes, InputChange::Charge))
        state_->tiles.gather(static_cast<cudaStream_t>(ctx.runtime.stream));
}

template <bool DSF>
void DampedPair<DSF>::compute(const LaunchContext& ctx) {
    state_->tiles.compute(ctx, force_t(cutoff_) * force_t(cutoff_));
    const auto& f = ctx.frame;
    if (ctx.energy_requested && f.capacity() > 0) {
        add_damped_self<<<grid_size(f.capacity()), kDefaultBlock, 0,
                          static_cast<cudaStream_t>(ctx.runtime.stream)>>>(
            f.atoms.charge, state_->self, f.n_local(), f.row_counts,
            energy_term(f.scalars, EnergyKind::Pair, true));
        ATV_CUDA_CHECK(cudaGetLastError());
    }
}

template <bool DSF>
void DampedPair<DSF>::destroy(const DestroyContext&) {
    state_->tiles.destroy();
}

template class DampedPair<true>;
template class DampedPair<false>;
} // namespace ATV::cuda::internal
