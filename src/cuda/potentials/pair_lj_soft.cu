/// @file cuda/potentials/pair_lj_soft.cu
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pair_lj_soft.cuh"
#include "internal/cluster_tile.cuh"
#include <bit>
#include <cmath>
#include <stdexcept>

namespace ATV::cuda {

struct PairLJSoft::State {
    internal::ClusterTileEngine<tile::LJSoft> tiles;
    tile::LJSoft term{};
};

PairLJSoft::PairLJSoft(double epsilon, double sigma, double cutoff,
                       double alpha, double p)
    : Pair(cutoff), p_(p), state_(std::make_unique<State>()) {
    if (!(epsilon > 0.0))
        throw std::invalid_argument("PairLJSoft: epsilon must be > 0");
    if (!(sigma > 0.0))
        throw std::invalid_argument("PairLJSoft: sigma must be > 0");
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairLJSoft: cutoff must be > 0");
    if (!(alpha > 0.0))
        throw std::invalid_argument("PairLJSoft: alpha must be > 0");
    if (!(p > 0.0))
        throw std::invalid_argument("PairLJSoft: p must be > 0");

    const double sigma6 = sigma * sigma * sigma * sigma * sigma * sigma;
    alpha_sigma6_ = alpha * sigma6;
    const double inv = 1 / (cutoff * cutoff), t = inv * inv * inv * sigma6;
    state_->term = {{1, 0, 1},
                    force_t(sigma6),
                    force_t(4 * epsilon),
                    force_t(4 * epsilon * (t * t - t))};
}

PairLJSoft::~PairLJSoft() = default;
PairLJSoft::PairLJSoft(PairLJSoft&&) noexcept = default;
PairLJSoft& PairLJSoft::operator=(PairLJSoft&&) noexcept = default;

void PairLJSoft::build(const BuildContext& ctx) {
    derivative_ = 0;
    state_->tiles.build(ctx, state_->term, 0);
}

void PairLJSoft::destroy(const DestroyContext&) { state_->tiles.destroy(); }

std::uint64_t PairLJSoft::graph_epoch() const {
    return std::bit_cast<std::uint64_t>(lambda);
}

void PairLJSoft::on_retrieve(const BuildContext&) {
    derivative_ = state_->tiles.derivative();
}

void PairLJSoft::compute(const LaunchContext& ctx) {
    state_->tiles.set_law({lambda, alpha_sigma6_, p_});
    state_->tiles.compute(ctx, force_t(cutoff_) * force_t(cutoff_));
}

} // namespace ATV::cuda
