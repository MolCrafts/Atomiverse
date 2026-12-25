/// @file cuda/potentials/pair_dpd.cu
#include "atomiverse/cuda/potentials/pair_dpd.cuh"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/component/context.cuh"
#include "internal/cluster_tile.cuh"

namespace ATV::cuda {

struct PairDpd::State {
    internal::ClusterTileEngine<tile::Dpd> tiles;
    tile::Dpd term{};
    double temperature;
    double single_point_scale;
    std::vector<double> amplitudes;
    double* table = nullptr;
    ~State() { cudaFree(table); }
};

PairDpd::PairDpd(double a, double gamma, double temperature, double cutoff,
                 double dt, std::uint64_t seed)
    : Pair(cutoff), state_(std::make_unique<State>()) {
    potentials::internal::validate_dpd(a, gamma, temperature, cutoff);
    state_->amplitudes.push_back(a);
    state_->temperature = temperature;
    state_->term.gamma = gamma;
    state_->term.cutoff = cutoff;
    state_->term.seed = seed;
    state_->single_point_scale = potentials::internal::dpd_inv_sqrt_dt(dt);
    state_->term.inv_sqrt_dt = state_->single_point_scale;
}

PairDpd::PairDpd(std::vector<std::vector<double>> matrix, double gamma,
                 double temperature, double cutoff, double dt,
                 std::uint64_t seed)
    : PairDpd(0, gamma, temperature, cutoff, dt, seed) {
    potentials::internal::validate_dpd_matrix(matrix);
    state_->term.width = matrix.size();
    auto& a = state_->amplitudes;
    a.clear();
    a.reserve(matrix.size() * matrix.size());
    for (const auto& row : matrix)
        a.insert(a.end(), row.begin(), row.end());
}

PairDpd::~PairDpd() = default;
PairDpd::PairDpd(PairDpd&&) noexcept = default;
PairDpd& PairDpd::operator=(PairDpd&&) noexcept = default;

int PairDpd::packed_tiles() const { return state_->tiles.packed_tiles(); }

void PairDpd::set_step(BigInt step) {
    const auto origin = static_cast<std::uint64_t>(step);
    if (state_->term.origin != origin) {
        state_->term.origin = origin;
        ++epoch_;
    }
}

void PairDpd::set_timestep(double dt) {
    set_noise_scale(potentials::internal::dpd_inv_sqrt_dt(dt));
}

void PairDpd::set_noise_scale(double scale) {
    if (state_->term.inv_sqrt_dt != scale) {
        state_->term.inv_sqrt_dt = scale;
        ++epoch_;
    }
}

void PairDpd::build(const BuildContext& ctx) {
    auto& s = *state_;
    auto& t = s.term;
    const auto& f = ctx.frame;
    if (f.n_ghost() || f.row_counts)
        throw std::invalid_argument("cuda::PairDpd requires a single GPU");
    const auto& a = f.atoms;
    if (f.n_atoms() && (!a.vx || !a.vy || !a.vz || !a.tag))
        throw std::invalid_argument(
            "cuda::PairDpd: supply atom tags and velocities on the Frame");
    t.tags = a.tag;
    t.types = t.width ? a.type : nullptr;
    if (t.width && f.n_atoms()) {
        if (!t.types)
            throw std::invalid_argument(std::string("cuda::PairDpd: ")
                                        + atom_field_how_to("type"));
        std::vector<int> types(f.n_atoms());
        ATV_CUDA_CHECK(cudaMemcpy(types.data(), t.types,
                                  types.size() * sizeof(int),
                                  cudaMemcpyDeviceToHost));
        for (int type : types)
            if (type < 0 || static_cast<std::size_t>(type) >= t.width)
                throw std::invalid_argument(
                    "PairDpd: atom type out of a_matrix range");
    }
    t.sigma = std::sqrt(2 * t.gamma * ctx.runtime.units.boltzmann_constant()
                        * s.temperature);
    const auto bytes = s.amplitudes.size() * sizeof(double);
    cudaFree(s.table);
    s.table = nullptr;
    ATV_CUDA_CHECK(device_malloc(&s.table, bytes));
    ATV_CUDA_CHECK(cudaMemcpy(s.table, s.amplitudes.data(), bytes,
                              cudaMemcpyHostToDevice));
    t.amplitudes = s.table;
    s.tiles.build(ctx, t, 0);
}

void PairDpd::destroy(const DestroyContext&) {
    set_noise_scale(state_->single_point_scale);
    state_->tiles.destroy();
    cudaFree(state_->table);
    state_->table = nullptr;
}

void PairDpd::compute(const LaunchContext& ctx) {
    auto live = state_->term;
    live.vx = ctx.frame.atoms.vx;
    live.vy = ctx.frame.atoms.vy;
    live.vz = ctx.frame.atoms.vz;
    // Setup precedes the driver's upload of the device clock. Offset the
    // unsigned origin so the first preparation wraps to draw -1.
    live.device_step =
        ctx.initializing_forces ? nullptr : ctx.runtime.device_step;
    live.step = ctx.step;
    live.origin -= ctx.initializing_forces;
    state_->tiles.compute(ctx, force_t(cutoff_) * force_t(cutoff_), &live);
}

} // namespace ATV::cuda
