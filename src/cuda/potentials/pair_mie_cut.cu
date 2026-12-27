#include "atomiverse/cuda/potentials/pair_mie_cut.cuh"
#include "internal/cluster_tile.cuh"
#include "internal/shell_weights.cuh"
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/logical.h>

namespace ATV::cuda {
namespace {
using Table = potentials::internal::MieCutTable;
struct ValidType {
    std::size_t width;
    __host__ __device__ bool operator()(int type) const {
        return static_cast<std::size_t>(type) < width;
    }
};

struct MieTerm {
    const Table::Entry* entries;
    std::size_t width;
    const int* types;
    internal::ShellWeights weights;
    bool lj;
    struct Param {
        int type, row;
    };
    __device__ Param param(int row) const {
        return {width ? types[row] : 0, row};
    }
    __device__ static Param shfl(Param p, int lane) {
        return {warp::shuffle_converged(p.type, lane),
                warp::shuffle_converged(p.row, lane)};
    }
    __device__ bool singular_at_zero(Param i, Param j) const {
        return entries[i.type * width + j.type].interacting
               && weights.scale(i.row, j.row) != 0;
    }
    __device__ tile::Contribution pair(force_t r2, Param i, Param j) const {
        const auto& e = entries[i.type * width + j.type];
        if (r2 >= e.rc2 || !e.interacting)
            return {};
        const double w = weights.scale(i.row, j.row);
        if (w == 0)
            return {};
        if (e.separated) {
            const double q = 1.0 / r2;
            const double x = lj ? 0.0 : log2(q) * 0.5;
            const double s = lj ? q * q * q : exp2(e.m * x);
            const double r = lj ? s * s : exp2(e.n * x);
            const double attr = e.b * s, energy = e.a * r - attr;
            if (s >= DBL_MIN && s <= DBL_MAX && r >= DBL_MIN && r <= DBL_MAX
                && fabs(energy) >= 0.001 * attr)
                return {force_t(w * (e.na * r - e.mb * s) * q),
                        force_t(w * (energy - e.offset))};
        }
        const auto c = e.radial(sqrt(double(r2)), w);
        return {force_t(c.fpair), force_t(c.energy)};
    }
};
} // namespace

struct PairMieCut::State {
    Table table;
    thrust::device_vector<Table::Entry> entries;
    internal::ClusterTileEngine<MieTerm> tiles;
    explicit State(const Table& t) : table(t) {}
};

PairMieCut::PairMieCut(double epsilon, double sigma, double n, double m,
                       double cutoff, bool shift, std::array<double, 3> special)
    : PairMieCut(Table(epsilon, sigma, n, m, cutoff, shift, special)) {}
PairMieCut::PairMieCut(
    const std::map<std::pair<int, int>, std::vector<double>>& coeffs,
    double cutoff, const std::string& mix, bool shift,
    std::array<double, 3> special)
    : PairMieCut(Table(coeffs, cutoff, mix, shift, special)) {}
PairMieCut::PairMieCut(const Table& table)
    : state_(std::make_unique<State>(table)) {}
PairMieCut::~PairMieCut() = default;
PairMieCut::PairMieCut(PairMieCut&&) noexcept = default;
PairMieCut& PairMieCut::operator=(PairMieCut&&) noexcept = default;

double PairMieCut::pair_cutoff() const { return state_->table.max_cutoff; }

void PairMieCut::build(const BuildContext& ctx) {
    const auto& t = state_->table;
    const auto* types = ctx.frame.atoms.type;
    const int n = ctx.frame.n_atoms();
    if (t.width && n
        && (!types
            || !thrust::all_of(thrust::device, types, types + n,
                               ValidType{t.width})))
        throw std::invalid_argument(
            "mie/cut requires atoms.type_id covered by the coefficient table");
    state_->entries = t.entries;
    const auto& w = t.weights;
    state_->tiles.build(ctx,
                        {thrust::raw_pointer_cast(state_->entries.data()),
                         t.width,
                         types,
                         {ctx.frame, w[0], w[1], w[2]},
                         t.lj},
                        0);
}
void PairMieCut::destroy(const DestroyContext&) {
    state_->tiles.destroy();
    thrust::device_vector<Table::Entry>().swap(state_->entries);
}
void PairMieCut::launch(const LaunchContext& ctx) {
    const auto cutoff = force_t(pair_cutoff());
    state_->tiles.compute(ctx, cutoff * cutoff);
}
} // namespace ATV::cuda
