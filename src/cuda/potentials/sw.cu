#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/sw.cuh"
#include "internal/cluster_tile.cuh"
#include <atomiverse/cuda/device/compat/cub/device/device_scan.cuh>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

namespace ATV::cuda {
namespace {
using namespace potentials::internal;
constexpr int width = md::nlist::kClusterSize, threads = 128;
struct Tiles {
    const int *index, *rows, *cols;
    const pos_t *x, *y, *z;
    const int* species;
    int n, clusters, capacity;
    Box box;
};
struct Legs {
    int* row;
    double *x, *y, *z, *inv, *g, *radial;
    long long capacity;
};
struct Work {
    const SWTable* table;
    long long *count, *offset;
    Legs legs;
    int* error;
    double* partial;
};

// One warp reads a full cluster row. Individual masks encode only a
// single image and may exclude bonded partners, so do not consult them.
template <bool fill>
__global__ void discover(Tiles t, Work w) {
    using warp::shuffle_converged;
    const int s = blockIdx.x * blockDim.x + threadIdx.x, ci = s / width;
    if (ci >= t.clusters)
        return;
    if constexpr (!fill)
        w.count[s] = 0;
    if (t.rows[t.clusters] > t.capacity) {
        atomicOr(w.error, 1);
        return;
    }
    const int i = t.index[s];
    if (i >= t.n
        || (i >= 0 && t.species && t.species[i] != 31 && t.species[i] != 7))
        atomicOr(w.error, 2);
    const bool valid = i >= 0 && i < t.n;
    const int a = valid && t.species && t.species[i] == 7;
    const auto box = t.box.current();
    double bound[3];
    bool unique = true;
    for (int d = 0; d < 3; ++d) {
        const auto* r = box.inv_cell + 3 * d;
        bound[d] = box.periodic[d]
                       ? w.table->cutoff
                             * sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
                       : 0;
        unique &= box.periodic[d] && bound[d] <= .5;
        if (!(bound[d] < INT_MAX / 4)) {
            atomicOr(w.error, 1);
            return;
        }
    }
    long long count = 0;
    for (int p = t.rows[ci]; p < t.rows[ci + 1]; ++p) {
        const int slot = t.cols[p] * width + s % width;
        const int row = t.index[slot];
        const int type =
            row >= 0 && row < t.n && t.species && t.species[row] == 7;
        const double x = t.x[slot], y = t.y[slot], z = t.z[slot];
        for (int l = 0; l < width; ++l) {
            const int j = shuffle_converged(row, l),
                      b = shuffle_converged(type, l);
            double dx = shuffle_converged(x, l) - t.x[s],
                   dy = shuffle_converged(y, l) - t.y[s],
                   dz = shuffle_converged(z, l) - t.z[s];
            if (!valid || j < 0 || j >= t.n)
                continue;
            const auto& pair = w.table->pair[a][b];
            auto accept = [&](double u, double v, double zleg) {
                const double rr = u * u + v * v + zleg * zleg;
                if (!(rr > 0)) {
                    atomicOr(w.error, 4);
                    return;
                }
                if (rr >= pair.cutoff_sq)
                    return;
                const double r = sqrt(rr);
                if (r >= pair.cutoff)
                    return;
                if constexpr (fill) {
                    const auto q = w.offset[s] + count;
                    const auto& legs = w.legs;
                    if (count >= w.count[s] || q >= legs.capacity) {
                        atomicOr(w.error, 1);
                        return;
                    }
                    const double h = 1 / (r - pair.cutoff);
                    legs.row[q] = j;
                    legs.x[q] = u;
                    legs.y[q] = v;
                    legs.z[q] = zleg;
                    legs.inv[q] = 1 / r;
                    legs.g[q] = exp(pair.gamma_sigma * h);
                    legs.radial[q] = pair.gamma_sigma * h * h / r;
                }
                ++count;
            };
            if (unique) {
                if (i == j)
                    continue;
                box.min_image(dx, dy, dz);
                accept(dx, dy, dz);
                continue;
            }
            // A Cartesian ball projects to an interval on each reciprocal
            // axis. Enumerate its enclosing integer box, then test exactly.
            int lo[3] = {}, hi[3] = {};
            bool safe = true;
            for (int d = 0; d < 3; ++d) {
                if (!box.periodic[d])
                    continue;
                const auto* r = box.inv_cell + 3 * d;
                const double f = -(dx * r[0] + dy * r[1] + dz * r[2]);
                if (!(fabs(f) < INT_MAX / 2)) {
                    safe = false;
                    break;
                }
                lo[d] = int(ceil(f - bound[d]));
                hi[d] = int(floor(f + bound[d]));
            }
            if (!safe) {
                atomicOr(w.error, 4);
                continue;
            }
            const auto* h = box.cell;
            for (int m = lo[0]; m <= hi[0]; ++m)
                for (int n = lo[1]; n <= hi[1]; ++n)
                    for (int k = lo[2]; k <= hi[2]; ++k) {
                        if (i == j && !m && !n && !k)
                            continue;
                        accept(dx + h[0] * m + h[1] * n + h[2] * k,
                               dy + h[3] * m + h[4] * n + h[5] * k,
                               dz + h[6] * m + h[7] * n + h[8] * k);
                    }
        }
    }
    if constexpr (!fill)
        w.count[s] = count;
    else if (count != w.count[s])
        atomicOr(w.error, 1);
}

__device__ void deposit(Frame::Atoms atoms, ForceFault* fault, int row,
                        double3 f) {
    add_force(atoms.fx, row, f.x, fault);
    add_force(atoms.fy, row, f.y, fault);
    add_force(atoms.fz, row, f.z, fault);
}

// One subgroup per vertex. A lane holds one leg's running force while
// streaming the upper triangle. Keep image moments until after the tally.
__global__ void interact(Tiles t, Work w, Frame::Atoms atoms, ForceFault* fault,
                         bool angles, bool forces) {
    const int s = (blockIdx.x * blockDim.x + threadIdx.x) / width;
    double e = 0, v[6] = {};
    const auto legs = w.legs;
    if (s < t.clusters * width && !*w.error && t.index[s] >= 0) {
        const int i = t.index[s], a = t.species && t.species[i] == 7;
        const auto end = w.offset[s] + w.count[s];
        double3 center{};
        auto moment = [&](long long q, double3 f) {
            v[0] += legs.x[q] * f.x;
            v[1] += legs.y[q] * f.y;
            v[2] += legs.z[q] * f.z;
            v[3] += legs.x[q] * f.y;
            v[4] += legs.x[q] * f.z;
            v[5] += legs.y[q] * f.z;
            center.x -= f.x;
            center.y -= f.y;
            center.z -= f.z;
        };
        for (auto q = w.offset[s] + threadIdx.x % width; q < end; q += width) {
            const int j = legs.row[q], b = t.species && t.species[j] == 7;
            const double x = legs.x[q], y = legs.y[q], z = legs.z[q],
                         inv = legs.inv[q];
            double3 fj{};
            // Each undirected pair has two directed images. Select one
            // orientation by row, then lexicographically for self images.
            if (i < j
                || (i == j
                    && (z > 0 || (z == 0 && (y > 0 || (y == 0 && x > 0)))))) {
                double derivative;
                e += w.table->pair[a][b].two_body(1 / inv, &derivative);
                const double scale = -derivative * inv;
                fj = {x * scale, y * scale, z * scale};
            }
            if (angles)
                for (auto r = q + 1; r < end; ++r) {
                    const int k = legs.row[r],
                              c = t.species && t.species[k] == 7;
                    const auto& angle = w.table->angle[a][b][c];
                    const double u = legs.x[r], y2 = legs.y[r], z2 = legs.z[r],
                                 inv2 = legs.inv[r];
                    const double cosine =
                        (x * u + y * y2 + z * z2) * inv * inv2;
                    const double delta = cosine - angle.cosine,
                                 pref =
                                     angle.lambda_eps * legs.g[q] * legs.g[r];
                    const double energy = pref * delta * delta,
                                 angular = 2 * pref * delta;
                    e += energy;
                    const double cross = angular * inv * inv2;
                    const double left =
                        energy * legs.radial[q] + cosine * angular * inv * inv;
                    const double right = energy * legs.radial[r]
                                         + cosine * angular * inv2 * inv2;
                    fj.x += x * left - u * cross;
                    fj.y += y * left - y2 * cross;
                    fj.z += z * left - z2 * cross;
                    const double3 fk{u * right - x * cross,
                                     y2 * right - y * cross,
                                     z2 * right - z * cross};
                    moment(r, fk);
                    if (forces)
                        deposit(atoms, fault, k, fk);
                }
            moment(q, fj);
            if (forces)
                deposit(atoms, fault, j, fj);
        }
        if (forces) {
            const auto group = warp::subgroup();
            const cooperative_groups::plus<double> sum{};
            center.x = warp::reduce(group, center.x, sum);
            center.y = warp::reduce(group, center.y, sum);
            center.z = warp::reduce(group, center.z, sum);
            if (!group.thread_rank())
                deposit(atoms, fault, i, center);
        }
    }
    internal::tally<true, threads>(e, v, w.partial, gridDim.x, blockIdx.x);
}
} // namespace

struct StillingerWeber::State {
    thrust::device_vector<SWTable> table;
    thrust::device_vector<long long> count, offset;
    thrust::device_vector<int> row, error;
    thrust::device_vector<double> values, partial;
    thrust::device_vector<unsigned char> scan;
    int n;
};

StillingerWeber::StillingerWeber(const cpu::SWPotential&, bool threebody)
    : table_(&sw_si), threebody_(threebody) {}
StillingerWeber::StillingerWeber(std::string_view name, bool threebody)
    : table_(&sw_gan), threebody_(threebody) {
    if (name != "GaN")
        throw std::out_of_range("StillingerWeber: expected 'GaN'");
}
StillingerWeber::~StillingerWeber() = default;
StillingerWeber::StillingerWeber(StillingerWeber&&) noexcept = default;
void StillingerWeber::destroy(const DestroyContext&) { state_.reset(); }

void StillingerWeber::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    const auto* list = ctx.runtime.md.pair_list;
    if (!list || f.row_counts || f.n_local() != f.n_atoms())
        throw std::invalid_argument(
            "StillingerWeber: install a single-device cluster list");
    if (table_ == &sw_gan && !f.atoms.atomic_number)
        throw std::invalid_argument(
            "StillingerWeber: set kAtom_atomic_number to 31 or 7");
    state_ = std::make_unique<State>();
    auto& s = *state_;
    s.n = f.n_local();
    if (!s.n)
        return;
    const int slots = grid_size(s.n, width) * width;
    s.table.assign(table_, table_ + 1);
    s.count.resize(slots);
    s.offset.resize(slots);
    s.error.resize(1);
    s.partial.resize(7ull * grid_size(slots, threads / width));
    // Pool across centers. Allow for inhomogeneity in the measured density
    // and for dense short rows in a nearly empty box. Overflow is a fault.
    const double cut = neighbor_cutoff();
    const double estimate = 2 * (4 * M_PI / 3) * cut * cut * cut * s.n
                            / ctx.runtime.host_box.volume();
    const long long candidates =
        1LL * width * width * list->cluster_pair_capacity;
    const double reserve =
        std::max(estimate * s.n, double(std::min(candidates, 64LL * slots)));
    if (!(reserve >= 0
          && reserve < static_cast<double>(SIZE_MAX / sizeof(double) / 6)))
        throw std::overflow_error("StillingerWeber: invalid leg reserve");
    const auto capacity = std::max<size_t>(slots, ceil(reserve));
    s.row.resize(capacity);
    s.values.resize(6 * capacity);
    size_t bytes = 0;
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, bytes, s.count.data().get(), s.offset.data().get(), slots,
        static_cast<cudaStream_t>(ctx.runtime.stream)));
    s.scan.resize(bytes);
}
void StillingerWeber::launch(const LaunchContext& ctx) {
    auto& s = *state_;
    const auto& f = ctx.frame;
    const auto* p = ctx.runtime.md.pair_list;
    if (s.n != f.n_local())
        throw std::runtime_error("StillingerWeber: rebuild after resizing");
    if (!s.n)
        return;
    const int slots = s.count.size();
    if (!p || !p->cl_row_ptr || p->num_clusters != slots / width)
        throw std::runtime_error("StillingerWeber: rebuild the cluster list");
    Tiles t{p->cl_orig_index,
            p->cl_row_ptr,
            p->cl_col_idx,
            p->cl_x,
            p->cl_y,
            p->cl_z,
            table_ == &sw_gan ? f.atoms.atomic_number : nullptr,
            s.n,
            p->num_clusters,
            p->cluster_pair_capacity,
            ctx.runtime.host_box};
    const long long cap = s.row.size();
    double* v = s.values.data().get();
    Work w{s.table.data().get(),
           s.count.data().get(),
           s.offset.data().get(),
           {s.row.data().get(), v, v + cap, v + 2 * cap, v + 3 * cap,
            v + 4 * cap, v + 5 * cap, cap},
           s.error.data().get(),
           s.partial.data().get()};
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int blocks = grid_size(slots, threads);
    discover<false><<<blocks, threads, 0, stream>>>(t, w);
    size_t bytes = s.scan.size();
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        s.scan.data().get(), bytes, w.count, w.offset, slots, stream));
    discover<true><<<blocks, threads, 0, stream>>>(t, w);
    const int centers = grid_size(slots, threads / width);
    interact<<<centers, threads, 0, stream>>>(t, w, f.atoms, f.force_fault,
                                              threebody_, ctx.forces_requested);
    // CSR starts at zero. SW has no packed tiles, only vertex partials.
    if (ctx.energy_requested || ctx.stress_requested)
        internal::reduce_partials<true, true, false>
            <<<grid_size(centers), kDefaultBlock, 0, stream>>>(
                w.partial, t.rows, 0, centers, centers,
                energy_term(f.scalars, EnergyKind::Pair, ctx.energy_requested),
                ctx.stress_requested ? &f.scalars->stress[0] : nullptr,
                nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
}
void StillingerWeber::on_retrieve(const BuildContext&) {
    if (!state_->n)
        return;
    const int error = state_->error[0];
    if (error & 1)
        throw std::overflow_error(
            "StillingerWeber: cluster or image reserve exceeded");
    if (error & 2)
        throw std::invalid_argument("StillingerWeber: check Frame rows and set "
                                    "GaN atomic numbers to 31 or 7");
    if (error & 4)
        throw std::invalid_argument(
            "StillingerWeber: coincident or invalid positions");
}
} // namespace ATV::cuda
