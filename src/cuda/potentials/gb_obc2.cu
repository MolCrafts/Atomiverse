#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/gb_obc2.cuh"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include "internal/cluster_tile.cuh"
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

namespace ATV::cuda {
namespace {
using namespace potentials::internal;
constexpr int width = md::nlist::kClusterSize;
constexpr int threads = 128;
enum class Pass { Screen, Polar, Chain };
struct Slot {
    int row;
    ObcType type;
    double q;
};
struct Work {
    Slot* slots;
    double *born, *chain, *radii, *partials;
    double3* direct;
    int* error;
};
struct Tiles {
    const int *index, *rows, *cols;
    const pos_t *x, *y, *z;
    int n, clusters, capacity;
    double cutoff;
    bool periodic;
    Box box;
};

__global__ void gather(Tiles t, Work w, Frame::Atoms atoms,
                       const ObcType* types, int count) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= t.clusters * width)
        return;
    int i = t.index ? t.index[s] : (s < t.n ? s : -1);
    Slot slot{-1, {}, 0};
    if (i >= 0) {
        int type = atoms.type[i];
        if (type < 0 || type >= count || !isfinite(atoms.charge[i]))
            atomicOr(w.error, 1);
        else
            slot = {i, types[type], atoms.charge[i]};
    }
    w.slots[s] = slot;
    if (s == 0 && t.periodic) {
        const auto box = t.box.current();
        for (int d = 0; d < 3; ++d) {
            const auto* a = box.inv_cell + 3 * d;
            if (!(4 * t.cutoff * t.cutoff
                      * (a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
                  <= 1))
                atomicOr(w.error, 2);
        }
    }
}

// One warp per owner cluster. Padding lanes still broadcast their J slots.
// GB includes bonded neighbors, so only geometry and identity filter the CSR.
template <Pass pass>
__global__ void walk(Tiles t, Work w, double k, Frame::Atoms atoms,
                     ForceFault* fault, bool forces) {
    using warp::shuffle_converged;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int ci = s / width, lane = s % width;
    const auto box = t.box.current();
    double e = 0, ace = 0, v[6] = {};
    // An overflowing rebuild reports a capacity fault and skips filling columns.
    if (ci < t.clusters && (!t.rows || t.rows[t.clusters] <= t.capacity)) {
        const Slot i = w.slots[s];
        const auto a = i.type;
        const double x = i.row >= 0 ? t.x[s] : 0, y = i.row >= 0 ? t.y[s] : 0,
                     z = i.row >= 0 ? t.z[s] : 0;
        const double B = pass == Pass::Polar ? w.born[s] : 0;
        const double H = pass == Pass::Chain ? w.chain[s] : 0;
        double sum = 0;
        double3 f = {};
        const int begin = t.rows ? t.rows[ci] : 0,
                  end = t.rows ? t.rows[ci + 1] : t.clusters;
        for (int entry = begin; entry < end; ++entry) {
            const int j = (t.cols ? t.cols[entry] : entry) * width + lane;
            const Slot b = w.slots[j];
            const double bx = b.row >= 0 ? t.x[j] : 0,
                         by = b.row >= 0 ? t.y[j] : 0,
                         bz = b.row >= 0 ? t.z[j] : 0;
            const double value = pass == Pass::Polar
                                     ? w.born[j]
                                     : (pass == Pass::Chain ? w.chain[j] : 0);
            for (int l = 0; l < width; ++l) {
                const int row = shuffle_converged(b.row, l);
                double dx = x - shuffle_converged(bx, l),
                       dy = y - shuffle_converged(by, l),
                       dz = z - shuffle_converged(bz, l);
                const double offset = shuffle_converged(b.type.offset, l),
                             scaled = shuffle_converged(b.type.scaled, l);
                const double q = shuffle_converged(b.q, l),
                             other = shuffle_converged(value, l);
                if (i.row < 0 || row < 0 || i.row == row)
                    continue;
                if (t.periodic)
                    box.min_image(dx, dy, dz);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (!(r2 > 0)) {
                    if constexpr (pass == Pass::Screen)
                        atomicOr(w.error, 4);
                    continue;
                }
                if (t.cutoff && r2 > t.cutoff * t.cutoff)
                    continue;
                if constexpr (pass == Pass::Screen) {
                    sum += obc_screen<false>(a.offset, scaled, sqrt(r2));
                } else {
                    double factor;
                    if constexpr (pass == Pass::Polar) {
                        const auto p = obc_pair(r2, B * other, k * i.q * q,
                                                t.cutoff ? 1 / t.cutoff : 0);
                        sum += other * p.d_product;
                        e += 0.5 * p.energy;
                        factor = p.force;
                    } else {
                        const double r = sqrt(r2);
                        factor =
                            (H * obc_screen<true>(a.offset, scaled, r)
                             + other * obc_screen<true>(offset, a.scaled, r))
                            / r;
                    }
                    f.x += factor * dx;
                    f.y += factor * dy;
                    f.z += factor * dz;
                    const double half = 0.5 * factor;
                    v[0] += half * dx * dx;
                    v[1] += half * dy * dy;
                    v[2] += half * dz * dz;
                    v[3] += half * dx * dy;
                    v[4] += half * dx * dz;
                    v[5] += half * dy * dz;
                }
            }
        }
        if (i.row >= 0) {
            if constexpr (pass == Pass::Screen) {
                const auto r = obc_radius(a.radius, a.offset, sum);
                w.radii[i.row] = w.born[s] = r.radius;
                w.chain[s] = r.chain;
            } else if constexpr (pass == Pass::Polar) {
                const double self = 0.5 * k * i.q * i.q / B;
                ace = obc_ace(a.area_energy, a.radius / B);
                e += self;
                w.chain[s] *= sum - (self + 6 * ace) / B;
                w.direct[s] = f;
            } else if (forces) {
                const auto d = w.direct[s];
                add_force_owned(atoms.fx, i.row, d.x + f.x, fault);
                add_force_owned(atoms.fy, i.row, d.y + f.y, fault);
                add_force_owned(atoms.fz, i.row, d.z + f.z, fault);
            }
        }
    }
    // Plane seven carries the independent ACE channel.
    if constexpr (pass != Pass::Screen)
        internal::tally<true, threads, true>(
            e, v, w.partials, 2 * gridDim.x,
            blockIdx.x + (pass == Pass::Chain ? gridDim.x : 0), ace);
}

__global__ void finish(const double* partial, int stride, EnergyTerm energy,
                       double* stress, double* channels) {
    using Values = ::cuda::std::array<double, 8>;
    using Reduce = cub::BlockReduce<Values, threads>;
    __shared__ typename Reduce::TempStorage temp;
    Values values{};
    for (int i = threadIdx.x; i < stride; i += threads)
        for (int d = 0; d < 8; ++d)
            values[d] += partial[d * stride + i];
    const auto out = Reduce(temp).Reduce(values, SumComponents<double, 8>{});
    if (!threadIdx.x) {
        channels[0] = out[0];
        channels[1] = out[7];
        if (energy)
            energy.add(out[0] + out[7]);
        if (stress)
            for (int d = 0; d < 6; ++d)
                atomicAdd(stress + d, out[d + 1]);
    }
}
} // namespace

struct GbObc2::State {
    thrust::device_vector<ObcType> types;
    thrust::device_vector<Slot> slots;
    thrust::device_vector<double> born, chain, radii, partials, channels;
    thrust::device_vector<double3> direct;
    thrust::device_vector<int> error;
    double k;
};

GbObc2::GbObc2(std::vector<double> radii, std::vector<double> scales, Mode mode,
               double cutoff, double solute, double solvent, double gamma)
    : radii_(std::move(radii)), scales_(std::move(scales)), mode_(mode),
      cutoff_(cutoff),
      dielectric_difference_(obc_dielectric(radii_, scales_,
                                            mode == Mode::NoCutoff, cutoff,
                                            solute, solvent, gamma)),
      gamma_(gamma) {}
GbObc2::~GbObc2() = default;
GbObc2::GbObc2(GbObc2&&) noexcept = default;
void GbObc2::destroy(const DestroyContext&) { state_.reset(); }

void GbObc2::build(const BuildContext& ctx) {
    const auto& f = ctx.frame;
    if (!f.atoms.type || !f.atoms.charge)
        throw std::invalid_argument(
            "GbObc2: supply atoms.type and atoms.charge");
    if (f.row_counts || f.n_local() != f.n_atoms())
        throw std::invalid_argument("GbObc2: use a single device");
    if (cutoff_ && !ctx.runtime.md.pair_list)
        throw std::invalid_argument("GbObc2: install a cluster neighbor list");
    state_ = std::make_unique<State>();
    auto& s = *state_;
    s.types = obc_types(ctx.runtime.units, radii_, scales_, gamma_);
    s.k = ctx.runtime.units.coulomb_constant() * dielectric_difference_;
    const int n = f.n_local(), slots = ((n + width - 1) / width) * width;
    s.slots.resize(slots);
    s.born.resize(slots);
    s.chain.resize(slots);
    s.direct.resize(slots);
    s.radii.resize(n);
    s.partials.resize(16 * ((slots + threads - 1) / threads));
    s.channels.resize(2);
    s.error.resize(1);
    tags_.resize(n);
    born_.resize(n);
}

void GbObc2::launch(const LaunchContext& ctx) {
    auto& s = *state_;
    auto& f = ctx.frame;
    const int n = f.n_local();
    if (n != int(born_.size()))
        throw std::runtime_error("GbObc2: rebuild after changing atom count");
    if (!n)
        return;
    const auto* p = cutoff_ ? ctx.runtime.md.pair_list : nullptr;
    const int clusters = (n + width - 1) / width;
    if (cutoff_ && (!p || !p->cl_row_ptr || p->num_clusters != clusters))
        throw std::runtime_error("GbObc2: rebuild the cluster list");
    Tiles tiles{p ? p->cl_orig_index : nullptr,
                p ? p->cl_row_ptr : nullptr,
                p ? p->cl_col_idx : nullptr,
                p ? p->cl_x : f.atoms.x,
                p ? p->cl_y : f.atoms.y,
                p ? p->cl_z : f.atoms.z,
                n,
                clusters,
                p ? p->cluster_pair_capacity : 0,
                cutoff_,
                mode_ == Mode::CutoffPeriodic,
                ctx.runtime.host_box};
    Work w{s.slots.data().get(), s.born.data().get(),     s.chain.data().get(),
           s.radii.data().get(), s.partials.data().get(), s.direct.data().get(),
           s.error.data().get()};
    const int blocks = (n + threads - 1) / threads;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    gather<<<blocks, threads, 0, stream>>>(
        tiles, w, f.atoms, s.types.data().get(), s.types.size());
    walk<Pass::Screen><<<blocks, threads, 0, stream>>>(tiles, w, s.k, f.atoms,
                                                       f.force_fault, false);
    walk<Pass::Polar><<<blocks, threads, 0, stream>>>(tiles, w, s.k, f.atoms,
                                                      f.force_fault, false);
    walk<Pass::Chain><<<blocks, threads, 0, stream>>>(
        tiles, w, s.k, f.atoms, f.force_fault, ctx.forces_requested);
    finish<<<1, threads, 0, stream>>>(
        w.partials, 2 * blocks,
        energy_term(f.scalars, EnergyKind::Pair, ctx.energy_requested),
        ctx.stress_requested ? &f.scalars->stress[0] : nullptr,
        s.channels.data().get());
    ATV_CUDA_CHECK(cudaGetLastError());
}

void GbObc2::on_retrieve(const BuildContext& ctx) {
    auto& s = *state_;
    int error = s.error[0];
    if (error & 1)
        throw std::invalid_argument(
            "GbObc2: supply covered types and finite charges");
    if (error & 2)
        throw std::invalid_argument(
            "GbObc2: periodic cell width must cover twice the cutoff");
    if (error & 4)
        throw std::invalid_argument("GbObc2: supply distinct finite positions");
    polar_ = s.channels[0];
    ace_ = s.channels[1];
    if (born_.empty())
        return;
    ATV_CUDA_CHECK(cudaMemcpy(born_.data(), s.radii.data().get(),
                              born_.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
    std::vector<std::int64_t> tags(tags_.size());
    ATV_CUDA_CHECK(cudaMemcpy(tags.data(), ctx.frame.atoms.tag,
                              tags.size() * sizeof(std::int64_t),
                              cudaMemcpyDeviceToHost));
    std::copy(tags.begin(), tags.end(), tags_.begin());
}
} // namespace ATV::cuda
