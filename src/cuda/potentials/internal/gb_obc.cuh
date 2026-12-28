#pragma once
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/frame/internal/open_positions.cuh"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include "cluster_tile.cuh"
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

namespace ATV::cuda::internal {
namespace obc {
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
    double *born, *chain, *radii, *channels;
    double3* direct;
    int* error;
    pos_t* open; ///< x | y | z of a solute in open space, null when periodic.
};
struct Tiles {
    const int *index, *rows, *cols;
    const pos_t *x, *y, *z;
    int n, clusters, capacity;
    double cutoff;
    bool periodic;
    Box box;
};

static __global__ void gather(Tiles t, Work w, Frame::Atoms atoms,
                              const ObcType* types, int count) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= t.clusters * width)
        return;
    if (s < 2)
        w.channels[s] = 0;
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
    if (w.open) {
        const auto r =
            i >= 0 ? cuda::internal::open_position(atoms, t.box.current(), i)
                   : double3{};
        const int padded = t.clusters * width;
        w.open[s] = pos_t(r.x);
        w.open[padded + s] = pos_t(r.y);
        w.open[2 * padded + s] = pos_t(r.z);
    }
    if (s == 0 && t.periodic) {
        const auto box = t.box.current();
        for (int d = 0; d < 3; ++d) {
            const auto* a = box.inv_cell + 3 * d;
            const double height =
                1 / sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
            if (!(height >= 2 * t.cutoff))
                atomicOr(w.error, 2);
        }
    }
}

// One warp per owner cluster. Padding lanes still broadcast their J slots.
// GB includes bonded neighbors, so only geometry and identity filter the CSR.
template <Pass pass, bool obc1>
__global__ void walk(Tiles t, Work w, double k, Frame::Atoms atoms,
                     ForceFault* fault, bool forces, EnergyTerm energy,
                     double* stress) {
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
                const double rc2 = t.cutoff * t.cutoff;
                if (t.cutoff && (obc1 ? r2 >= rc2 : r2 > rc2))
                    continue;
                if constexpr (pass == Pass::Screen) {
                    sum += obc_screen<false, obc1>(a.offset, scaled, sqrt(r2));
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
                            (H * obc_screen<true, obc1>(a.offset, scaled, r)
                             + other
                                   * obc_screen<true, obc1>(offset, a.scaled,
                                                            r))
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
                const auto r = obc_radius<obc1>(a.radius, a.offset, sum);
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

    if constexpr (pass != Pass::Screen) {
        // tally writes only in thread zero. Use its optional eighth plane
        // for ACE alongside polar energy and the six virial components.
        constexpr bool polar = pass == Pass::Polar;
        acc_t out[8];
        tally<true, threads, polar>(e, v, out, 1, 0, ace);
        if (!threadIdx.x) {
            if constexpr (polar) {
                atomicAdd(w.channels, out[0]);
                atomicAdd(w.channels + 1, out[7]);
            } else if (!blockIdx.x && energy) {
                // The preceding polar kernel completed both channel sums.
                energy.add(w.channels[0] + w.channels[1]);
            }
            if (stress)
                for (int d = 0; d < 6; ++d)
                    atomicAdd(stress + d, out[d + 1]);
        }
    }
}
} // namespace obc

struct ObcState {
    thrust::device_vector<potentials::internal::ObcType> types;
    thrust::device_vector<obc::Slot> slots;
    thrust::device_vector<double> born, chain, radii, channels;
    thrust::device_vector<double3> direct;
    thrust::device_vector<pos_t> open;
    thrust::device_vector<int> error;
    double k;

    template <bool obc1>
    void build(auto& self, const BuildContext& ctx) {
        using namespace obc;
        constexpr auto name = obc1 ? "GbObc1" : "GbObc2";
        const auto& f = ctx.frame;
        if (!f.atoms.type || !f.atoms.charge)
            throw std::invalid_argument(
                std::string(name) + ": supply atoms.type and atoms.charge");
        if (f.row_counts || f.n_local() != f.n_atoms())
            throw std::invalid_argument(std::string(name)
                                        + ": use a single device");
        if (self.model_.cutoff && !ctx.runtime.md.pair_list)
            throw std::invalid_argument(std::string(name)
                                        + ": install a cluster neighbor list");

        if (const auto* list = ctx.runtime.md.pair_list; self.model_.cutoff) {
            if (!(list->cutoff >= self.model_.cutoff))
                throw std::invalid_argument(std::string(name)
                                            + ": neighbor cutoff must cover "
                                              "the interaction without skin");
            if (!obc1 && !(list->cutoff + list->skin > self.model_.cutoff))
                throw std::invalid_argument("OBC-II requires positive skin or "
                                            "a larger neighbor cutoff");
        }
        types = self.model_.types(ctx.runtime.units, name);
        k = ctx.runtime.units.coulomb_constant()
            * self.model_.dielectric_difference;
        const int n = f.n_local(), padded = ((n + width - 1) / width) * width;
        slots.resize(padded);
        born.resize(padded);
        chain.resize(padded);
        direct.resize(padded);
        if (self.model_.mode != ObcModel::Mode::CutoffPeriodic)
            open.resize(3 * padded);
        radii.resize(n);

        channels.resize(2);
        error.resize(1);
        self.tags_.resize(n);
        self.born_.resize(n);
    }

    template <bool obc1>
    void launch(auto& self, const LaunchContext& ctx) {
        using namespace obc;
        constexpr auto name = obc1 ? "GbObc1" : "GbObc2";

        auto& f = ctx.frame;
        const int n = f.n_local();
        if (n != int(self.born_.size()))
            throw std::runtime_error(std::string(name)
                                     + ": rebuild after changing atom count");
        if (!n)
            return;
        const auto* p = self.model_.cutoff ? ctx.runtime.md.pair_list : nullptr;
        const int clusters = (n + width - 1) / width;
        if (self.model_.cutoff
            && (!p || !p->cl_row_ptr || p->num_clusters != clusters))
            throw std::runtime_error(std::string(name)
                                     + ": rebuild the cluster list");
        // Without periodic images the solute stands in open space.
        const bool periodic =
            self.model_.mode == ObcModel::Mode::CutoffPeriodic;
        pos_t* whole = periodic ? nullptr : open.data().get();
        const int padded = clusters * width;
        Tiles tiles{p ? p->cl_orig_index : nullptr,
                    p ? p->cl_row_ptr : nullptr,
                    p ? p->cl_col_idx : nullptr,
                    periodic ? p->cl_x : whole,
                    periodic ? p->cl_y : whole + padded,
                    periodic ? p->cl_z : whole + 2 * padded,
                    n,
                    clusters,
                    p ? p->cluster_pair_capacity : 0,
                    self.model_.cutoff,
                    periodic,
                    ctx.runtime.host_box};
        Work w{slots.data().get(),    born.data().get(),
               chain.data().get(),    radii.data().get(),
               channels.data().get(), direct.data().get(),
               error.data().get(),    whole};
        const int blocks = (n + threads - 1) / threads;
        const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        gather<<<blocks, threads, 0, stream>>>(
            tiles, w, f.atoms, types.data().get(), types.size());

        auto energy =
            energy_term(f.scalars, EnergyKind::Pair, ctx.energy_requested);
        auto* stress = ctx.stress_requested ? &f.scalars->stress[0] : nullptr;
        walk<Pass::Screen, obc1><<<blocks, threads, 0, stream>>>(
            tiles, w, k, f.atoms, f.force_fault, false, energy, stress);
        walk<Pass::Polar, obc1><<<blocks, threads, 0, stream>>>(
            tiles, w, k, f.atoms, f.force_fault, false, energy, stress);
        walk<Pass::Chain, obc1><<<blocks, threads, 0, stream>>>(
            tiles, w, k, f.atoms, f.force_fault, ctx.forces_requested, energy,
            stress);

        ATV_CUDA_CHECK(cudaGetLastError());
    }
    void retrieve(auto& self, const char* name, const BuildContext& ctx) {

        int flags = error[0];
        if (flags & 1)
            throw std::invalid_argument(
                std::string(name)
                + ": supply covered types and finite charges");
        if (flags & 2)
            throw std::invalid_argument(
                std::string(name)
                + ": periodic cell width must cover twice the cutoff");
        if (flags & 4)
            throw std::invalid_argument(std::string(name)
                                        + ": supply distinct finite positions");
        self.polar_ = channels[0];
        self.ace_ = channels[1];
        if (self.born_.empty())
            return;
        ATV_CUDA_CHECK(cudaMemcpy(self.born_.data(), radii.data().get(),
                                  self.born_.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        std::vector<std::int64_t> tags(self.tags_.size());
        ATV_CUDA_CHECK(cudaMemcpy(tags.data(), ctx.frame.atoms.tag,
                                  tags.size() * sizeof(std::int64_t),
                                  cudaMemcpyDeviceToHost));
        std::copy(tags.begin(), tags.end(), self.tags_.begin());
    }
};
} // namespace ATV::cuda::internal
