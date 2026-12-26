#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/energy_term.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pim_induced_dipole.cuh"
#include "atomiverse/potentials/internal/pim.h"
#include "nlist_data.cuh"
#ifdef ATV_GPU_HIP
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

namespace ATV::cuda {
namespace {
constexpr int width = md::nlist::kClusterSize;
constexpr int threads = 128;
enum class Pass { Permanent, Update, Force };
enum class Failure { None, Nonfinite, Exhausted };
struct Status {
    int active, accepted, iterations;
    bool consumed;
    Failure error;
    double energy, maximum, virial[6];
};
struct Tiles {
    const int *index, *rows, *cols;
    const pos_t *x, *y, *z;
    int clusters, capacity;
    double rc2, a3, b, k;
    Box box;
};
struct Work {
    double *alpha, *root, *charge;
    double *field[3], *mu[2][3];
    double* result;
    TagInt* tags;
    Status* status;
};

__global__ void reset_status(Status* status) {
    if (status->error == Failure::None) {
        status->active = 0;
        status->iterations = 0;
        status->accepted = 1;
        status->energy = status->maximum = 0;
        for (double& v : status->virial)
            v = 0;
    }
}
__global__ void gather(Tiles t, Work w, Frame::Atoms atoms, const double* types,
                       std::size_t count, const double* seed) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= t.clusters * width || w.status->error != Failure::None)
        return;
    const int i = t.index[s];
    const int type = i >= 0 ? atoms.type[i] : -1;
    const auto site = potentials::internal::pim_site(type, types, count);
    w.alpha[s] = site.alpha;
    w.root[s] = site.inv_root;
    w.charge[s] = i >= 0 ? atoms.charge[i] : 0;
    if (site.alpha > 0)
        atomicExch(&w.status->active, 1);
    for (int c = 0; c < 3; ++c) {
        w.mu[0][c][s] =
            seed && !w.status->consumed && i >= 0 ? seed[3 * i + c] : 0;
        w.mu[1][c][s] = 0;
    }
}

// One lane owns the complete directed sum. Like GbObc2, broadcast even
// from padding lanes, and ignore special-bond masks on this field walk.
template <Pass pass>
__device__ double walk(Tiles t, Work w, int old, int s, Frame::Atoms atoms,
                       ForceFault* fault, bool forces) {
    using warp::shuffle_converged;
    const int ci = s / width, lane = s % width;
    const int source = pass == Pass::Force ? w.status->accepted : old;
    const auto box = t.box.current();
    double e = 0, v[6] = {}, delta = 0;
    if (ci < t.clusters && t.rows[t.clusters] <= t.capacity) {
        const int i = t.index[s];
        const double ai = w.alpha[s], qi = w.charge[s];
        const double x = i >= 0 ? t.x[s] : 0, y = i >= 0 ? t.y[s] : 0,
                     z = i >= 0 ? t.z[s] : 0;
        double mi[3], sum[3] = {};
        for (int c = 0; c < 3; ++c)
            mi[c] = pass == Pass::Permanent ? 0 : w.mu[source][c][s];
        for (int entry = t.rows[ci]; entry < t.rows[ci + 1]; ++entry) {
            const int j = t.cols[entry] * width + lane;
            const int jr = t.index[j];
            const double bx = jr >= 0 ? t.x[j] : 0, by = jr >= 0 ? t.y[j] : 0,
                         bz = jr >= 0 ? t.z[j] : 0;
            // Only induced fields can skip nonpolarizable sources. Vote
            // before broadcasting so all lanes still join every shuffle.
            auto sources = warp::kFullSubgroup;
            if constexpr (pass == Pass::Update)
                sources = warp::ballot(w.root[j] != 0);
            for (int l = 0; l < width; ++l) {
                if (!(sources & warp::lane_bit(l)))
                    continue;
                const int row = shuffle_converged(jr, l);
                double dx = x - shuffle_converged(bx, l),
                       dy = y - shuffle_converged(by, l),
                       dz = z - shuffle_converged(bz, l);
                const double root = shuffle_converged(w.root[j], l),
                             qj = shuffle_converged(w.charge[j], l);
                double mj[3] = {};
                if constexpr (pass != Pass::Permanent)
                    for (int c = 0; c < 3; ++c)
                        mj[c] = shuffle_converged(w.mu[source][c][j], l);
                if (i < 0 || row < 0 || i == row
                    || (ai == 0 && (pass != Pass::Force || root == 0)))
                    continue;
                box.min_image(dx, dy, dz);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (!(r2 > 0) || r2 >= t.rc2)
                    continue;
                const double r = sqrt(r2), r3 = r2 * r, r5 = r3 * r2;
                const auto d = potentials::internal::pim_damping(
                    r, t.a3 * w.root[s] * root, t.b);
                const double q = mj[0] * dx + mj[1] * dy + mj[2] * dz;
                potentials::internal::PimCoefficients coef{};
                if constexpr (pass == Pass::Permanent) {
                    coef.radial = d.l3 * d.f3 / r3 * qj;
                } else if constexpr (pass == Pass::Update) {
                    coef.radial = 3 * d.l5 * d.f5 / r5 * q;
                    coef.cj = -d.l3 * d.f3 / r3;
                } else {
                    const double p = mi[0] * dx + mi[1] * dy + mi[2] * dz;
                    const double dot =
                        mi[0] * mj[0] + mi[1] * mj[1] + mi[2] * mj[2];
                    coef = potentials::internal::pim_force_coefficients(
                        d, r, r2, qi, qj, p, q, dot);
                }
                const double dr[] = {dx, dy, dz};
                double f[3];
                for (int c = 0; c < 3; ++c) {
                    f[c] =
                        coef.radial * dr[c] + coef.ci * mi[c] + coef.cj * mj[c];
                    sum[c] += f[c];
                }
                if constexpr (pass == Pass::Force) {
                    v[0] += dx * f[0];
                    v[1] += dy * f[1];
                    v[2] += dz * f[2];
                    v[3] += dx * f[1];
                    v[4] += dx * f[2];
                    v[5] += dy * f[2];
                }
            }
        }
        if (i >= 0) {
            for (int c = 0; c < 3; ++c) {
                if constexpr (pass == Pass::Permanent)
                    w.field[c][s] = sum[c];
                if constexpr (pass == Pass::Update) {
                    const double next = ai * (w.field[c][s] + sum[c]);
                    w.mu[1 - old][c][s] = next;
                    const double diff = fabs(next - mi[c]);
                    delta = isfinite(diff) ? fmax(delta, diff) : INFINITY;
                }
                if constexpr (pass == Pass::Force) {
                    w.result[3 * i + c] = mi[c];
                    e -= 0.5 * t.k * mi[c] * w.field[c][s];
                }
            }
            if constexpr (pass == Pass::Force) {
                w.tags[i] = atoms.tag[i];
                for (double& value : v)
                    value *= 0.5 * t.k;
                if (forces) {
                    add_force_owned(atoms.fx, i, t.k * sum[0], fault);
                    add_force_owned(atoms.fy, i, t.k * sum[1], fault);
                    add_force_owned(atoms.fz, i, t.k * sum[2], fault);
                }
            }
        }
    }
    if constexpr (pass == Pass::Force) {
        using Values = ::cuda::std::array<double, 7>;
        using Reduce = cub::BlockReduce<Values, threads>;
        __shared__ typename Reduce::TempStorage temp;
        Values values{};
        values[0] = e;
        for (int d = 0; d < 6; ++d)
            values[d + 1] = v[d];
        const auto out =
            Reduce(temp).Reduce(values, SumComponents<double, 7>{});
        if (!threadIdx.x) {
            atomicAdd(&w.status->energy, out[0]);
            for (int d = 0; d < 6; ++d)
                atomicAdd(&w.status->virial[d], out[d + 1]);
        }
    }
    return delta;
}

template <Pass pass>
__global__ void evaluate(Tiles t, Work w, Frame::Atoms atoms, ForceFault* fault,
                         bool forces) {
    if (w.status->error == Failure::None)
        walk<pass>(t, w, 0, blockIdx.x * threads + threadIdx.x, atoms, fault,
                   forces);
}

__global__ void publish(Status* status, EnergyTerm energy, double* stress) {
    if (status->error != Failure::None)
        return;
    status->consumed = true;
    if (energy)
        energy.add(status->energy);
    if (stress)
        for (int d = 0; d < 6; ++d)
            atomicAdd(stress + d, status->virial[d]);
}

// A resident grid owns the Jacobi loop. The first barrier publishes the
// next moments and block maxima, the second publishes the scalar verdict.
__global__ void solve(Tiles t, Work w, int budget, double tol) {
    const auto grid = cooperative_groups::this_grid();
    auto& status = *w.status;
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ typename Reduce::TempStorage temp;
    while (status.active && status.error == Failure::None) {
        double delta = 0;
        for (int base = blockIdx.x * threads; base < t.clusters * width;
             base += gridDim.x * threads)
            delta = fmax(delta, walk<Pass::Update>(t, w, status.iterations % 2,
                                                   base + threadIdx.x, {},
                                                   nullptr, false));
        const double maximum = Reduce(temp).Reduce(delta, ::cuda::maximum<>{});
        if (!threadIdx.x)
            atomic_max_nonneg(&status.maximum, maximum);
        grid.sync();
        if (grid.thread_rank() == 0) {
            ++status.iterations;
            if (!isfinite(status.maximum))
                status.error = Failure::Nonfinite;
            else if (status.maximum < tol) {
                status.accepted = status.iterations % 2;
                status.active = 0;
            } else if (status.iterations == budget)
                status.error = Failure::Exhausted;
            status.maximum = 0;
        }
        grid.sync();
    }
}
} // namespace

struct PimInducedDipole::State {
    thrust::device_vector<double> types, seed, planes, result;
    int resident_blocks;
    thrust::device_vector<TagInt> tags;
    thrust::device_vector<Status> status;
    Work work{};
    double k;
};

PimInducedDipole::PimInducedDipole(double cutoff_,
                                   std::vector<double> alpha_by_type_,
                                   double thole_a_, double pol_tol_,
                                   int pol_max_iter_)
    : cutoff(cutoff_), thole_a(thole_a_), pol_tol(pol_tol_),
      pol_max_iter(pol_max_iter_), alpha_by_type(std::move(alpha_by_type_)) {
    potentials::internal::validate_pim(*this);
}
PimInducedDipole::~PimInducedDipole() = default;
PimInducedDipole::PimInducedDipole(PimInducedDipole&&) noexcept = default;
void PimInducedDipole::destroy(const DestroyContext&) { state_.reset(); }

void PimInducedDipole::build(const BuildContext& ctx) {
    potentials::internal::validate_pim(*this);
    const auto& f = ctx.frame;
    const int n = f.n_local();
    if (f.row_counts || n != f.n_atoms())
        throw std::invalid_argument("PimInducedDipole: use a single device");
    if (n && (!f.atoms.type || !f.atoms.charge || !f.atoms.tag))
        throw std::invalid_argument(
            "PimInducedDipole: supply atoms.type, atoms.charge and atoms.tag");
    if (!ctx.runtime.md.pair_list)
        throw std::invalid_argument(
            "PimInducedDipole: install a cluster neighbor list");
    state_ = std::make_unique<State>();
    auto& s = *state_;
    s.k = ctx.runtime.units.coulomb_constant();
    s.types = alpha_by_type;
    tags_.resize(n);
    moments_.resize(3 * n);
    if (n && mu_guess.size() == moments_.size())
        s.seed = mu_guess;
    mu_guess.clear();
    s.status.resize(1, Status{});
    if (!n)
        return;
    const int slots = ((n + width - 1) / width) * width;
    s.planes.resize(12 * slots);
    s.result.resize(3 * n);
    s.tags.resize(n);
    int device, sms, per_sm;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    ATV_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, solve,
                                                                 threads, 0));
    s.resident_blocks = std::min(grid_size(n, threads), sms * per_sm);
    auto& w = s.work;
    w.alpha = s.planes.data().get();
    w.root = w.alpha + slots;
    w.charge = w.root + slots;
    for (int c = 0; c < 3; ++c) {
        w.field[c] = w.alpha + (3 + c) * slots;
        w.mu[0][c] = w.alpha + (6 + c) * slots;
        w.mu[1][c] = w.alpha + (9 + c) * slots;
    }
    w.result = s.result.data().get();
    w.tags = s.tags.data().get();
    w.status = s.status.data().get();
}

void PimInducedDipole::launch(const LaunchContext& ctx) {
    auto& s = *state_;
    auto& f = ctx.frame;
    const int n = f.n_local();
    if (n != int(tags_.size()))
        throw std::runtime_error(
            "PimInducedDipole: rebuild after changing atom count");
    if (!n)
        return;
    const auto* p = ctx.runtime.md.pair_list;
    const int clusters = (n + width - 1) / width;
    if (!p || !p->cl_row_ptr || p->num_clusters != clusters
        || p->cutoff < cutoff)
        throw std::runtime_error(
            "PimInducedDipole: rebuild the cluster list for the cutoff");
    Tiles t{p->cl_orig_index,
            p->cl_row_ptr,
            p->cl_col_idx,
            p->cl_x,
            p->cl_y,
            p->cl_z,
            clusters,
            p->cluster_pair_capacity,
            cutoff * cutoff,
            thole_a * thole_a * thole_a,
            tt_b,
            s.k,
            ctx.runtime.host_box};
    auto w = s.work;
    const int blocks = (n + threads - 1) / threads;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    reset_status<<<1, 1, 0, stream>>>(w.status);
    gather<<<blocks, threads, 0, stream>>>(t, w, f.atoms, s.types.data().get(),
                                           s.types.size(), s.seed.data().get());
    evaluate<Pass::Permanent>
        <<<blocks, threads, 0, stream>>>(t, w, f.atoms, nullptr, false);
    void* args[] = {&t, &w, &pol_max_iter, &pol_tol};
#ifdef ATV_GPU_HIP
    ATV_CUDA_CHECK(hipLaunchCooperativeKernel(
        reinterpret_cast<const void*>(solve), s.resident_blocks, threads, args,
        0, stream));
#else
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(solve, s.resident_blocks,
                                               threads, args, 0, stream));
#endif
    evaluate<Pass::Force><<<blocks, threads, 0, stream>>>(
        t, w, f.atoms, f.force_fault, ctx.forces_requested);
    publish<<<1, 1, 0, stream>>>(
        w.status,
        energy_term(f.scalars, EnergyKind::Pair, ctx.energy_requested),
        ctx.stress_requested ? &f.scalars->stress[0] : nullptr);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void PimInducedDipole::on_retrieve(const BuildContext&) {
    const Status status = state_->status[0];
    energy_ = status.energy;
    iterations_ = status.iterations;
    converged_ = status.error == Failure::None;
    if (!converged_) {
        moments_.clear();
        tags_.clear();
        throw std::runtime_error(
            status.error == Failure::Nonfinite
                ? "PimInducedDipole: nonfinite SCC update"
                : "PimInducedDipole: induced-dipole SCC did not converge");
    }
    if (tags_.empty())
        return;
    ATV_CUDA_CHECK(cudaMemcpy(moments_.data(), state_->work.result,
                              moments_.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(tags_.data(), state_->work.tags,
                              tags_.size() * sizeof(TagInt),
                              cudaMemcpyDeviceToHost));
}
} // namespace ATV::cuda
