#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/potentials/pim_induced_dipole.cuh"
#include "atomiverse/potentials/internal/pim.h"
#include "internal/cluster_tile.cuh"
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
    double energy;
};
struct Tiles {
    const int *index, *rows, *cols;
    const pos_t *x, *y, *z;
    int clusters, capacity;
    double rc2, a3, b, k;
    Box box;
};
struct Work {
    int* row;
    double *alpha, *root, *charge;
    double *field[3], *mu[2][3];
    double *result, *partial;
    TagInt* tags;
    Status* status;
};

__global__ void reset_status(Status* status) {
    if (status->error == Failure::None) {
        status->active = 0;
        status->iterations = 0;
        status->accepted = 1;
        status->energy = 0;
    }
}
__global__ void gather(Tiles t, Work w, Frame::Atoms atoms, const double* types,
                       int count, const double* seed) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= t.clusters * width || w.status->error != Failure::None)
        return;
    const int i = t.index[s];
    const int type = i >= 0 ? atoms.type[i] : -1;
    const double a = type >= 0 && type < count ? types[type] : 0;
    w.row[s] = i;
    w.alpha[s] = a;
    w.root[s] = a > 0 ? 1 / sqrt(a) : 0;
    w.charge[s] = i >= 0 ? atoms.charge[i] : 0;
    if (a > 0)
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
__global__ void walk(Tiles t, Work w, int old, Frame::Atoms atoms,
                     ForceFault* fault, bool forces) {
    using warp::shuffle_converged;
    if (w.status->error != Failure::None
        || (pass == Pass::Update && !w.status->active))
        return;
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int ci = s / width, lane = s % width;
    const int source = pass == Pass::Force ? w.status->accepted : old;
    const auto box = t.box.current();
    double e = 0, v[6] = {}, delta = 0;
    if (ci < t.clusters && t.rows[t.clusters] <= t.capacity) {
        const int i = w.row[s];
        const double ai = w.alpha[s], qi = w.charge[s];
        const double x = i >= 0 ? t.x[s] : 0, y = i >= 0 ? t.y[s] : 0,
                     z = i >= 0 ? t.z[s] : 0;
        double mi[3], sum[3] = {};
        for (int c = 0; c < 3; ++c)
            mi[c] = pass == Pass::Permanent ? 0 : w.mu[source][c][s];
        for (int entry = t.rows[ci]; entry < t.rows[ci + 1]; ++entry) {
            const int j = t.cols[entry] * width + lane;
            const int jr = w.row[j];
            const double bx = jr >= 0 ? t.x[j] : 0, by = jr >= 0 ? t.y[j] : 0,
                         bz = jr >= 0 ? t.z[j] : 0;
            for (int l = 0; l < width; ++l) {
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
                    || (ai == 0 && (pass != Pass::Force || root == 0))
                    || (pass == Pass::Update && root == 0))
                    continue;
                box.min_image(dx, dy, dz);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (!(r2 > 0) || r2 >= t.rc2)
                    continue;
                const double r = sqrt(r2), r3 = r2 * r, r5 = r3 * r2;
                const auto d = potentials::internal::pim_damping(
                    r, t.a3 * w.root[s] * root, t.b);
                const double A = d.l3 * d.f3 / r3, B = 3 * d.l5 * d.f5 / r5;
                const double p = mi[0] * dx + mi[1] * dy + mi[2] * dz;
                const double q = mj[0] * dx + mj[1] * dy + mj[2] * dz;
                double radial = A * qj, ci_coef = 0, cj_coef = 0;
                if constexpr (pass == Pass::Update) {
                    radial = B * q;
                    cj_coef = -A;
                } else if constexpr (pass == Pass::Force) {
                    const double dA =
                        -3 * d.l5 * d.f3 / r5 + d.l3 * d.df3 / (r3 * r);
                    const double dB = -15 * d.l7 * d.f5 / (r5 * r2)
                                      + 3 * d.l5 * d.df5 / (r5 * r);
                    const double dot =
                        mi[0] * mj[0] + mi[1] * mj[1] + mi[2] * mj[2];
                    radial = dA * (qj * p - qi * q - dot) + dB * p * q;
                    ci_coef = A * qj + B * q;
                    cj_coef = B * p - A * qi;
                }
                const double dr[] = {dx, dy, dz};
                double f[3];
                for (int c = 0; c < 3; ++c) {
                    f[c] = radial * dr[c] + ci_coef * mi[c] + cj_coef * mj[c];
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
    if constexpr (pass == Pass::Update) {
        using Reduce = cub::BlockReduce<double, threads>;
        __shared__ typename Reduce::TempStorage temp;
        const double maximum = Reduce(temp).Reduce(delta, ::cuda::maximum<>{});
        if (!threadIdx.x)
            w.partial[blockIdx.x] = maximum;
    }
    if constexpr (pass == Pass::Force)
        internal::tally<true, threads>(e, v, w.partial, gridDim.x, blockIdx.x);
}

// Nonfinite updates reduce to infinity, so a single maximum carries both
// the convergence metric and the failure indication.
__global__ void decide(Work w, int blocks, int iteration, int budget,
                       double tol) {
    auto& status = *w.status;
    if (!status.active || status.error != Failure::None)
        return;
    double delta = 0;
    for (int i = threadIdx.x; i < blocks; i += threads)
        delta = fmax(delta, w.partial[i]);
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ typename Reduce::TempStorage temp;
    const double maximum = Reduce(temp).Reduce(delta, ::cuda::maximum<>{});
    if (!threadIdx.x) {
        status.iterations = iteration;
        if (!isfinite(maximum))
            status.error = Failure::Nonfinite;
        else if (maximum < tol) {
            status.accepted = iteration % 2;
            status.active = 0;
        } else if (iteration == budget)
            status.error = Failure::Exhausted;
    }
}

__global__ void finish(Work w, int blocks, EnergyTerm energy, double* stress) {
    if (w.status->error != Failure::None)
        return;
    using Values = ::cuda::std::array<double, 7>;
    using Reduce = cub::BlockReduce<Values, threads>;
    __shared__ typename Reduce::TempStorage temp;
    Values values{};
    for (int i = threadIdx.x; i < blocks; i += threads)
        for (int d = 0; d < 7; ++d)
            values[d] += w.partial[d * blocks + i];
    const auto out = Reduce(temp).Reduce(values, SumComponents<double, 7>{});
    if (!threadIdx.x) {
        w.status->energy = out[0];
        w.status->consumed = true;
        if (energy)
            energy.add(out[0]);
        if (stress)
            for (int d = 0; d < 6; ++d)
                atomicAdd(stress + d, out[d + 1]);
    }
}
} // namespace

struct PimInducedDipole::State {
    thrust::device_vector<double> types, seed, planes, result, partial;
    thrust::device_vector<int> row;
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
    potentials::internal::validate_pim(cutoff, alpha_by_type, thole_a, pol_tol,
                                       pol_max_iter);
}
PimInducedDipole::~PimInducedDipole() = default;
PimInducedDipole::PimInducedDipole(PimInducedDipole&&) noexcept = default;
void PimInducedDipole::destroy(const DestroyContext&) { state_.reset(); }

void PimInducedDipole::build(const BuildContext& ctx) {
    potentials::internal::validate_pim(cutoff, alpha_by_type, thole_a, pol_tol,
                                       pol_max_iter);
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
    s.row.resize(slots);
    s.result.resize(3 * n);
    s.tags.resize(n);
    s.partial.resize(7 * ((n + threads - 1) / threads));
    auto& w = s.work;
    w.row = s.row.data().get();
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
    w.partial = s.partial.data().get();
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
    const auto w = s.work;
    const int blocks = (n + threads - 1) / threads;
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    reset_status<<<1, 1, 0, stream>>>(w.status);
    gather<<<blocks, threads, 0, stream>>>(t, w, f.atoms, s.types.data().get(),
                                           s.types.size(), s.seed.data().get());
    walk<Pass::Permanent>
        <<<blocks, threads, 0, stream>>>(t, w, 0, f.atoms, nullptr, false);
    for (int it = 0; it < pol_max_iter; ++it) {
        walk<Pass::Update><<<blocks, threads, 0, stream>>>(
            t, w, it % 2, f.atoms, nullptr, false);
        decide<<<1, threads, 0, stream>>>(w, blocks, it + 1, pol_max_iter,
                                          pol_tol);
    }
    walk<Pass::Force><<<blocks, threads, 0, stream>>>(
        t, w, 0, f.atoms, f.force_fault, ctx.forces_requested);
    finish<<<1, threads, 0, stream>>>(
        w, blocks,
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
