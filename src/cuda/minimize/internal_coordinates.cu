#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/minimize/conv_check.cuh"
#include "atomiverse/cuda/minimize/internal_coordinates.cuh"
#include "internal_coordinates.cuh"
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>

namespace ATV::cuda::minimizer::internal {
namespace {
struct SavedAtom {
    pos_t primary[3], correction[3];
    fixed_t force[3];
    ImageInt image[3];
    std::int64_t tag;
};

struct Summary {
    double peak = 0, slope = 0;
    long long iterations = 0;
    bool invalid = false;
};

struct Combine {
    __host__ __device__ Summary operator()(Summary a, Summary b) const {
        return {fmax(a.peak, b.peak), a.slope + b.slope,
                a.iterations + b.iterations, a.invalid || b.invalid};
    }
};

struct View {
    WilsonStorage work;
    const Fragment* fragments;
    const int *atoms, *fixed;
    SavedAtom* saved;
    TrialState* state;
    Summary* partial;
    Frame::Atoms a;
    SystemScalars* scalars;
    ForceFault* fault;
    mixed_t* previous;
    int count;
    State* batch = nullptr;

    __device__ bool stopped() const {
        return batch && batch->decision.result() != Verdict::Continue;
    }
};

__global__ void capture(View v) {
    if (v.stopped())
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        v.state->origin = *v.scalars;
        v.state->evaluate = false;
    }
    const auto f = v.fragments[blockIdx.x];
    auto s = v.work.view(f);
    auto a = v.a;
    pos_t* pos[] = {a.x, a.y, a.z};
    pos_t* corr[] = {a.x_corr, a.y_corr, a.z_corr};
    fixed_t* force[] = {a.fx, a.fy, a.fz};
    double peak = 0;
    bool valid = true;
    for (int j = threadIdx.x; j < f.atoms; j += blockDim.x) {
        int row = v.atoms[f.first_atom + j];
        auto& saved = v.saved[row];
        valid &= !a.tag || saved.tag == a.tag[row];
        for (int d = 0; d < 3; ++d) {
            saved.primary[d] = pos[d][row];
            if constexpr (kPositionCorrection)
                saved.correction[d] = corr[d][row];
            saved.force[d] = force[d][row];
            saved.image[d] = a.image[3 * row + d];
            s.origin[3 * j + d] = load_position(pos[d], corr[d], row);
            valid &= isfinite(s.origin[3 * j + d]);
            s.g[3 * j + d] = v.fixed && v.fixed[row]
                                 ? 0
                                 : -decode_force<double, true>(saved.force[d]);
        }
        peak = fmax(peak, norm3d(s.g[3 * j], s.g[3 * j + 1], s.g[3 * j + 2]));
    }
    valid = __syncthreads_and(valid);
    peak = WilsonBlock::reduce(peak, ::cuda::maximum<>{});
    if (!threadIdx.x)
        v.partial[blockIdx.x] = {peak, 0, 0, !valid};
}

__global__ void directions(View v, Box box, const Summary* gradient) {
    if (v.stopped())
        return;
    if (gradient->invalid || gradient->peak == 0)
        return;
    auto s = v.work.view(v.fragments[blockIdx.x]);
    double peak = 0;
    bool ok = s.direction(box, peak);
    if (!threadIdx.x)
        v.partial[blockIdx.x] = {peak, 0, s.matrix.iterations, !ok};
}

__global__ void begin_search(View v, const Summary* sum, double inverse,
                             double cap) {
    if (v.stopped())
        return;
    auto& t = *v.state;
    t.iterations += sum->iterations;
    t.invalid = sum->invalid || !isfinite(t.origin.energy)
                || (v.fault && v.fault->kinds);
    t.search = {t.origin.energy, t.invalid || sum->peak == 0
                                     ? 0
                                     : fmin(inverse, cap / sum->peak)};
}

template <bool Endpoint>
__global__ void slopes(View v, Box box, double cap) {
    if (v.stopped())
        return;
    const auto& t = *v.state;
    if (Endpoint ? !t.evaluate : !t.search.active())
        return;
    const auto f = v.fragments[blockIdx.x];
    auto s = v.work.view(f);
    if constexpr (!Endpoint) {
        if (!s.transform(box, t.search.step, cap)) {
            if (!threadIdx.x)
                v.partial[blockIdx.x] = {0, 0, s.matrix.iterations, true};
            return;
        }
    }
    double slope = 0, peak = 0;
    fixed_t* force[] = {v.a.fx, v.a.fy, v.a.fz};
    for (int k = threadIdx.x; k < s.matrix.n; k += blockDim.x) {
        int row = v.atoms[f.first_atom + k / 3];
        if (v.fixed && v.fixed[row])
            continue;
        // Round the candidate to integration precision before testing motion.
        double delta = double(mixed_t(s.x[k])) - s.origin[k];
        double g =
            Endpoint ? -decode_force<double, true>(force[k % 3][row]) : s.g[k];
        slope += g * delta;
        peak = fmax(peak, fabs(delta));
    }
    slope =
        WilsonBlock::reduce(slope, [](double a, double b) { return a + b; });
    peak = WilsonBlock::reduce(peak, ::cuda::maximum<>{});
    if (!threadIdx.x)
        v.partial[blockIdx.x] = {peak, slope, s.matrix.iterations,
                                 !isfinite(slope)};
}

__global__ void decide(View v, const Summary* sum) {
    if (v.stopped())
        return;
    auto& t = *v.state;
    t.evaluate = false;
    if (v.batch)
        v.batch->enabled = 0;
    if (!t.search.active())
        return;
    t.iterations += sum->iterations;
    t.slope = sum->slope;
    t.evaluate = t.search.needs_force(!sum->invalid, t.slope, sum->peak);
    if (v.batch)
        v.batch->enabled = t.evaluate;
}

template <bool Restore>
__global__ void publish(View v, Box box) {
    if (v.stopped())
        return;
    const auto& t = *v.state;
    if (Restore ? t.search.accepted : !t.evaluate)
        return;
    if (Restore && !blockIdx.x && !threadIdx.x)
        *v.scalars = t.origin;
    const auto f = v.fragments[blockIdx.x];
    auto s = v.work.view(f);
    auto a = v.a;
    pos_t* pos[] = {a.x, a.y, a.z};
    pos_t* corr[] = {a.x_corr, a.y_corr, a.z_corr};
    fixed_t* force[] = {a.fx, a.fy, a.fz};
    for (int j = threadIdx.x; j < f.atoms; j += blockDim.x) {
        int row = v.atoms[f.first_atom + j];
        if (!Restore && v.fixed && v.fixed[row])
            continue;
        const auto& saved = v.saved[row];
        auto* image = a.image + 3 * row;
        for (int d = 0; d < 3; ++d)
            image[d] = saved.image[d];
        if constexpr (Restore) {
            for (int d = 0; d < 3; ++d) {
                pos[d][row] = saved.primary[d];
                if constexpr (kPositionCorrection)
                    corr[d][row] = saved.correction[d];
                force[d][row] = saved.force[d];
                v.previous[d * v.count + row] = s.origin[3 * j + d];
            }
        } else {
            auto* x = s.x + 3 * j;
            mixed_t p[] = {mixed_t(x[0]), mixed_t(x[1]), mixed_t(x[2])};
            box.wrap_position(p[0], p[1], p[2], image);
            // Express the origin in the trial image, even for moves
            // longer than half a cell. Rollback resets it above.
            for (int d = 0; d < 3; ++d) {
                store_position(pos[d], corr[d], row, p[d]);
                double origin = s.origin[3 * j + d];
                for (int k = 0; k < 3; ++k)
                    origin -= box.cell[3 * d + k]
                              * (double(image[k]) - saved.image[k]);
                v.previous[d * v.count + row] = origin;
            }
        }
    }
}

__global__ void accept(View v, const Summary* sum) {
    if (v.stopped())
        return;
    auto& t = *v.state;
    if (!t.evaluate)
        return;
    t.evaluate = false;
    if (sum->invalid || (v.fault && v.fault->kinds)) {
        t.invalid = true;
        t.search.step = 0;
        return;
    }
    t.search.judge(v.scalars->energy, t.slope, sum->slope);
}
__global__ void finish(State* batch, const TrialState* t) {
    if (batch->decision.result() != Verdict::Continue)
        return;
    batch->enabled = 1;
    batch->internal_invalid = t->invalid;
    batch->internal_exhausted = !t->search.accepted && t->search.attempt == 24;
}
} // namespace

struct WilsonTrials::Storage {
    thrust::device_vector<Fragment> fragments;
    thrust::device_vector<WilsonRow> rows;
    thrust::device_vector<int> atoms, offsets, incidence;
    thrust::device_vector<double> jacobian, scratch, cartesian, primitive;
    thrust::device_vector<mixed_t> previous;
    thrust::device_vector<SavedAtom> saved;
    thrust::device_vector<TrialState> state;
    thrust::device_vector<Summary> partial, total;
    thrust::device_vector<unsigned char> temp;
    size_t bytes = 0;
    View view;

    Storage(const Frame& f, const int* fixed, const WilsonLayout& layout,
            cudaStream_t stream)
        : fragments(layout.fragments),
          rows(std::max<size_t>(1, layout.rows.size())), atoms(layout.atoms),
          offsets(layout.offsets), incidence(layout.incidence),
          jacobian(12 * rows.size()), scratch(layout.workspace),
          cartesian(15 * atoms.size()), primitive(4 * rows.size()),
          previous(3 * atoms.size()), saved(atoms.size()), state(1),
          partial(fragments.size()), total(1),
          view{{rows.data().get(), offsets.data().get(), incidence.data().get(),
                jacobian.data().get(), scratch.data().get(),
                cartesian.data().get(), primitive.data().get()},
               fragments.data().get(),
               atoms.data().get(),
               fixed,
               saved.data().get(),
               state.data().get(),
               partial.data().get(),
               f.atoms,
               f.scalars,
               f.force_fault,
               previous.data().get(),
               f.n_atoms()} {
        if (!layout.rows.empty())
            ATV_CUDA_CHECK(cudaMemcpy(rows.data().get(), layout.rows.data(),
                                      layout.rows.size() * sizeof(WilsonRow),
                                      cudaMemcpyHostToDevice));
        if (f.atoms.tag)
            ATV_CUDA_CHECK(cudaMemcpy2D(&view.saved->tag, sizeof(SavedAtom),
                                        f.atoms.tag, sizeof(std::int64_t),
                                        sizeof(std::int64_t), atoms.size(),
                                        cudaMemcpyDeviceToDevice));
        reduce(stream);
        temp.resize(bytes);
    }
    void reduce(cudaStream_t stream) {
        ATV_CUDA_CHECK(cub::DeviceReduce::Reduce(
            temp.data().get(), bytes, view.partial, total.data().get(),
            int(fragments.size()), Combine{}, Summary{}, stream));
    }
};

WilsonTrials::WilsonTrials(const Frame& f, const int* fixed,
                           cudaStream_t stream) {
    if (f.n_atoms() <= 0 || f.row_counts || f.n_ghost()
        || f.n_local() != f.n_atoms())
        throw std::invalid_argument(
            "Supply a nonempty single-device Frame without migration");
    std::vector<int> mask;
    if (fixed) {
        mask.resize(f.n_atoms());
        ATV_CUDA_CHECK(cudaMemcpy(mask.data(), fixed, mask.size() * sizeof(int),
                                  cudaMemcpyDeviceToHost));
    }
    WilsonLayout layout(f.n_atoms(), WilsonLayout::topology(f), mask);
    storage = std::make_unique<Storage>(f, fixed, layout, stream);
}
WilsonTrials::~WilsonTrials() = default;
TrialState* WilsonTrials::device() const { return storage->view.state; }

const mixed_t* WilsonTrials::previous() const { return storage->view.previous; }
void WilsonTrials::direction(Box box, double inverse, double cap,
                             cudaStream_t stream, State* batch) {
    auto& s = *storage;
    s.view.batch = batch;
    const int count = s.fragments.size();
    capture<<<count, WilsonBlock::threads, 0, stream>>>(s.view);
    s.reduce(stream);
    directions<<<count, WilsonBlock::threads, 0, stream>>>(
        s.view, box, s.total.data().get());
    s.reduce(stream);
    begin_search<<<1, 1, 0, stream>>>(s.view, s.total.data().get(), inverse,
                                      cap);
}
void WilsonTrials::propose(Box box, double cap, cudaStream_t stream) {
    auto& s = *storage;
    const int count = s.fragments.size();
    slopes<false><<<count, WilsonBlock::threads, 0, stream>>>(s.view, box, cap);
    s.reduce(stream);
    decide<<<1, 1, 0, stream>>>(s.view, s.total.data().get());
    publish<false><<<count, WilsonBlock::threads, 0, stream>>>(s.view, box);
}
void WilsonTrials::judge(cudaStream_t stream) {
    auto& s = *storage;
    slopes<true><<<s.fragments.size(), WilsonBlock::threads, 0, stream>>>(
        s.view, Box{}, 0);
    s.reduce(stream);
    accept<<<1, 1, 0, stream>>>(s.view, s.total.data().get());
}
void WilsonTrials::restore(cudaStream_t stream) {
    auto& s = *storage;
    publish<true><<<s.fragments.size(), WilsonBlock::threads, 0, stream>>>(
        s.view, Box{});
}
} // namespace ATV::cuda::minimizer::internal

namespace ATV::cuda::minimizer {
using ATV::minimizer::Phase;

struct InternalCoordinates::State {
    internal::WilsonTrials trials;
    ConvCheck conv;
    std::vector<ATV::minimizer::OptRecord> trace;

    explicit State(const BuildContext& ctx)
        : trials(ctx.frame, ctx.runtime.opt.fixed,
                 static_cast<cudaStream_t>(ctx.runtime.stream)) {
        conv.build(ctx.frame.n_atoms());
        conv.image_aligned_ = true;
    }
    ~State() { conv.destroy(); }
};

InternalCoordinates::InternalCoordinates(double inverse, double cap)
    : inverse_(inverse), cap_(cap) {
    if (!(inverse > 0 && cap > 0 && std::isfinite(inverse)
          && std::isfinite(cap)))
        throw std::invalid_argument(
            "Use finite positive inverse curvature and step bound");
}
InternalCoordinates::~InternalCoordinates() = default;
InternalCoordinates::InternalCoordinates(InternalCoordinates&&) noexcept =
    default;

std::vector<DefaultBinding> InternalCoordinates::default_bindings() const {
    return {make_binding(Phase::search_direction, 0),
            make_binding(Phase::line_search, 0),
            make_binding(Phase::convergence_check, 0)};
}

void InternalCoordinates::build(const BuildContext& ctx) {
    iterations_ = 0;
    state_ = std::make_unique<State>(ctx);
}

void InternalCoordinates::launch(const LaunchContext& ctx) {
    auto& trials = state_->trials;
    auto& opt = ctx.runtime.opt;
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto* batch = opt.batch ? opt.batch->device : nullptr;
    if (ctx.at(Phase::search_direction)) {
        trials.direction(ctx.runtime.host_box, inverse_, cap_, stream, batch);
        return;
    }
    if (ctx.at(Phase::line_search)) {
        // The next scheduled phase evaluates this trial. All retries
        // must finish before any convergence measurements are taken.
        trials.propose(ctx.runtime.host_box, cap_, stream);
        return;
    }

    trials.judge(stream);
    // Only a host-only plan inspects the candidate before dispatch.
    internal::TrialState host;
    for (int i = 1; i < 24; ++i) {
        trials.propose(ctx.runtime.host_box, cap_, stream);
        if (!batch) {
            ATV_CUDA_CHECK(cudaMemcpyAsync(&host, trials.device(), sizeof(host),
                                           cudaMemcpyDeviceToHost, stream));
            ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!host.evaluate) {
                if (host.search.accepted || !host.search.step)
                    break;
                continue;
            }
        }
        opt.reeval_forces();
        trials.judge(stream);
    }
    trials.restore(stream);
    if (batch) {
        internal::finish<<<1, 1, 0, stream>>>(batch, trials.device());
    } else {
        ATV_CUDA_CHECK(cudaMemcpyAsync(&host, trials.device(), sizeof(host),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (host.invalid)
            throw std::runtime_error(
                "Invalid internal geometry or unresolved Wilson gradient");
        if (!host.search.accepted && host.search.attempt == 24) {
            ctx.runtime.loop.status->stop_requested = true;
            ctx.runtime.loop.status->reason = "internal_line_search_failed";
        }
    }
    state_->conv.measure(ctx, trials.previous(), ctx.step + 1, state_->trace);
}

void InternalCoordinates::destroy(const DestroyContext&) {
    if (!state_)
        return;
    ATV_CUDA_CHECK(cudaMemcpy(&iterations_,
                              &state_->trials.device()->iterations,
                              sizeof(iterations_), cudaMemcpyDeviceToHost));
    state_.reset();
}

BigInt InternalCoordinates::inner_iterations() const { return iterations_; }
} // namespace ATV::cuda::minimizer
