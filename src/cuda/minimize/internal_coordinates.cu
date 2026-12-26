#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/minimize/conv_check.cuh"
#include "atomiverse/cuda/minimize/internal_coordinates.cuh"
#include "internal_coordinates.cuh"
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>
#include <limits>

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
    WilsonTeam* teams = nullptr;
    int team_size = 1;

    __device__ bool stopped() const {
        return batch && batch->decision.result() != Verdict::Continue;
    }
};

template <bool Grid>
__device__ void capture(View v, int index, WilsonStep<Grid> s) {
    if (!index && !s.matrix.rank()) {
        v.state->origin = *v.scalars;
        v.state->evaluate = false;
    }
    const auto f = v.fragments[index];

    auto a = v.a;
    pos_t* pos[] = {a.x, a.y, a.z};
    pos_t* corr[] = {a.x_corr, a.y_corr, a.z_corr};
    fixed_t* force[] = {a.fx, a.fy, a.fz};
    double peak = 0;
    bool valid = true;
    for (int j = s.matrix.rank(); j < f.atoms; j += s.matrix.width()) {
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
    valid = s.matrix.all(valid);
    peak = s.matrix.reduce(peak, ::cuda::maximum<>{});
    if (!s.matrix.rank())
        v.partial[index] = {peak, 0, 0, !valid};
}

template <bool Grid>
__device__ void directions(View v, int index, WilsonStep<Grid> s, Box box,
                           const Summary* gradient) {
    if (gradient->invalid || gradient->peak == 0)
        return;

    double peak = 0;
    bool ok = s.direction(box, peak);
    if (!s.matrix.rank())
        v.partial[index] = {peak, 0, s.matrix.iterations, !ok};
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

template <bool Endpoint, bool Grid>
__device__ void slopes(View v, int index, WilsonStep<Grid> s, Box box,
                       double cap) {
    const auto& t = *v.state;
    if (Endpoint ? !t.evaluate : !t.search.active())
        return;
    const auto f = v.fragments[index];

    if constexpr (!Endpoint) {
        if (!s.transform(box, t.search.step, cap)) {
            if (!s.matrix.rank())
                v.partial[index] = {0, 0, s.matrix.iterations, true};
            return;
        }
    }
    double slope = 0, peak = 0;
    fixed_t* force[] = {v.a.fx, v.a.fy, v.a.fz};
    for (int k = s.matrix.rank(); k < s.matrix.n; k += s.matrix.width()) {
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
    slope = s.matrix.reduce(slope, [](double a, double b) { return a + b; });
    peak = s.matrix.reduce(peak, ::cuda::maximum<>{});
    if (!s.matrix.rank())
        v.partial[index] = {peak, slope, s.matrix.iterations, !isfinite(slope)};
}

__global__ void decide(View v, const Summary* sum) {
    if (v.stopped())
        return;
    auto& t = *v.state;
    t.evaluate = false;
    if (t.batch)
        t.batch->enabled = 0;
    if (!t.search.active())
        return;
    t.iterations += sum->iterations;
    t.slope = sum->slope;
    t.evaluate = t.search.needs_force(!sum->invalid, t.slope, sum->peak);
    if (t.batch)
        t.batch->enabled = t.evaluate;
}

template <bool Restore, bool Grid>
__device__ void publish(View v, int index, WilsonStep<Grid> s, Box box) {
    const auto& t = *v.state;
    if (Restore ? t.search.accepted : !t.evaluate)
        return;
    if (Restore && !index && !s.matrix.rank())
        *v.scalars = t.origin;
    const auto f = v.fragments[index];

    auto a = v.a;
    pos_t* pos[] = {a.x, a.y, a.z};
    pos_t* corr[] = {a.x_corr, a.y_corr, a.z_corr};
    fixed_t* force[] = {a.fx, a.fy, a.fz};
    for (int j = s.matrix.rank(); j < f.atoms; j += s.matrix.width()) {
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

enum class Stage { save, direction, proposal, endpoint, move, restore };

template <Stage stage, bool Grid>
__global__ void process(View v, int first, int end, Box box, double cap,
                        const Summary* gradient) {
    if constexpr (stage == Stage::save)
        if (!first && !blockIdx.x && !threadIdx.x)
            v.state->batch = v.batch;
    if (v.stopped())
        return;
    // Small components run independently. For a long connected molecule
    // the resident grid tiles both matrix dimensions and shares each norm.
    const int team = Grid ? blockIdx.x / v.team_size : blockIdx.x;
    const int stride = Grid ? gridDim.x / v.team_size : gridDim.x;
    for (int index = first + team; index < end; index += stride) {
        auto s = v.work.view<Grid>(v.fragments[index]);
        if constexpr (Grid) {
            s.matrix.team = v.teams + team;
            s.matrix.blocks = v.team_size;
        }
        if constexpr (stage == Stage::save)
            capture(v, index, s);
        else if constexpr (stage == Stage::direction)
            directions(v, index, s, box, gradient);
        else if constexpr (stage == Stage::proposal || stage == Stage::endpoint)
            slopes<stage == Stage::endpoint>(v, index, s, box, cap);
        else
            publish<stage == Stage::restore>(v, index, s, box);
        if constexpr (Grid)
            s.matrix.sync();
    }
}

#ifndef ATV_GPU_HIP
__global__ void init_teams(WilsonTeam* teams, int count, int blocks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        new (teams[i].storage) WilsonTeam::Barrier(blocks);
}

template <bool Endpoint>
__global__ void gate(TrialState* t, cudaGraphConditionalHandle handle) {
    auto* batch = t->batch;
    bool run = batch->decision.result() == Verdict::Continue
               && (Endpoint ? t->evaluate : t->search.active());
    if (!Endpoint && !run) {
        t->evaluate = false;
        batch->enabled = 0;
    }
    cudaGraphSetConditional(handle, run);
}
#endif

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
    int small = 0, blocks = 0;
    thrust::device_vector<WilsonTeam> teams;
    GraphRing proposal, endpoint;

    bool launch_trial(GraphRing& ring, cudaStream_t stream) {
        if (!view.batch || !ring.ready() || !stream
            || graph_capture::active(stream))
            return false;
        ATV_CUDA_CHECK(ring.launch(stream));
        return true;
    }

    template <Stage stage>
    void enqueue(cudaStream_t stream, Box box = {}, double cap = 0) {
        int end = fragments.size();
        const Summary* gradient = total.data().get();
        if (small)
            process<stage, false><<<small, WilsonBlock<>::threads, 0, stream>>>(
                view, 0, small, box, cap, gradient);
        if (blocks) {
            void* args[] = {&view, &small, &end, &box, &cap, &gradient};
#ifdef ATV_GPU_HIP
            ATV_CUDA_CHECK(hipLaunchCooperativeKernel(
                reinterpret_cast<void*>(process<stage, true>), blocks,
                WilsonBlock<>::threads, args, 0, stream));
#else
            ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(
                process<stage, true>, blocks, WilsonBlock<>::threads, args, 0,
                stream));
#endif
        }
    }

    template <Stage stage>
    void limit(int sms) {
        int resident;
        ATV_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, process<stage, true>, WilsonBlock<>::threads, 0));
        blocks = std::min(blocks, sms * resident);
    }

    Storage(const Frame& f, const int* fixed, WilsonLayout& layout,
            cudaStream_t stream)
        : fragments(), rows(std::max<size_t>(1, layout.rows.size())),
          atoms(layout.atoms), offsets(layout.offsets),
          incidence(layout.incidence), jacobian(12 * rows.size()),
          scratch(layout.workspace), cartesian(15 * atoms.size()),
          primitive(4 * rows.size()), previous(3 * atoms.size()),
          saved(atoms.size()), state(1), partial(layout.fragments.size()),
          total(1),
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
        auto& groups = layout.fragments;
        auto split =
            std::partition(groups.begin(), groups.end(), [](Fragment f) {
                return std::max(3 * f.atoms, f.rows) <= WilsonBlock<>::threads;
            });
        small = split - groups.begin();
        fragments = groups;
        view.fragments = fragments.data().get();
        if (split != groups.end()) {
            int device, sms;
            ATV_CUDA_CHECK(cudaGetDevice(&device));
            ATV_CUDA_CHECK(cudaDeviceGetAttribute(
                &sms, cudaDevAttrMultiProcessorCount, device));
            int tiles = 0;
            for (auto it = split; it != groups.end(); ++it)
                tiles = std::max(
                    tiles, cuda::grid_size(std::max(3 * it->atoms, it->rows),
                                           WilsonBlock<>::threads));
            blocks = std::numeric_limits<int>::max();
            limit<Stage::save>(sms);
            limit<Stage::direction>(sms);
            limit<Stage::proposal>(sms);
            limit<Stage::endpoint>(sms);
            limit<Stage::move>(sms);
            limit<Stage::restore>(sms);
            if (!blocks)
                throw std::runtime_error(
                    "Wilson cooperative grid cannot reside on this device");
            int count = 1;
#ifndef ATV_GPU_HIP
            count =
                std::min(int(groups.end() - split), std::max(1, blocks / 2));
#endif
            view.team_size = std::min(tiles, blocks / count);
            blocks = count * view.team_size;
            teams.resize(count);
            view.teams = teams.data().get();
#ifndef ATV_GPU_HIP
            if (count > 1)
                init_teams<<<cuda::grid_size(count), cuda::kDefaultBlock, 0,
                             stream>>>(view.teams, count, view.team_size);
#endif
        }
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
    s.enqueue<Stage::save>(stream);
    s.reduce(stream);
    s.enqueue<Stage::direction>(stream, box);
    s.reduce(stream);
    begin_search<<<1, 1, 0, stream>>>(s.view, s.total.data().get(), inverse,
                                      cap);
}
void WilsonTrials::propose(Box box, double cap, cudaStream_t stream) {
    auto& s = *storage;
    if (s.launch_trial(s.proposal, stream))
        return;
    s.enqueue<Stage::proposal>(stream, box, cap);
    s.reduce(stream);
    decide<<<1, 1, 0, stream>>>(s.view, s.total.data().get());
    s.enqueue<Stage::move>(stream, box);
}
void WilsonTrials::judge(cudaStream_t stream) {
    auto& s = *storage;
    if (s.launch_trial(s.endpoint, stream))
        return;
    s.enqueue<Stage::endpoint>(stream);
    s.reduce(stream);
    accept<<<1, 1, 0, stream>>>(s.view, s.total.data().get());
}
void WilsonTrials::restore(cudaStream_t stream) {
    storage->enqueue<Stage::restore>(stream);
}

// The batch pointer becomes available only after build. The save kernel
// publishes it for the gate and decision nodes before each fixed-cell move.
void WilsonTrials::prepare(Box box, double cap, cudaStream_t stream) {
#ifndef ATV_GPU_HIP
    if (!stream || graph_capture::active(stream))
        return;
    cudaStream_t side;
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    auto build = [&]<bool Endpoint>(GraphRing& ring) {
        ring.build([&](int) {
            cudaGraph_t graph = nullptr;
            ATV_CUDA_CHECK(cudaStreamBeginCapture(
                stream, cudaStreamCaptureModeThreadLocal));
            try {
                graph_capture::splice_conditional(
                    stream, side, cudaGraphCondTypeIf,
                    [&](cudaGraphConditionalHandle handle) {
                        gate<Endpoint><<<1, 1, 0, stream>>>(device(), handle);
                    },
                    [&](cudaStream_t body, cudaGraphConditionalHandle) {
                        if constexpr (Endpoint)
                            judge(body);
                        else
                            propose(box, cap, body);
                    });
            } catch (...) {
                cudaStreamEndCapture(stream, &graph);
                if (graph)
                    cudaGraphDestroy(graph);
                throw;
            }
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            return graph;
        });
    };
    try {
        build.template operator()<false>(storage->proposal);
        build.template operator()<true>(storage->endpoint);
    } catch (...) {
        cudaStreamDestroy(side);
        throw;
    }
    ATV_CUDA_CHECK(cudaStreamDestroy(side));
#endif
}
} // namespace ATV::cuda::minimizer::internal

namespace ATV::cuda::minimizer {
using ATV::minimizer::Phase;

struct InternalCoordinates::State {
    internal::WilsonTrials trials;
    ConvCheck conv;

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
    ATV::minimizer::internal::validate_wilson_step(inverse, cap);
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
    state_->trials.prepare(ctx.runtime.host_box, cap_,
                           static_cast<cudaStream_t>(ctx.runtime.stream));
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
    state_->conv.publish(ctx, trials.previous(), ctx.step + 1);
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
