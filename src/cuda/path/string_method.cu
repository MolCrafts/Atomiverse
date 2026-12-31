#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/internal/cleanup.h"
#include "atomiverse/core/path/internal/compensated_sum.h"
#include "atomiverse/cpu/path/internal/string_band.h"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/path/internal/static_evaluation.cuh"
#include "atomiverse/cuda/path/string_method.cuh"
#include <array>
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_reduce.cuh>
#include <atomiverse/cuda/device/compat/cub/device/device_scan.cuh>
#include <climits>

namespace ATV::cuda::path
{
namespace
{
constexpr int width = 256;
using Handle = cudaGraphConditionalHandle;
using Control = minimizer::internal::State;
using ATV::evaluate::Phase;
constexpr BigInt chunk = minimizer::internal::TraceBlock::capacity;
using ATV::path::internal::CompensatedSum;
struct Band
{
    int n, m, size, tiles;
    double *x, *trial, *force, *p, *energy, *norm, *fraction, *maximum;
    int* left;
    Control* state;
    CompensatedSum *chord, *dot, *arc, *prefix;
};

// Decided on the device, together with the update it judges.
class BandConverged final : public Criterion
{
  public:
    [[nodiscard]] std::string name() const override { return "all_replicas_converged"; }
    [[nodiscard]] bool contributes_to_convergence() const override { return true; }
    Verdict verdict(const LoopState& /*state*/) override
    {
        throw std::logic_error("StringMethod: the band is on the device");
    }
    __device__ static Verdict vote(double max_force, double tol)
    {
        return max_force < tol ? Verdict::Converged : Verdict::Continue;
    }
};

// One tile covers consecutive atoms of one image. Only block sums contend.
__device__ void accumulate(double value, double* out)
{
    using Reduce = cub::BlockReduce<double, width>;
    __shared__ Reduce::TempStorage temp;
    double sum = Reduce(temp).Sum(value);
    if (threadIdx.x == 0)
        atomicAdd(out, sum);
    __syncthreads();
}
// The atomic returns the preceding sum, so each tile can recover the
// rounding error of its own addition without ordering tiles.
__device__ void accumulate(double value, CompensatedSum* out)
{
    using Reduce = cub::BlockReduce<CompensatedSum, width>;
    __shared__ Reduce::TempStorage temp;
    auto sum = Reduce(temp).Sum(CompensatedSum{value, 0});
    if (threadIdx.x == 0)
    {
        double previous = atomicAdd(&out->high, sum.high);
        auto addition = CompensatedSum{previous, 0} + CompensatedSum{sum.high, 0};
        atomicAdd(&out->low, addition.low + sum.low);
    }
    __syncthreads();
}
__device__ int atom(Band b) { return (blockIdx.x % b.tiles) * width + threadIdx.x; }
__global__ void expand(Band b)
{
    int j = blockIdx.x * width + threadIdx.x;
    if (j >= b.size)
        return;
    int i = j / b.n;
    double t = static_cast<double>(i) / (b.m - 1);
    for (int k = j; k < 3 * b.size; k += b.size)
    {
        int a = k - i * b.n;
        b.x[k] = fma(1 - t, b.trial[a], t * b.trial[a + b.size - b.n]);
    }
}
// Image i enters the Frame that the evaluators are bound to ...
__global__ void load(Frame f, Band b, int i)
{
    int a = blockIdx.x * width + threadIdx.x;
    if (a >= b.n)
        return;
    int j = i * b.n + a;
    store_position(f.atoms.x, f.atoms.x_corr, a, b.x[j]);
    store_position(f.atoms.y, f.atoms.y_corr, a, b.x[j + b.size]);
    store_position(f.atoms.z, f.atoms.z_corr, a, b.x[j + 2 * b.size]);
}
// ... and leaves its energy and forces in the band.
__global__ void collect(Frame f, Band b, int i)
{
    int a = blockIdx.x * width + threadIdx.x;
    if (!a)
    {
        b.energy[i] = f.scalars->energy;
        if (!forces_consumable(f.force_fault, f.atoms.tag, 0) || !isfinite(b.energy[i]))
            atomicExch(&b.state->failure, 1);
    }
    if (a >= b.n)
        return;
    int j = i * b.n + a;
    b.force[j] = decode_force<double>(f.atoms.fx[a]);
    b.force[j + b.size] = decode_force<double>(f.atoms.fy[a]);
    b.force[j + 2 * b.size] = decode_force<double>(f.atoms.fz[a]);
}
__global__ void tangents(Band b)
{
    int i = blockIdx.x / b.tiles;
    int a = atom(b);
    if (!i || i == b.m - 1)
        return;
    double c2 = 0;
    double fc = 0;
    if (a < b.n)
    {
        for (int k = i * b.n + a; k < 3 * b.size; k += b.size)
        {
            double c = b.x[k + b.n] - b.x[k - b.n];
            b.p[k] = c;
            c2 = fma(c, c, c2);
            fc = fma(c, b.force[k], fc);
        }
    }
    accumulate(c2, b.chord + i);
    accumulate(fc, b.dot + i);
}
__global__ void project(Band b)
{
    int i = blockIdx.x / b.tiles;
    int a = atom(b);
    if (!i || i == b.m - 1)
        return;
    double p2 = 0;
    if (a < b.n)
    {
        double chord = b.chord[i].high + b.chord[i].low;
        double dot = b.dot[i].high + b.dot[i].low;
        double factor = chord > 0 ? dot / chord : 0;
        for (int k = i * b.n + a; k < 3 * b.size; k += b.size)
        {
            double v = fma(-factor, b.p[k], b.force[k]);
            b.p[k] = v;
            p2 = fma(v, v, p2);
        }
    }
    accumulate(p2, b.norm + i);
}
__global__ void advance(Band b, double step)
{
    int j = blockIdx.x * width + threadIdx.x;
    if (j >= b.size)
        return;
    int i = j / b.n;
    if (!i || i == b.m - 1)
        return;
    double c = sqrt(b.chord[i].high + b.chord[i].low);
    double p = sqrt(b.norm[i]);
    if (!isfinite(c) || !isfinite(p))
        atomicExch(&b.state->failure, 1);
    double scale = p > 0 && c > 0 ? fmin(step, 0.25 * c / p) : step;
    for (int k = j; k < 3 * b.size; k += b.size)
        b.trial[k] = fma(scale, b.p[k], b.x[k]);
}
__global__ void distances(Band b)
{
    int i = blockIdx.x / b.tiles;
    int a = atom(b);
    if (!i)
        return;
    double r2 = 0;
    if (a < b.n)
    {
        for (int k = i * b.n + a; k < 3 * b.size; k += b.size)
        {
            double delta = b.trial[k] - b.trial[k - b.n];
            r2 = fma(delta, delta, r2);
        }
    }
    accumulate(r2, b.arc + i);
}
__global__ void lengths(Band b)
{
    int i = blockIdx.x * width + threadIdx.x;
    if (i < b.m)
        b.prefix[i] = {sqrt(b.arc[i].high + b.arc[i].low), 0};
}
__global__ void brackets(Band b)
{
    int i = blockIdx.x * width + threadIdx.x;
    if (!i || i >= b.m - 1)
        return;
    double total = b.prefix[b.m - 1].high;
    double target = total * (static_cast<double>(i) / (b.m - 1));
    int lo = 0;
    int hi = b.m - 1;
    while (hi - lo > 1)
    {
        int mid = lo + (hi - lo) / 2;
        if (b.prefix[mid].high < target)
        {
            lo = mid;
        }
        else
        {
            hi = mid;
        }
    }
    double span = b.prefix[hi].high - b.prefix[lo].high;
    b.left[i] = total > 0 ? lo : i;
    b.fraction[i] = span > 0 ? (target - b.prefix[lo].high) / span : 0;
}
__global__ void redistribute(Band b)
{
    int j = blockIdx.x * width + threadIdx.x;
    if (j >= b.size)
        return;
    int i = j / b.n;
    if (!i || i == b.m - 1)
        return;
    double t = b.fraction[i];
    for (int k = j; k < 3 * b.size; k += b.size)
    {
        int l = k + (b.left[i] - i) * b.n;
        b.x[k] = fma(1 - t, b.trial[l], t * b.trial[l + b.n]);
    }
}
__global__ void enter(Control* s, Handle h) { cudaGraphSetConditional(h, s->enabled); }
__global__ void finish(Band b, Handle h, BigInt budget, double tol)
{
    auto& s = *b.state;
    ++s.completed;
    if (!isfinite(b.prefix[b.m - 1].high))
        s.failure = 1;
    s.metrics.max_force = sqrt(*b.maximum);
    driver::internal::DeviceVerdict decision;
    decision.add(0, BandConverged::vote(s.metrics.max_force, tol), true);
    s.decision = decision;
    s.enabled = static_cast<int>(s.failure == 0 && s.completed < budget && decision.result() == Verdict::Continue);
    cudaGraphSetConditional(h, static_cast<unsigned int>(s.enabled != 0 && s.completed % chunk != 0));
}

/// Device storage and the captured loop of one run.
struct Relaxation
{
    Backend& backend;
    cudaStream_t stream, side = nullptr;
    const long long* previous_step;
    minimizer::internal::Batch batch;
    GraphRing graphs;
    double* data = nullptr;
    int* left = nullptr;
    long long* clock = nullptr;
    void* scratch = nullptr;

    explicit Relaxation(Backend& b)
        : backend(b), stream(static_cast<cudaStream_t>(b.context().stream)), previous_step(b.context().device_step)
    {
    }
    ~Relaxation()
    {
        // Callbacks borrow the batch, also on the error path.
        cudaStreamSynchronize(stream);
        backend.context().device_step = previous_step;
        graphs.reset();
        if (side)
            cudaStreamDestroy(side);
        cudaFree(scratch);
        cudaFree(clock);
        cudaFree(left);
        cudaFree(data);
    }
    Relaxation(const Relaxation&) = delete;
    Relaxation& operator=(const Relaxation&) = delete;

    /// Fills @p host with the planes x, force, projection and the energies.
    Control run(const StringMethod& method, const cpu::Frame (&ends)[2], std::vector<double>& host)
    {
        const int n = ends[0].nlocal();
        const int m = method.n_images();
        const int size = n * m;
        const int tiles = (n + width - 1) / width;
        const int blocks = tiles * m;
        const int flat = (size + width - 1) / width;
        const int images = (m + width - 1) / width;
        const size_t plane = 3ULL * size;
        ATV_CUDA_CHECK(device_malloc(&data, (4 * plane + 11ULL * m + 1) * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&left, m * sizeof(int)));
        ATV_CUDA_CHECK(device_malloc(&clock, sizeof(long long)));
        ATV_CUDA_CHECK(cudaMemsetAsync(clock, 0, sizeof(long long), stream));
        ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        batch.prepare(false, stream);
        const Control start{};
        ATV_CUDA_CHECK(cudaMemcpy(batch.device, &start, sizeof(start), cudaMemcpyHostToDevice));
        double* e = data + 4 * plane;
        auto* sums = reinterpret_cast<CompensatedSum*>(e + 2LL * m);
        const Band b{n,
                     m,
                     size,
                     tiles,
                     data,
                     data + plane,
                     data + 2 * plane,
                     data + 3 * plane,
                     e,
                     e + m,
                     e + 10LL * m,
                     e + 11LL * m,
                     left,
                     batch.device,
                     sums,
                     sums + m,
                     sums + 2LL * m,
                     sums + 3LL * m};
        host.resize(3 * plane + m);
        for (int i : {0, m - 1})
        {
            size_t offset = static_cast<size_t>(i) * n;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            {
                std::copy_n(ends[i != 0].span(key).data(), n, host.data() + offset);
                ATV_CUDA_CHECK(cudaMemcpyAsync(b.trial + offset, host.data() + offset, n * sizeof(double),
                                               cudaMemcpyHostToDevice, stream));
                offset += size;
            }
        }
        expand<<<flat, width, 0, stream>>>(b);

        // No MD clock advance for any image.
        backend.context().device_step = clock;
        Frame& f = backend.frame();
        auto evaluate_band = [&](cudaStream_t lane) {
            for (int i = 0; i < m; ++i)
            {
                load<<<tiles, width, 0, lane>>>(f, b, i);
                internal::evaluate_static(backend, lane);
                collect<<<tiles, width, 0, lane>>>(f, b, i);
            }
        };
        evaluate_band(stream);
        internal::require_capturable(method.plan(), "StringMethod");
        size_t reduce = 0;
        size_t scan = 0;
        ATV_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, reduce, b.norm, b.maximum, m, stream));
        ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, scan, b.prefix, b.prefix, m, stream));
        ATV_CUDA_CHECK(device_malloc(&scratch, std::max(reduce, scan)));
        // The loop starts on an evaluated band and leaves an evaluated band.
        graphs.build([&](int) {
            ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            graph_capture::splice_conditional(
                stream, side, cudaGraphCondTypeWhile, [&](Handle h) { enter<<<1, 1, 0, stream>>>(b.state, h); },
                [&](cudaStream_t lane, Handle h) {
                    // Everything behind the energies.
                    ATV_CUDA_CHECK(cudaMemsetAsync(b.norm, 0, 7ULL * m * sizeof(double), lane));
                    tangents<<<blocks, width, 0, lane>>>(b);
                    project<<<blocks, width, 0, lane>>>(b);
                    ATV_CUDA_CHECK(cub::DeviceReduce::Max(scratch, reduce, b.norm, b.maximum, m, lane));
                    advance<<<flat, width, 0, lane>>>(b, method.step());
                    distances<<<blocks, width, 0, lane>>>(b);
                    lengths<<<images, width, 0, lane>>>(b);
                    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(scratch, scan, b.prefix, b.prefix, m, lane));
                    brackets<<<images, width, 0, lane>>>(b);
                    redistribute<<<flat, width, 0, lane>>>(b);
                    evaluate_band(lane);
                    finish<<<1, 1, 0, lane>>>(b, h, method.max_iter(), method.f_tol());
                });
            cudaGraph_t graph = nullptr;
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            return graph;
        });
        ATV_CUDA_CHECK(cudaGetLastError());
        for (BigInt remaining = method.max_iter(); remaining > 0;)
        {
            const auto count = batch.next_chunk(remaining);
            if (!count)
                break;
            ATV_CUDA_CHECK(graphs.launch(stream));
            batch.publish(stream);
            remaining -= count;
        }
        Control control{};
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        ATV_CUDA_CHECK(cudaMemcpy(&control, b.state, sizeof(control), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(host.data(), b.x, plane * sizeof(double), cudaMemcpyDeviceToHost));
        // Force, projection and energy are contiguous.
        ATV_CUDA_CHECK(
            cudaMemcpy(host.data() + plane, b.force, (2 * plane + m) * sizeof(double), cudaMemcpyDeviceToHost));
        return control;
    }
};

} // namespace

StringMethod::StringMethod(int n_images, double step, BigInt max_iter, double f_tol)
    : n_images_(n_images), step_(step), max_iter_(max_iter), f_tol_(f_tol)
{
    cpu::path::internal::validate_string(n_images, step, max_iter, f_tol);
    on(Phase::prepare).add(ZeroForces{}, -1000);
    on(Phase::prepare).add(ZeroEnergy{}, -999);
    on(Phase::prepare).add(ZeroStress{}, -998);
}

void StringMethod::set_convergence(double f_tol)
{
    cpu::path::internal::validate_string(n_images_, step_, max_iter_, f_tol);
    f_tol_ = f_tol;
}

void StringMethod::set_max_iter(BigInt max_iter)
{
    cpu::path::internal::validate_string(n_images_, step_, max_iter, f_tol_);
    max_iter_ = max_iter;
}

void StringMethod::install_defaults()
{
    if (criteria_.empty())
        add_criterion(BandConverged{});
}

void StringMethod::validate_components() const
{
    if (criteria_.size() != 1 || !dynamic_cast<BandConverged*>(criteria_[0]))
    {
        throw std::invalid_argument("cuda::path::StringMethod judges the band by f_tol only. Use "
                                    "cpu::path::StringMethod with other criteria");
    }
    require_force();
    throw_if_missing_neighbor_list_(scan_pending_infra_(), "cuda::path::StringMethod", "Use set_neighbor.");
}

BigInt StringMethod::run(const cpu::Frame& start, const cpu::Frame& end)
{
    ready_ = false;
    mutable_outer_status().reset();
    cpu::path::internal::validate_endpoints(start, end);
    if (n_images_ > INT_MAX / 3 / start.nlocal())
        throw std::invalid_argument("StringMethod: band too large");
    build();
    internal::require_static_schedule(plan(), "StringMethod");
    cpu::Frame work = start;
    try
    {
        setup_pass(work);
        Control control;
        ends_[0] = work;
        ends_[1] = end;
        {
            DispatchGuard guard{*this};
            control = Relaxation(*backend_).run(*this, ends_, band_);
        }
        if (control.failure)
            throw std::domain_error("StringMethod: invalid device evaluation");
        metrics_ = control.metrics;
        publish_verdict_(control.decision);
        teardown_pass(work, false);
        count_ = n_images_;
        ready_ = true;
        return control.completed;
    }
    catch (...)
    {
        ATV::detail::cleanup("cuda::path::StringMethod", [&] { backend_->shutdown(); });
        built_plugins_.clear();
        throw;
    }
}

double StringMethod::energy(int i) const
{
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    if (i < 0 || i >= count_)
        throw std::out_of_range("StringMethod: image index");
    return band_[band_.size() - count_ + i];
}
double StringMethod::max_energy() const
{
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    return *std::max_element(band_.end() - count_, band_.end());
}
void StringMethod::image(int i, cpu::Frame& out) const
{
    const double value = energy(i);
    out = ends_[i == count_ - 1];
    const size_t n = out.nlocal();
    size_t offset = i * n;
    const auto extract = [&](const auto& keys) {
        for (auto key : keys)
        {
            std::copy_n(band_.data() + offset, n, out.span(key).data());
            offset += count_ * n;
        }
    };
    extract(std::array{kAtom_x, kAtom_y, kAtom_z});
    extract(std::array{kAtom_fx, kAtom_fy, kAtom_fz});
    out.meta.get(kEnergy) = value;
}
std::vector<double> StringMethod::projected_force(int i) const
{
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    if (i < 1 || i >= count_ - 1)
        throw std::out_of_range("StringMethod: expected interior image");
    const size_t n = ends_[0].nlocal();
    const size_t size = count_ * n;
    std::vector<double> result(3 * n);
    for (size_t a = 0; a < n; ++a)
    {
        for (size_t d = 0; d < 3; ++d)
            result[3 * a + d] = band_[(6 + d) * size + i * n + a];
    }
    return result;
}
} // namespace ATV::cuda::path
