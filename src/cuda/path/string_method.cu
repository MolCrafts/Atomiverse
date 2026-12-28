#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/path/internal/string_surface.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/path/string_method.cuh"
#include <climits>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

namespace ATV::cuda::path {
namespace {
constexpr int width = 256;
using Handle = cudaGraphConditionalHandle;
using Control = minimizer::internal::State;
constexpr BigInt chunk = minimizer::internal::TraceBlock::capacity;
using ATV::path::internal::CompensatedSum;
struct Band {
    int n, m, size, tiles;
    double *x, *trial, *force, *p, *energy, *norm, *fraction, *maximum;
    int* left;
    Control* state;
    CompensatedSum *chord, *dot, *arc, *prefix;
    double coupling;
};

// One tile covers consecutive atoms of one image. Only block sums contend.
__device__ void accumulate(double value, double* out) {
    using Reduce = cub::BlockReduce<double, width>;
    __shared__ typename Reduce::TempStorage temp;
    double sum = Reduce(temp).Sum(value);
    if (threadIdx.x == 0)
        atomicAdd(out, sum);
    __syncthreads();
}
// The atomic returns the preceding sum, so each tile can recover the
// rounding error of its own addition without ordering tiles.
__device__ void accumulate(double value, CompensatedSum* out) {
    using Reduce = cub::BlockReduce<CompensatedSum, width>;
    __shared__ typename Reduce::TempStorage temp;
    auto sum = Reduce(temp).Sum(CompensatedSum{value, 0});
    if (threadIdx.x == 0) {
        double previous = atomicAdd(&out->high, sum.high);
        auto addition =
            CompensatedSum{previous, 0} + CompensatedSum{sum.high, 0};
        atomicAdd(&out->low, addition.low + sum.low);
    }
    __syncthreads();
}
__device__ int atom(Band b) {
    return (blockIdx.x % b.tiles) * width + threadIdx.x;
}
__global__ void expand(Band b) {
    int j = blockIdx.x * width + threadIdx.x;
    if (j >= b.size)
        return;
    int i = j / b.n;
    double t = double(i) / (b.m - 1);
    for (int k = j; k < 3 * b.size; k += b.size) {
        int a = k - i * b.n;
        b.x[k] = fma(1 - t, b.trial[a], t * b.trial[a + b.size - b.n]);
    }
}
__global__ void evaluate(Band b, bool well, bool final) {
    int i = blockIdx.x / b.tiles, a = atom(b);
    double energy = 0, c2 = 0, fc = 0;
    if (a < b.n) {
        int j = i * b.n + a;
        using namespace ATV::path::internal;
        auto v = well
                     ? double_well(b.x + j - a, b.x + j - a + b.size,
                                   b.x + j - a + 2 * b.size, a, b.n, b.coupling)
                     : muller_brown(b.x[j], b.x[j + b.size]);
        energy = v.energy;
        double f[] = {v.fx, v.fy, v.fz};
        if (!isfinite(energy) || !isfinite(v.fx) || !isfinite(v.fy)
            || !isfinite(v.fz))
            atomicExch(&b.state->failure, 1);
        for (int d = 0; d < 3; ++d) {
            int k = j + d * b.size;
            b.force[k] = f[d];
            if (!final && i && i + 1 < b.m) {
                double c = b.x[k + b.n] - b.x[k - b.n];
                b.p[k] = c;
                c2 = fma(c, c, c2);
                fc = fma(c, f[d], fc);
            }
        }
    }
    accumulate(energy, b.energy + i);
    if (!final) {
        accumulate(c2, b.chord + i);
        accumulate(fc, b.dot + i);
    }
}
__global__ void project(Band b) {
    int i = blockIdx.x / b.tiles, a = atom(b);
    if (!i || i == b.m - 1)
        return;
    double p2 = 0;
    if (a < b.n) {
        double chord = b.chord[i].high + b.chord[i].low;
        double dot = b.dot[i].high + b.dot[i].low;
        double factor = chord > 0 ? dot / chord : 0;
        for (int k = i * b.n + a; k < 3 * b.size; k += b.size) {
            double v = fma(-factor, b.p[k], b.force[k]);
            b.p[k] = v;
            p2 = fma(v, v, p2);
        }
    }
    accumulate(p2, b.norm + i);
}
__global__ void advance(Band b, double step) {
    int j = blockIdx.x * width + threadIdx.x;
    if (j >= b.size)
        return;
    int i = j / b.n;
    if (!i || i == b.m - 1)
        return;
    double c = sqrt(b.chord[i].high + b.chord[i].low), p = sqrt(b.norm[i]);
    if (!isfinite(c) || !isfinite(p))
        atomicExch(&b.state->failure, 1);
    double scale = p > 0 && c > 0 ? fmin(step, 0.25 * c / p) : step;
    for (int k = j; k < 3 * b.size; k += b.size)
        b.trial[k] = fma(scale, b.p[k], b.x[k]);
}
__global__ void distances(Band b) {
    int i = blockIdx.x / b.tiles, a = atom(b);
    if (!i)
        return;
    double r2 = 0;
    if (a < b.n)
        for (int k = i * b.n + a; k < 3 * b.size; k += b.size) {
            double delta = b.trial[k] - b.trial[k - b.n];
            r2 = fma(delta, delta, r2);
        }
    accumulate(r2, b.arc + i);
}
__global__ void lengths(Band b) {
    int i = blockIdx.x * width + threadIdx.x;
    if (i < b.m)
        b.prefix[i] = {sqrt(b.arc[i].high + b.arc[i].low), 0};
}
__global__ void brackets(Band b) {
    int i = blockIdx.x * width + threadIdx.x;
    if (!i || i >= b.m - 1)
        return;
    double total = b.prefix[b.m - 1].high,
           target = total * (double(i) / (b.m - 1));
    int lo = 0, hi = b.m - 1;
    while (hi - lo > 1) {
        int mid = lo + (hi - lo) / 2;
        if (b.prefix[mid].high < target)
            lo = mid;
        else
            hi = mid;
    }
    double span = b.prefix[hi].high - b.prefix[lo].high;
    b.left[i] = total > 0 ? lo : i;
    b.fraction[i] = span > 0 ? (target - b.prefix[lo].high) / span : 0;
}
__global__ void redistribute(Band b) {
    int j = blockIdx.x * width + threadIdx.x;
    if (j >= b.size)
        return;
    int i = j / b.n;
    if (!i || i == b.m - 1)
        return;
    double t = b.fraction[i];
    for (int k = j; k < 3 * b.size; k += b.size) {
        int l = k + (b.left[i] - i) * b.n;
        b.x[k] = fma(1 - t, b.trial[l], t * b.trial[l + b.n]);
    }
}
__global__ void enter(Control* s, Handle h) {
    cudaGraphSetConditional(h, s->enabled);
}
__global__ void finish(Band b, Handle h, BigInt budget, double tol) {
    auto& s = *b.state;
    ++s.completed;
    if (!isfinite(b.prefix[b.m - 1].high))
        s.failure = 1;
    s.enabled = !s.failure && s.completed < budget && !(sqrt(*b.maximum) < tol);
    cudaGraphSetConditional(h, s.enabled && s.completed % chunk != 0);
}

} // namespace

struct StringMethod::Workspace {
    // All scalar arguments captured by the graph, plus the allocation shape.
    int device, atoms, images;
    bool well;
    double step, tolerance, coupling;
    BigInt budget;

    minimizer::internal::Batch batch;
    GraphRing graphs;
    cudaStream_t stream = nullptr, side = nullptr;
    double* data = nullptr;
    int* left = nullptr;
    void* scratch = nullptr;
    ~Workspace() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (side)
            cudaStreamDestroy(side);
        cudaFree(scratch);
        cudaFree(left);
        cudaFree(data);
    }
};

BigInt StringMethod::run(const cpu::Frame& start, const cpu::Frame& end) {
    ready_ = false;
    const int n = start.nlocal(), m = n_images;
    if (n > 0 && m > INT_MAX / 3 / n)
        throw std::invalid_argument("StringMethod: band too large");
    validate_endpoints_(start, end);
    if (!double_well_ && n != 1)
        throw std::invalid_argument("Müller–Brown requires one particle");
    int device;
    ATV_CUDA_CHECK(cudaGetDevice(&device));
    // Check out the cache until retrieval succeeds. Copies never run the
    // same executable concurrently, and a failed run retires its workspace.
    auto cache = std::move(workspace_);
    const bool reuse = cache && cache.use_count() == 1
                       && cache->device == device && cache->atoms == n
                       && cache->images == m && cache->well == double_well_
                       && cache->coupling == coupling_ && cache->step == step
                       && cache->budget == max_iter
                       && cache->tolerance == f_tol;
    if (!reuse) {
        cache.reset();
        cache.reset(new Workspace{device, n, m, double_well_, step, f_tol,
                                  coupling_, max_iter},
                    [](Workspace* old) {
                        int current = old->device;
                        cudaGetDevice(&current);
                        if (current != old->device)
                            cudaSetDevice(old->device);
                        delete old;
                        cudaSetDevice(current);
                    });
    }
    auto& w = *cache;
    if (!reuse) {
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
        ATV_CUDA_CHECK(
            cudaStreamCreateWithFlags(&w.side, cudaStreamNonBlocking));
        w.batch.prepare(false, w.stream);
    } else {
        w.batch.restart();
    }
    auto stream = w.stream;
    Control control{};
    ATV_CUDA_CHECK(cudaMemcpyAsync(w.batch.device, &control, sizeof(control),
                                   cudaMemcpyHostToDevice, stream));
    const int size = n * m, tiles = (n + width - 1) / width, blocks = tiles * m,
              flat = (size + width - 1) / width,
              images = (m + width - 1) / width;
    const size_t plane = 3ULL * size;
    if (!reuse) {
        ATV_CUDA_CHECK(device_malloc(&w.data, (4 * plane + 11ULL * m + 1)
                                                  * sizeof(double)));
        ATV_CUDA_CHECK(device_malloc(&w.left, m * sizeof(int)));
    }
    auto x = w.data, e = x + 4 * plane;
    auto sums = reinterpret_cast<CompensatedSum*>(e + 2LL * m);
    Band b{n,
           m,
           size,
           tiles,
           x,
           x + plane,
           x + 2 * plane,
           x + 3 * plane,
           e,
           e + m,
           e + 10LL * m,
           e + 11LL * m,
           w.left,
           w.batch.device,
           sums,
           sums + m,
           sums + 2LL * m,
           sums + 3LL * m,
           coupling_};
    images_ = {start, end};
    count_ = m;
    auto& host = band_;
    host.resize(3 * plane + m + 1);
    for (int i : {0, m - 1}) {
        int offset = i * n;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            std::copy_n(images_[i != 0].span(key).data(), n,
                        host.data() + offset);
            ATV_CUDA_CHECK(cudaMemcpyAsync(
                b.trial + offset, host.data() + offset, n * sizeof(double),
                cudaMemcpyHostToDevice, stream));
            offset += size;
        }
    }
    expand<<<flat, width, 0, stream>>>(b);
    if (!reuse) {
        size_t reduce = 0, scan = 0;
        ATV_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, reduce, b.norm,
                                              b.maximum, m, stream));
        ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, scan, b.prefix,
                                                     b.prefix, m, stream));
        ATV_CUDA_CHECK(device_malloc(&w.scratch, std::max(reduce, scan)));
        w.graphs.build([&](int) {
            ATV_CUDA_CHECK(cudaStreamBeginCapture(
                stream, cudaStreamCaptureModeThreadLocal));
            graph_capture::splice_conditional(
                stream, w.side, cudaGraphCondTypeWhile,
                [&](Handle h) { enter<<<1, 1, 0, stream>>>(b.state, h); },
                [&](cudaStream_t lane, Handle h) {
                    ATV_CUDA_CHECK(
                        cudaMemsetAsync(e, 0, 8ULL * m * sizeof(double), lane));
                    evaluate<<<blocks, width, 0, lane>>>(b, double_well_,
                                                         false);
                    project<<<blocks, width, 0, lane>>>(b);
                    ATV_CUDA_CHECK(cub::DeviceReduce::Max(
                        w.scratch, reduce, b.norm, b.maximum, m, lane));
                    advance<<<flat, width, 0, lane>>>(b, step);
                    distances<<<blocks, width, 0, lane>>>(b);
                    lengths<<<images, width, 0, lane>>>(b);
                    ATV_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
                        w.scratch, scan, b.prefix, b.prefix, m, lane));
                    brackets<<<images, width, 0, lane>>>(b);
                    redistribute<<<flat, width, 0, lane>>>(b);
                    finish<<<1, 1, 0, lane>>>(b, h, max_iter, f_tol);
                });
            cudaGraph_t graph;
            ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            return graph;
        });
    }
    for (BigInt remaining = max_iter; remaining > 0;) {
        auto count = w.batch.next_chunk(remaining);
        if (!count)
            break;
        ATV_CUDA_CHECK(w.graphs.launch(stream));
        w.batch.publish(stream);
        remaining -= count;
    }
    ATV_CUDA_CHECK(cudaMemsetAsync(e, 0, m * sizeof(double), stream));
    evaluate<<<blocks, width, 0, stream>>>(b, double_well_, true);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    ATV_CUDA_CHECK(
        cudaMemcpy(&control, b.state, sizeof(control), cudaMemcpyDeviceToHost));
    if (control.failure)
        throw std::runtime_error("StringMethod: nonfinite device update");
    ATV_CUDA_CHECK(cudaMemcpy(host.data(), x, plane * sizeof(double),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(host.data() + plane, b.force,
                              (2 * plane + m) * sizeof(double),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(&host.back(), b.maximum, sizeof(double),
                              cudaMemcpyDeviceToHost));
    for (int i = 0; i < m; ++i)
        if (!std::isfinite(host[3 * plane + i]))
            throw std::runtime_error("StringMethod: nonfinite energy");
    converged_ = std::sqrt(host.back()) < f_tol;
    workspace_ = std::move(cache);
    ready_ = true;
    return control.completed;
}

double StringMethod::energy(int i) const {
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    if (i < 0 || i >= count_)
        throw std::out_of_range("StringMethod: image index");
    return band_[band_.size() - 1 - count_ + i];
}
double StringMethod::max_energy() const {
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    return *std::max_element(band_.end() - 1 - count_, band_.end() - 1);
}
void StringMethod::image(int i, cpu::Frame& out) const {
    const double value = energy(i);
    out = images_[i == count_ - 1];
    const int n = out.nlocal();
    size_t offset = i * n;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_fx, kAtom_fy, kAtom_fz}) {
        std::copy_n(band_.data() + offset, n, out.span(key).data());
        offset += count_ * n;
    }
    out.meta.get(kEnergy) = value;
}
std::vector<double> StringMethod::projected_force(int i) const {
    if (!ready_)
        throw std::runtime_error("StringMethod: run first");
    if (i < 1 || i >= count_ - 1)
        throw std::out_of_range("StringMethod: expected interior image");
    const int n = images_.front().nlocal();
    const size_t size = count_ * n;
    std::vector<double> result(3 * n);
    for (int a = 0; a < n; ++a)
        for (int d = 0; d < 3; ++d)
            result[3 * a + d] = band_[(6 + d) * size + i * n + a];
    return result;
}
} // namespace ATV::cuda::path
