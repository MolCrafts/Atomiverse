#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/compat/cub/block/block_reduce.cuh"
#include "atomiverse/cuda/device/compat/cublas_v2.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/scf/internal/rt_moments.h"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/rt_td.cuh"

namespace ATV::cuda::scf {
namespace {
using Z = cuDoubleComplex;
constexpr int threads = 256;
struct Control {
    BigInt index;
    int parts;
    int fault;
};

__global__ void initialize(int n, const double* orbitals, Z* c, Z* q,
                           const double* position, double3 kick, Z* f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int nn = n * n;
    if (i >= nn)
        return;
    c[i] = {orbitals[i], 0};
    q[i] = {double(i % n == i / n), 0};
    f[i] = {kick.x * position[i] + kick.y * position[nn + i]
                + kick.z * position[2 * nn + i],
            0};
}

__global__ void diagonal(int n, const double* eps, Z* h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n)
        h[i] = {i % n == i / n ? eps[i / n] : 0., 0};
}

// A tile owns 32 consecutive rows of one column. Eight lanes per row
// partition the density. Both integral streams are contiguous across rows.
__global__ void fock(int n, const double* eri, const double* core, const Z* p,
                     Z* f) {
    __shared__ Z partial[8][32];
    int x = threadIdx.x, y = threadIdx.y, i = blockIdx.x * 32 + x,
        j = blockIdx.y;
    int nn = n * n;
    Z sum{};
    if (i < n) {
        for (int kl = y; kl < nn; kl += 8) {
            int k = kl % n, l = kl / n;
            double direct = eri[i + j * n + kl * nn];
            double exchange = -.5 * eri[i + k * n + (j + l * n) * nn];
            Z weight = p[kl];
            sum.x += (direct + exchange) * weight.x;
            sum.y += exchange * weight.y;
        }
    }
    partial[y][x] = sum;
    __syncthreads();
    if (!y && i < n) {
        sum.x += core[i + j * n];
        for (int lane = 1; lane < 8; ++lane) {
            sum.x += partial[lane][x].x;
            sum.y += partial[lane][x].y;
        }
        f[i + j * n] = sum;
    }
}

struct Maximum {
    __device__ double operator()(double a, double b) const {
        return fmax(a, b);
    }
};

// Dense RHF limits n^4 to INT_MAX, hence n <= 215.
__global__ void scale(int n, const Z* h, double time, Control* control) {
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ Reduce::TempStorage storage;
    int i = threadIdx.x;
    double sum = 0;
    if (i < n)
        for (int j = 0; j < n; ++j) {
            Z z = h[i + j * n];
            sum += hypot(z.x, z.y);
        }
    double norm =
        Reduce(storage).Reduce(isfinite(sum) ? sum : INFINITY, Maximum{});
    if (!i) {
        double count = ceil(2 * time * norm);
        if (!(count <= INT_MAX)) {
            control->fault = 1;
            count = 1;
        }
        control->parts = count > 1 ? int(count) : 1;
    }
}

__device__ Z accumulate(Z& state, Z product, double factor) {
    Z term{factor * product.y, -factor * product.x};
    state.x += term.x;
    state.y += term.y;
    return term;
}

__global__ void add_term(int size, Z* state, Z* product, double time, int order,
                         const Control* control) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size)
        product[i] =
            accumulate(state[i], product[i], time / control->parts / order);
}

// Only the first subdivision has a static launch count. For any remaining
// subdivisions one block owns an entire occupied vector, keeping each
// Taylor term in shared memory without a host read of the Hamiltonian norm.
__global__ void remaining(int n, const Z* h, Z* state, double time,
                          const Control* control) {
    if (control->parts <= 1)
        return;
    __shared__ Z term[threads];
    int row = threadIdx.x, i = row + blockIdx.x * n;
    Z value = row < n ? state[i] : Z{};
    double delta = time / control->parts;
    for (int part = 1; part < control->parts; ++part) {
        Z v = value;
        for (int order = 1; order <= 16; ++order) {
            __syncthreads();
            term[row] = v;
            __syncthreads();
            if (row < n) {
                Z product{};
                for (int k = 0; k < n; ++k) {
                    Z a = h[row + k * n], b = term[k];
                    product.x += a.x * b.x - a.y * b.y;
                    product.y += a.x * b.y + a.y * b.x;
                }
                v = accumulate(value, product, delta / order);
            }
        }
    }
    if (row < n)
        state[i] = value;
}

struct Invariants {
    double x, y, z, electrons, hermiticity, idempotency;
};
struct Combine {
    __device__ Invariants operator()(Invariants a, Invariants b) const {
        return {a.x + b.x,
                a.y + b.y,
                a.z + b.z,
                a.electrons + b.electrons,
                fmax(a.hermiticity, b.hermiticity),
                fmax(a.idempotency, b.idempotency)};
    }
};

__global__ void observe(int n, const Z* p, const Z* d, const Z* square,
                        const double* overlap, const double* r, double3 nuclear,
                        BigInt count, ATV::scf::internal::RTSnapshots layout,
                        Control* control, double* history, Z* snapshots) {
    using Reduce = cub::BlockReduce<Invariants, threads>;
    __shared__ Reduce::TempStorage storage;
    const BigInt index = control->index;
    const BigInt slot = layout.slot(index);
    int nn = n * n;
    Invariants a{};
    for (int i = threadIdx.x; i < nn; i += threads) {
        int j = i / n + i % n * n;
        Z v = p[i];
        if (slot >= 0)
            snapshots[slot * nn + i] = v;
        a = Combine{}(
            a, {v.x * r[i], v.x * r[nn + i], v.x * r[2 * nn + i],
                v.x * overlap[j], hypot(v.x - p[j].x, v.y + p[j].y),
                hypot(square[i].x - 2 * d[i].x, square[i].y - 2 * d[i].y)});
    }
    auto total = Reduce(storage).Reduce(a, Combine{});
    if (!threadIdx.x) {
        double values[] = {nuclear.x - total.x, nuclear.y - total.y,
                           nuclear.z - total.z, total.electrons,
                           total.hermiticity,   total.idempotency};
        for (int k = 0; k < 6; ++k) {
            history[k * count + index] = values[k];
            if (!isfinite(values[k]))
                control->fault = 1;
        }
        ++control->index;
    }
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("RTTDHF cuBLAS error "
                                 + std::to_string(int(status)));
}

struct Propagator {
    const SCFWorkspace& ws;
    cudaStream_t stream;
    const int n = ws.n, nn = n * n, no = ws.n_occ,
              blocks = (nn + threads - 1) / threads;
    cublasHandle_t handle{};
    void* workspace{};
    Z* matrices{};
    double* position{};
    Control* control{};
    Control* host{};
    GraphRing graph;

    ~Propagator() {
        graph.reset();
        if (handle)
            cublasDestroy(handle);
        if (workspace)
            cudaFree(workspace);
        if (matrices)
            cudaFree(matrices);
        if (position)
            cudaFree(position);
        if (control)
            cudaFree(control);
        if (host)
            cudaFreeHost(host);
    }

    void product(Z* out, const Z* a, const Z* b, int cols, int inner,
                 cublasOperation_t left = CUBLAS_OP_N,
                 cublasOperation_t right = CUBLAS_OP_N, double factor = 1) {
        const Z alpha{factor, 0}, beta{};
        check_blas(cublasZgemm(handle, left, right, n, cols, inner, &alpha, a,
                               n, b, n, &beta, out, n));
    }

    ATV::scf::RTTrajectory run(const internal::RTMoments& moments, double dt,
                               BigInt steps, double3 kick, bool frozen,
                               BigInt stride) {
        if (n <= 0 || n > threads || no <= 0 || no > n
            || moments.position.size() != 3u * nn)
            throw std::invalid_argument(
                "RTTDHF inconsistent RHF basis or occupation");
        const ATV::scf::internal::RTSnapshots layout{steps, stride};
        const BigInt count = steps + 2, saved = layout.size();
        constexpr size_t limit = std::numeric_limits<size_t>::max() / 2;
        if (count > limit / (6 * sizeof(double))
            || saved > (limit - sizeof(Control)) / (nn * sizeof(Z)))
            throw std::length_error("RTTDHF output too large");
        const size_t bytes = sizeof(Control) + saved * nn * sizeof(Z)
                             + 6 * count * sizeof(double);
        ATV_CUDA_CHECK(device_malloc(&control, bytes));
        ATV_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&host), bytes));
        ATV_CUDA_CHECK(cudaMemsetAsync(control, 0, sizeof(Control), stream));
        auto* snapshots = reinterpret_cast<Z*>(control + 1);
        auto* history = reinterpret_cast<double*>(snapshots + saved * nn);
        ATV_CUDA_CHECK(device_malloc(&position, 3 * nn * sizeof(double)));
        ATV_CUDA_CHECK(cudaMemcpyAsync(position, moments.position.data(),
                                       3 * nn * sizeof(double),
                                       cudaMemcpyHostToDevice, stream));
        ATV_CUDA_CHECK(device_malloc(&matrices, 11 * nn * sizeof(Z)));
        Z *c = matrices, *q = c + nn, *half = q + nn, *p = half + nn,
          *f = p + nn, *h = f + nn, *work = h + nn, *term = work + nn,
          *next = term + nn, *d = next + nn, *square = d + nn;
        check_blas(cublasCreate(&handle));
        check_blas(cublasSetStream(handle, stream));
#ifndef ATV_GPU_HIP
        constexpr size_t capacity = 4 * 1024 * 1024;
        ATV_CUDA_CHECK(device_malloc(&workspace, capacity));
        check_blas(cublasSetWorkspace(handle, workspace, capacity));
#endif
        auto transform = [&] {
            product(work, f, c, n, n);
            product(h, c, work, n, n, CUBLAS_OP_C);
        };
        auto density = [&](Z* state) {
            product(work, c, state, no, n);
            product(p, work, work, n, no, CUBLAS_OP_N, CUBLAS_OP_C, 2);
        };
        auto action = [&](Z* state, double time) {
            scale<<<1, threads, 0, stream>>>(n, h, time, control);
            ATV_CUDA_CHECK(cudaMemcpyAsync(term, state, n * no * sizeof(Z),
                                           cudaMemcpyDeviceToDevice, stream));
            for (int j = 1; j <= 16; ++j) {
                product(next, h, term, no, n);
                add_term<<<blocks, threads, 0, stream>>>(n * no, state, next,
                                                         time, j, control);
                std::swap(term, next);
            }
            remaining<<<no, threads, 0, stream>>>(n, h, state, time, control);
        };
        const auto& mu = moments.nuclear;
        auto sample = [&] {
            density(q);
            product(d, q, q, n, no, CUBLAS_OP_N, CUBLAS_OP_C, 2);
            product(square, d, d, n, n);
            observe<<<1, threads, 0, stream>>>(
                n, p, d, square, ws.S, position, {mu[0], mu[1], mu[2]}, count,
                layout, control, history, snapshots);
        };
        auto rebuild = [&] {
            fock<<<dim3((n + 31) / 32, n), dim3(32, 8), 0, stream>>>(
                n, ws.ERI, ws.Hcore, p, f);
            transform();
        };
        initialize<<<blocks, threads, 0, stream>>>(n, ws.C, c, q, position,
                                                   kick, f);
        sample();
        transform();
        action(q, 1.);
        sample();
        if (frozen)
            diagonal<<<blocks, threads, 0, stream>>>(n, ws.eig, h);

        cudaGraph_t captured{};
        ATV_CUDA_CHECK(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            if (!frozen) {
                rebuild();
                ATV_CUDA_CHECK(cudaMemcpyAsync(half, q, n * no * sizeof(Z),
                                               cudaMemcpyDeviceToDevice,
                                               stream));
                action(half, dt * .5);
                density(half);
                rebuild();
            }
            action(q, dt);
            sample();
        } catch (...) {
            cudaStreamEndCapture(stream, &captured);
            if (captured)
                cudaGraphDestroy(captured);
            throw;
        }
        ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        try {
            graph.instantiate(captured);
        } catch (...) {
            cudaGraphDestroy(captured);
            throw;
        }
        ATV_CUDA_CHECK(cudaGraphDestroy(captured));
        for (BigInt i = 0; i < steps; ++i)
            ATV_CUDA_CHECK(graph.launch(stream));

        ATV_CUDA_CHECK(cudaMemcpyAsync(host, control, bytes,
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (host->fault || host->index != count)
            throw std::runtime_error(
                "RTTDHF invalid propagation or exponential scaling overflow");
        ATV::scf::RTTrajectory trace{n, {}};
        trace.samples.resize(count);
        const auto* densities = reinterpret_cast<const Z*>(host + 1);
        const auto* data =
            reinterpret_cast<const double*>(densities + saved * nn);
        for (BigInt i = 0; i < count; ++i) {
            auto& s = trace.samples[i];
            s.time = i ? (i - 1) * dt : 0;
            for (int a = 0; a < 3; ++a)
                s.dipole[a] = data[a * count + i];
            s.electrons = data[3 * count + i];
            s.hermiticity = data[4 * count + i];
            s.idempotency = data[5 * count + i];
            if (const BigInt slot = layout.slot(i); slot >= 0) {
                const auto* snapshot = densities + slot * nn;
                s.density.reserve(nn);
                for (int j = 0; j < nn; ++j)
                    s.density.emplace_back(snapshot[j].x, snapshot[j].y);
            }
        }
        return trace;
    }
};
} // namespace

RTTDHF::RTTDHF(RHF& reference, double timestep, BigInt steps,
               std::array<double, 3> kick, bool frozen, BigInt stride)
    : reference_(reference), dt_(timestep), steps_(steps), kick_(kick),
      frozen_(frozen), stride_(stride) {
    ATV::scf::internal::validate_impulse(dt_, steps_, kick_, stride_);
}

ATV::scf::RTTrajectory RTTDHF::run(cpu::Frame& frame) const {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(
            frame, "electronic",
            [this](cpu::Frame& native) { return run(native); });
    if (reference_.level_shift != 0)
        throw std::invalid_argument(
            "RTTDHF requires unshifted canonical orbitals");
    const internal::RTMoments moments(frame, reference_.basis,
                                      reference_.charge);
    ATV::scf::RTTrajectory result;
    reference_.run_(frame, [&](const SCFWorkspace& ws, void* stream) {
        result = Propagator{ws, static_cast<cudaStream_t>(stream)}.run(
            moments, dt_, steps_, {kick_[0], kick_[1], kick_[2]}, frozen_,
            stride_);
    });
    return result;
}
} // namespace ATV::cuda::scf
