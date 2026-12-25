/// @file cuda/scf/fci.cu
/// @brief Full-space Slater–Condon matrix and device-resident RHF full CI.
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/fci.cuh"
#include "atomiverse/cuda/scf/internal/fci_device.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include <cmath>
#include <cub/block/block_reduce.cuh>
#include <exception>
#include <stdexcept>

namespace ATV::cuda::scf::internal {
struct FciPacket {
    double one, energy, minus_energy, reference, correlation, residual, norm2,
        alpha, beta;
    int changed, converged, failed;
};

struct Rotation {
    int p, q;
    double c, s;
};

namespace {
constexpr int threads = 256;
constexpr int small_limit = 215;

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("CUDA FCI: cuBLAS failed: "
                                 + std::to_string(status));
}

// Join the two spin strings into one ordered list of spin orbitals.
// A substitution crosses exactly the occupied bits strictly between its ends.
__device__ int parity(unsigned state, int p, int q) {
    const unsigned between = ((1u << max(p, q)) - 1) & ~((2u << min(p, q)) - 1);
    return (__popc(state & between) & 1) ? -1 : 1;
}

struct Integrals {
    int m;
    const double *h, *g, *nuclear;

    __device__ double eri(int p, int r, int q, int t) const {
        return g[p % m + m * (r % m + m * (q % m + m * (t % m)))];
    }

    __device__ double element(unsigned a, unsigned b) const {
        unsigned holes = a & ~b, parts = b & ~a;
        int rank = __popc(holes);
        if (rank > 2)
            return 0;
        if (!rank) {
            double value = *nuclear;
            while (a) {
                int i = __ffs(a) - 1;
                a &= a - 1;
                value += h[(i % m) * (m + 1)];
                for (unsigned rest = a; rest; rest &= rest - 1) {
                    int j = __ffs(rest) - 1;
                    value += eri(i, i, j, j);
                    if (i / m == j / m)
                        value -= eri(i, j, j, i);
                }
            }
            return value;
        }
        int p = __ffs(holes) - 1, r = __ffs(parts) - 1;
        int sign = parity(a, p, r);
        if (rank == 2) {
            int q = __ffs(holes & (holes - 1)) - 1,
                t = __ffs(parts & (parts - 1)) - 1;
            sign *= parity(a ^ (1u << p) ^ (1u << r), q, t);
            return sign
                   * (eri(p, r, q, t)
                      - (p / m == q / m ? eri(p, t, q, r) : 0.0));
        }
        double value = h[p % m + m * (r % m)];
        for (unsigned rest = a & b; rest; rest &= rest - 1) {
            int j = __ffs(rest) - 1;
            value += eri(p, r, j, j);
            if (j / m == p / m)
                value -= eri(p, j, j, r);
        }
        return sign * value;
    }
};

__global__ void assemble(Integrals ints, const std::uint64_t* masks, int count,
                         double* H) {
    int j = blockIdx.y, i = j + blockIdx.x * blockDim.x + threadIdx.x;
    int d = count * count;
    if (i >= d)
        return;
    unsigned a = masks[i / count] | (masks[i % count] << ints.m);
    unsigned b = masks[j / count] | (masks[j % count] << ints.m);
    double v = ints.element(a, b);
    H[i + d * j] = v;
    if (i != j)
        H[j + d * i] = v;
}

__global__ void initialize(double* vectors, int d, FciPacket* packet) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d * d)
        vectors[i] = (i % (d + 1) == 0);
    if (!i)
        packet->one = 1;
}

// Circle schedule: fix the last index, rotate all others modulo the odd
// ring size. An odd order has a dummy fixed index.
__global__ void pivots(const double* A, Rotation* pairs, int d, int round,
                       FciPacket* status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int ring = d + (d & 1) - 1;
    if (status->converged || i > ring / 2)
        return;
    int p = (round + i) % ring, q = i ? (round + ring - i) % ring : ring;
    double b = q < d ? A[p + d * q] : 0;
    Rotation rot{p, q, 1, 0};
    if (!isfinite(b))
        atomicExch(&status->failed, 1);
    if (fabs(b) > 1e-14) {
        double delta = 0.5 * (A[q + d * q] - A[p + d * p]);
        double t = b / (delta + copysign(hypot(delta, b), delta));
        rot.c = rsqrt(1 + t * t);
        rot.s = t * rot.c;
        atomicExch(&status->changed, 1);
    }
    pairs[i] = rot;
}

template <bool right>
__global__ void rotate(double* A, double* V, const Rotation* pairs, int d,
                       const FciPacket* status) {
    if (status->converged)
        return;
    Rotation r = pairs[blockIdx.y];
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (r.s == 0 || i >= d)
        return;
    int x = right ? i + d * r.p : r.p + d * i;
    int y = right ? i + d * r.q : r.q + d * i;
    double a = A[x], b = A[y];
    A[x] = r.c * a - r.s * b;
    A[y] = r.s * a + r.c * b;
    if constexpr (right) {
        a = V[x];
        b = V[y];
        V[x] = r.c * a - r.s * b;
        V[y] = r.s * a + r.c * b;
    }
}

__global__ void finish_sweep(FciPacket* status) {
    if (!status->changed)
        status->converged = 1;
    status->changed = 0;
}

struct Root {
    double value;
    int column;
    __device__ Root operator()(Root a, Root b) const {
        return a.value <= b.value ? a : b;
    }
};

__global__ void ground_state(const double* values, int stride, const double* V,
                             int d, const int* info, double* vector,
                             FciPacket* packet) {
    using Reduce = cub::BlockReduce<Root, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    __shared__ int column;
    Root best{INFINITY, 0};
    for (int i = threadIdx.x; i < d; i += threads) {
        double e = values[i * stride];
        if (!isfinite(e))
            atomicExch(&packet->failed, 1);
        if (e < best.value)
            best = {e, i};
    }
    Root root = Reduce(scratch).Reduce(best, Root{});
    if (!threadIdx.x) {
        if (info)
            packet->converged = info[0] == 0 && info[1] == 0;
        column = root.column;
        packet->energy = root.value;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += threads)
        vector[i] = V[i + d * column];
}

struct Population {
    double norm2, alpha, beta;
    __device__ Population operator+(Population b) const {
        return {norm2 + b.norm2, alpha + b.alpha, beta + b.beta};
    }
};

__global__ void diagnostics(const double* vector, const std::uint64_t* masks,
                            int count, const SystemScalars* scalars,
                            double* residual, FciPacket* packet) {
    using Reduce = cub::BlockReduce<Population, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    Population local{};
    for (int i = threadIdx.x; i < count * count; i += threads) {
        double c = vector[i], w = c * c;
        residual[i] = c;
        local = local
                + Population{w, w * __popcll(masks[i / count]),
                             w * __popcll(masks[i % count])};
    }
    auto sum = Reduce(scratch).Sum(local);
    if (!threadIdx.x) {
        packet->norm2 = sum.norm2;
        packet->alpha = sum.alpha / sum.norm2;
        packet->beta = sum.beta / sum.norm2;
        packet->reference = scalars->energy / units::kHartreeInEv;
        packet->correlation = packet->energy - packet->reference;
        // beta for symv: Hc - Ec.
        packet->minus_energy = -packet->energy;
    }
}
} // namespace

FCIDevice::~FCIDevice() {
    solver_.destroy(ctx_, ci_);
    if (blas_)
        cublasDestroy(blas_);
    cudaFree(ci_.H);
    cudaFree(ci_.C);
    cudaFree(ci_.eig);
    cudaFree(first_);
    cudaFree(second_);
    cudaFree(h_);
    cudaFree(masks_);
    cudaFree(work_);
    cudaFree(vector_);
    cudaFree(residual_);
    cudaFree(rotations_);
    cudaFree(packet_);
    if (host_)
        cudaFreeHost(host_);
}

void FCIDevice::prepare_device_(const SCFWorkspace& ws, cuda::Context&,
                                cuda::Frame& frame, bool) {
    orbitals_ = ws.n;
    occupied_ = ws.n_occ;
    const int d = cpu::scf::ci_dimension(ws.n, occupied_, occupied_);
    if (!ws.C || !ws.Hcore || !ws.ERI || !ws.d_V_nuc || !frame.scalars)
        throw std::invalid_argument(
            "CUDA FCI: missing RHF integrals or orbitals");
    auto masks = cpu::scf::enumerate_strings(ws.n, occupied_);
    strings_ = masks.size();
    auto stream = static_cast<cudaStream_t>(ctx_.stream);
    ATV_CUDA_CHECK(device_malloc(&masks_, strings_ * sizeof(*masks_)));
    ATV_CUDA_CHECK(cudaMemcpyAsync(masks_, masks.data(),
                                   strings_ * sizeof(*masks_),
                                   cudaMemcpyHostToDevice, stream));
    const int n2 = ws.n * ws.n;
    ci_.n = d;
    ATV_CUDA_CHECK(device_malloc(&first_, n2 * n2 * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&second_, n2 * n2 * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&h_, n2 * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&ci_.H, d * d * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&ci_.C, d * d * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&vector_, d * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&residual_, d * sizeof(double)));
    ATV_CUDA_CHECK(device_malloc(&packet_, sizeof(FciPacket)));
    ATV_CUDA_CHECK(cudaMallocHost(&host_, sizeof(FciPacket)));
    check_blas(cublasCreate(&blas_));
    check_blas(cublasSetStream(blas_, stream));
    if (d <= small_limit) {
        ATV_CUDA_CHECK(device_malloc(&ci_.eig, d * sizeof(double)));
        solver_.build(ctx_, ci_);
    } else {
        ATV_CUDA_CHECK(device_malloc(&work_, d * d * sizeof(double)));
        ATV_CUDA_CHECK(
            device_malloc(&rotations_, ((d + 1) / 2) * sizeof(Rotation)));
    }
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void FCIDevice::evaluate_device_(const SCFWorkspace& ws, cuda::Context&,
                                 cuda::Frame& frame, bool) {
    auto stream = static_cast<cudaStream_t>(ctx_.stream);
    int m = orbitals_, m3 = m * m * m, d = ci_.n;
    ATV_CUDA_CHECK(cudaMemsetAsync(packet_, 0, sizeof(FciPacket), stream));
    initialize<<<(d * d + threads - 1) / threads, threads, 0, stream>>>(
        ci_.C, d, packet_);
    double one = 1, zero = 0;
    check_blas(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one,
                           ws.Hcore, m, ws.C, m, &zero, first_, m));
    check_blas(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m, m, m, &one, ws.C,
                           m, first_, m, &zero, h_, m));
    const double* input = ws.ERI;
    for (int axis = 0; axis < 4; ++axis) {
        double* output = axis % 2 ? second_ : first_;
        check_blas(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m3, m, m, &one,
                               input, m, ws.C, m, &zero, output, m3));
        input = output;
    }
    int blocks = (d + threads - 1) / threads;
    assemble<<<dim3(blocks, d), threads, 0, stream>>>(
        {m, h_, input, ws.d_V_nuc}, masks_, strings_, ci_.H);
    const int* info = nullptr;
    if (d <= small_limit) {
        info = solver_.enqueue(ctx_, ci_);
    } else {
        ATV_CUDA_CHECK(cudaMemcpyAsync(work_, ci_.H, d * d * sizeof(double),
                                       cudaMemcpyDeviceToDevice, stream));
        int pairs = (d + 1) / 2;
        dim3 grid(blocks, pairs);
        for (int sweep = 0; sweep < 32; ++sweep) {
            for (int round = 0; round < 2 * pairs - 1; ++round) {
                pivots<<<(pairs + threads - 1) / threads, threads, 0, stream>>>(
                    work_, rotations_, d, round, packet_);
                rotate<true><<<grid, threads, 0, stream>>>(
                    work_, ci_.C, rotations_, d, packet_);
                rotate<false><<<grid, threads, 0, stream>>>(
                    work_, ci_.C, rotations_, d, packet_);
            }
            finish_sweep<<<1, 1, 0, stream>>>(packet_);
        }
    }
    ground_state<<<1, threads, 0, stream>>>(info ? ci_.eig : work_,
                                            info ? 1 : d + 1, ci_.C, d, info,
                                            vector_, packet_);
    diagnostics<<<1, threads, 0, stream>>>(vector_, masks_, strings_,
                                           frame.scalars, residual_, packet_);
    ATV_CUDA_CHECK(cudaGetLastError());
    check_blas(cublasSetPointerMode(blas_, CUBLAS_POINTER_MODE_DEVICE));
    check_blas(cublasDsymv(blas_, CUBLAS_FILL_MODE_LOWER, d, &packet_->one,
                           ci_.H, d, vector_, 1, &packet_->minus_energy,
                           residual_, 1));
    check_blas(cublasDnrm2(blas_, d, residual_, 1, &packet_->residual));
}

double FCIDevice::retrieve_result_(cuda::Context&) {
    auto stream = static_cast<cudaStream_t>(ctx_.stream);
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_, packet_, sizeof(FciPacket),
                                   cudaMemcpyDeviceToHost, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto& p = *host_;
    const double residual = p.residual / std::sqrt(p.norm2);
    ATV_INFO_CAT("scf",
                 "CUDA FCI M={} D={} sector=({},{}) traces=({:.16g},{:.16g}) "
                 "residual={:.16g} Ha",
                 orbitals_, ci_.n, occupied_, occupied_, p.alpha, p.beta,
                 residual);
    if (!p.converged || p.failed)
        throw std::runtime_error(
            "CUDA FCI: eigensolver failed or exhausted sweeps");
    if (!(std::isfinite(p.correlation) && std::abs(p.norm2 - 1) <= 1e-10
          && residual <= 1e-10 && std::abs(p.alpha - occupied_) <= 1e-10
          && std::abs(p.beta - occupied_) <= 1e-10))
        throw std::runtime_error("CUDA FCI: invalid ground state");
    if (ci_.n == 1 && std::abs(p.correlation) > 1e-10)
        throw std::runtime_error(
            "CUDA FCI: single determinant differs from RHF");
    result = ci_.n == 1 ? cpu::scf::FCIResult{p.reference, 0}
                        : cpu::scf::FCIResult{p.energy, p.correlation};
    return p.reference;
}
} // namespace ATV::cuda::scf::internal

namespace ATV::cuda::scf {
cpu::scf::FCIResult FCI<RHF>::run(cpu::Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            return run(native);
        });
    mf_.energy_available_ = false;
    mf_.cache_host_types(frame);
    try {
        mf_.setup_pass(frame);
        auto& ctx = mf_.backend_->context();
        auto& device_frame = mf_.backend_->frame();
        ctx.exec.forces_requested = false;
        ctx.exec.stress_requested = false;
        cpu::scf::FCIResult result;
        {
            internal::FCIDevice device({ctx.stream, device_frame, 0});
            mf_.drive_loop_(ctx, device_frame, mf_.max_iter, false, true,
                            &device);
            result = device.result;
        }
        // Match CPU FCI: the Frame retains the RHF reference energy.
        // The final packet already contains it. Avoid downloading coordinates.
        mf_.release_backend_();
        frame.meta.get(kEnergy) = mf_.energy() * units::kHartreeInEv;
        frame.meta.get(kEnergyElectronic) = frame.meta.get(kEnergy);
        return result;
    } catch (...) {
        auto failure = std::current_exception();
        mf_.energy_available_ = false;
        try {
            mf_.release_backend_();
        } catch (...) { // Preserve the original failure.
        }
        std::rethrow_exception(failure);
    }
}
} // namespace ATV::cuda::scf
