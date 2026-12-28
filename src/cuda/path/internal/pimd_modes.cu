#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/path/internal/pimd_modes.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/curand_kernel.h>
#include <cmath>
#include <cub/device/device_reduce.cuh>
#include <limits>
#include <utility>

namespace ATV::cuda::path::internal {
namespace {
// Four coefficients per row. The thermal scale is only consumed at setup.
__global__ void prepare(double* rows, int beads, double mass, double spring,
                        double trap, double time, double thermal) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= beads)
        return;
    const double link = 2 * sin(units::pi * min(j, beads - j) / beads);
    const double a = trap + spring * link * link;
    const double w = sqrt(a / mass), phase = w * time;
    double s, c;
    sincos(phase, &s, &c);
    auto row = rows + 4ULL * j;
    row[0] = c;
    row[1] = fabs(phase) < 1e-5 ? time * (1 - phase * phase / 6) : s / w;
    row[2] = -w * s;
    if (thermal > 0 && j)
        row[3] = sqrt(thermal / a);
}

__global__ void initialize(double* q, double* v, const double* rows, int width,
                           int count, double root, double sigma_v,
                           std::uint64_t seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    if (i < width) {
        q[i] *= root;
        v[i] *= root;
        return;
    }
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, i - width, 0, &rng);
    const double2 draw = curand_normal2_double(&rng);
    q[i] = rows[4ULL * (i / width) + 3] * draw.x;
    v[i] = sigma_v * draw.y;
}

__global__ void rotate(double* q, double* v, const double* rows, int width,
                       int count, double scale, double* observation,
                       double* partials) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double squared = 0;
    if (i < count) {
        const auto row = rows + 4ULL * (i / width);
        const double x = q[i], u = v[i];
        const double next = row[0] * x + row[1] * u;
        q[i] = next;
        v[i] = row[2] * x + row[0] * u;
        if (i < width)
            observation[1 + i] = scale * next;
        else
            squared = next * next;
    }
    using Reduce = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Reduce::TempStorage tmp;
    const double sum = Reduce(tmp).Sum(squared);
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sum;
}

__global__ void normalize(double* observation, int particles) {
    *observation /= particles;
}
} // namespace

PimdModes::PimdModes(const cpu::Frame& frame, int beads, double mass,
                     double thermal, double spring, double trap,
                     std::uint64_t seed)
    : beads_(beads), mass_(mass), spring_(spring), trap_(trap) {
    const auto n = frame.nlocal();
    if (n > (std::numeric_limits<int>::max() - kDefaultBlock) / beads / 3)
        throw std::length_error("Pimd: too many modal coordinates");
    width_ = 3 * n;
    count_ = width_ * beads;
    auto ids = frame.span(kAtom_tag);
    tags.assign(ids.data(), ids.data() + n);
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    stream_.reset(stream);
    double* host;
    ATV_CUDA_CHECK(cudaMallocHost(&host, (2ULL * width_ + 1) * sizeof(double)));
    host_.reset(host);
    const double root = std::sqrt(double(beads));
    std::size_t index = 1;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz}) {
        auto column = frame.span(key);
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(root * column[i]))
                throw std::invalid_argument(
                    "Pimd: supply finite coordinates and velocities");
            host[index++] = column[i];
        }
    }
    ATV_CUDA_CHECK(device_malloc(
        &q, (2ULL * count_ + width_ + 1 + 4ULL * beads + grid_size(count_))
                * sizeof(double)));
    storage_.reset(q);
    v = q + count_;
    observation_ = v + count_;
    coefficients_ = observation_ + width_ + 1;
    partials_ = coefficients_ + 4ULL * beads;
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, scratch_bytes_, partials_,
                                          observation_, grid_size(count_),
                                          stream));
    void* scratch;
    ATV_CUDA_CHECK(device_malloc(&scratch, scratch_bytes_));
    scratch_.reset(scratch);
    ATV_CUDA_CHECK(cudaMemcpyAsync(q, host + 1, width_ * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    ATV_CUDA_CHECK(cudaMemcpyAsync(v, host + 1 + width_,
                                   width_ * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
    prepare<<<grid_size(beads), kDefaultBlock, 0, stream>>>(
        coefficients_, beads, mass, spring, trap, 0, thermal);
    ATV_CUDA_CHECK(cudaGetLastError());
    initialize<<<grid_size(count_), kDefaultBlock, 0, stream>>>(
        q, v, coefficients_, width_, count_, root, std::sqrt(thermal / mass),
        seed);
    ATV_CUDA_CHECK(cudaGetLastError());
}

bool PimdModes::matches(const cpu::Frame& frame) const {
    const auto n = frame.nlocal();
    if (tags.size() != static_cast<std::size_t>(n)
        || !std::equal(tags.begin(), tags.end(),
                       std::as_const(frame).span(kAtom_tag).data()))
        return false;
    // The retrieval buffer retains the input velocities after the centroid.
    auto first = host_.get() + 1;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx, kAtom_vy, kAtom_vz}) {
        if (!std::equal(first, first + n, frame.span(key).data(),
                        [](double x, StorageReal y) {
                            return static_cast<StorageReal>(x) == y;
                        }))
            return false;
        first += n;
    }
    return true;
}

void PimdModes::advance(double time) {
    auto stream = stream_.get();
    if (time != interval_) {
        prepare<<<grid_size(beads_), kDefaultBlock, 0, stream>>>(
            coefficients_, beads_, mass_, spring_, trap_, time, 0);
        ATV_CUDA_CHECK(cudaGetLastError());
        interval_ = time;
    }
    rotate<<<grid_size(count_), kDefaultBlock, 0, stream>>>(
        q, v, coefficients_, width_, count_, 1 / std::sqrt(double(beads_)),
        observation_, partials_);
    ATV_CUDA_CHECK(cudaGetLastError());
    ATV_CUDA_CHECK(cub::DeviceReduce::Sum(scratch_.get(), scratch_bytes_,
                                          partials_, observation_,
                                          grid_size(count_), stream));
    normalize<<<1, 1, 0, stream>>>(observation_, count_ / 3);
    ATV_CUDA_CHECK(cudaGetLastError());
}

double PimdModes::retrieve(cpu::Frame& frame) {
    // One end-of-run transfer for the three centroid columns and internal norm.
    ATV_CUDA_CHECK(cudaMemcpyAsync(host_.get(), observation_,
                                   (width_ + 1) * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream_.get()));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
    auto first = host_.get() + 1;
    for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
        std::copy_n(first, frame.nlocal(), frame.span(key).data());
        first += frame.nlocal();
    }
    return *host_;
}
} // namespace ATV::cuda::path::internal
