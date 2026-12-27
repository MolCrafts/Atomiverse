#include "atomiverse/cuda/observe/internal/potential_profile.cuh"

#include "atomiverse/core/units.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include <algorithm>
#include <atomiverse/cuda/device/compat/cub/device/device_scan.cuh>

namespace ATV::cuda::md::internal {
namespace {
__global__ void deposit(Frame::Atoms atoms, int count, double lo, double hi,
                        double h, int bins, double* charge) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const double z = load_position(atoms.z, atoms.z_corr, i);
    if (z >= lo && z < hi) {
        const int bin = min(int((z - lo) / h), bins - 1);
        atomicAdd(charge + bin, atoms.charge_result ? atoms.charge_result[i]
                                                    : double(atoms.charge[i]));
    }
}

__global__ void increments(int n, double* rho, double* field, Box geometry,
                           double* status, double h, double factor) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const auto box = geometry.current();
    const double area = double(box.cell[0]) * box.cell[4];
    if (!isfinite(area) || area <= 0) {
        if (i == 0)
            *status = -1;
        rho[i] = field[i] = 0;
        return;
    }
    rho[i] *= 1.0 / (area * h);
    field[i] = factor * rho[i] * h;
}

// After the first scan field holds the left edge. The center field is
// also the average over the bin, so its integral advances the potential.
__global__ void centers(int n, const double* rho, double* field, double* psi,
                        double h, double factor) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    field[i] += 0.5 * factor * rho[i] * h;
    psi[i] = -h * field[i];
}

__global__ void finish_profile(int n, const double* rho, double* field,
                               double* psi, double h, double factor,
                               double field_scale, double potential_scale,
                               double* status) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    // One writer, ordered across launches. Never mask an earlier bad area.
    if (i == 0 && *status == 0)
        *status = 1;
    const double left = psi[i];
    const double center = field[i];
    if (i == n - 1)
        psi[n] = (left - h * center) / potential_scale;
    psi[i] = (left - h * (0.5 * center - 0.125 * factor * rho[i] * h))
             / potential_scale;
    field[i] = center / field_scale;
}
} // namespace

void PotentialProfile::build(const BuildContext& ctx) {
    const int n = result_.n_bins();
    // Three bin arrays followed by the edge drop and a sample status.
    snapshot_.resize(3 * std::size_t(n) + 2);
    rows_.resize(snapshot_.size());
    std::size_t bytes = 0;
    double* row = rows_.data().get();
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, bytes, row, row, n,
        static_cast<cudaStream_t>(ctx.runtime.stream)));
    scratch_.resize(bytes);
}

void PotentialProfile::launch(const LaunchContext& ctx) {
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const auto& units = ctx.runtime.units;
    const double factor = 4 * ATV::units::pi * units.coulomb_constant();
    const int n = result_.n_bins();
    const double h = result_.dz();
    double* rho = rows_.data().get();
    double* field = rho + n;
    double* psi = field + n;
    double* status = psi + n + 1;
    const int count = ctx.frame.n_local();
    ATV_CUDA_CHECK(cudaMemsetAsync(rho, 0, n * sizeof(double), stream));
    deposit<<<grid_size(count), kDefaultBlock, 0, stream>>>(
        ctx.frame.atoms, count, result_.z_min(), result_.z_max(), h, n, rho);
    const int blocks = grid_size(n);
    increments<<<blocks, kDefaultBlock, 0, stream>>>(
        n, rho, field, ctx.runtime.host_box, status, h, factor);
    auto bytes = scratch_.size();
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch_.data().get(), bytes,
                                                 field, field, n, stream));
    centers<<<blocks, kDefaultBlock, 0, stream>>>(n, rho, field, psi, h,
                                                  factor);
    ATV_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch_.data().get(), bytes,
                                                 psi, psi, n, stream));
    finish_profile<<<blocks, kDefaultBlock, 0, stream>>>(
        n, rho, field, psi, h, factor, units.electric_field.scale(),
        units.electric_potential.scale(), status);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void PotentialProfile::on_retrieve(const BuildContext& ctx) {
    ATV_CUDA_CHECK(cudaMemcpy(snapshot_.data(), rows_.data().get(),
                              snapshot_.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemsetAsync(
        rows_.data().get() + rows_.size() - 1, 0, sizeof(double),
        static_cast<cudaStream_t>(ctx.runtime.stream)));
    if (snapshot_.back() < 0)
        throw std::invalid_argument("PotentialProfile: frame.box must retain a "
                                    "finite, positive xy area");
}

void PotentialProfile::publish(cpu::Frame& frame) const {
    const int n = result_.n_bins();
    if (snapshot_.back() != 1)
        return;
    const auto* row = snapshot_.data();
    std::copy_n(row, n, result_.rho_.begin());
    std::copy_n(row + n, n, result_.field_.begin());
    std::copy_n(row + n + n, n, result_.psi_.begin());
    result_.publish_drop(frame, snapshot_[snapshot_.size() - 2]);
}

void PotentialProfile::destroy(const DestroyContext&) {
    decltype(rows_){}.swap(rows_);
    decltype(scratch_){}.swap(scratch_);
}
} // namespace ATV::cuda::md::internal
