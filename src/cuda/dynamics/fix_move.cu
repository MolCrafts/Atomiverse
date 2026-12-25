/// @file cuda/dynamics/fix_move.cu
/// LAMMPS stable_22Jul2025 FixMove::initial_integrate (linear, all axes)
/// and FixSetForce::post_force (zero force).
#include "atomiverse/cuda/dynamics/fix_move.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"

namespace ATV::cuda::md {
namespace {

__global__ void drift(Frame::Atoms a, int n, int type, Box cell,
                      const internal::MoveOrigin* origins, const int* index,
                      int count, const long long* device_step, long long step,
                      long long start, double dt, double vx, double vy,
                      double vz, ForceFault* fault) {
    if (!forces_consumable(fault, a.tag, device_step, step))
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || a.type[i] != type)
        return;

    // Tile sorting preserves Frame rows. Only a physical permutation
    // needs a search through the selected tags.
    int j = index[i];
    if (j < 0 || origins[j].tag != a.tag[i]) {
        int end = count;
        j = 0;
        while (j < end) {
            const int mid = j + (end - j) / 2;
            if (origins[mid].tag < a.tag[i])
                j = mid + 1;
            else
                end = mid;
        }
        if (j == count || origins[j].tag != a.tag[i])
            return; // Structural edits are rejected at the run boundary.
    }
    const auto& r = origins[j];
    const double t = double(current_step(device_step, step) - start + 1) * dt;
    double x = r.x + vx * t, y = r.y + vy * t, z = r.z + vz * t;
    // Verlet already wrapped its tentative drift. Replace those flags
    // with the absolute images of the prescribed unwrapped point.
    auto* image = a.image + 3 * i;
    image[0] = image[1] = image[2] = 0;
    cell.current().wrap_position(x, y, z, image);
    store_position(a.x, a.x_corr, i, x);
    store_position(a.y, a.y_corr, i, y);
    store_position(a.z, a.z_corr, i, z);
    a.vx[i] = vx;
    a.vy[i] = vy;
    a.vz[i] = vz;
}

__global__ void project(Frame::Atoms a, int n, int type) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && a.type[i] == type)
        a.fx[i] = a.fy[i] = a.fz[i] = fixed_t{};
}

} // namespace

void FixMove::set_timestep(double dt) {
    if (!std::isfinite(dt) || dt <= 0)
        throw std::invalid_argument(
            "FixMove: timestep must be finite and positive");
    if (dt_ != dt) {
        dt_ = dt;
        ++epoch_;
    }
}

void FixMove::build(const BuildContext& ctx) {
    set_timestep(dt_);
    if (!std::isfinite(vx_) || !std::isfinite(vy_) || !std::isfinite(vz_))
        throw std::invalid_argument("FixMove: velocity must be finite");
    const int n = ctx.frame.n_local();
    if (ctx.frame.n_ghost() || n != ctx.frame.n_atoms())
        throw std::runtime_error("FixMove requires a full Frame");
    const auto& a = ctx.frame.atoms;
    if (!a.type || !a.tag || !a.image)
        throw std::invalid_argument(
            "FixMove: provide atom types, tags and images on the Frame");
    cpu::Frame host(n);
    cuda::to_cpu(ctx.frame, host, false);
    const auto types = host.span(kAtom_type);
    ATV_CUDA_CHECK(cudaMemcpy(types.data(), a.type, n * sizeof(int),
                              cudaMemcpyDeviceToHost));
    const auto tags = host.span(kAtom_tag);
    const auto image = host.span(kAtom_image);
    const auto x = host.span(kAtom_x), y = host.span(kAtom_y),
               z = host.span(kAtom_z);
    std::vector<internal::MoveOrigin> selected;
    for (int i = 0; i < n; ++i) {
        if (types[i] != type_)
            continue;
        const auto shift = host.box.to_cartesian(
            {double(image(i, 0)), double(image(i, 1)), double(image(i, 2))});
        selected.push_back(
            {tags[i], x[i] + shift[0], y[i] + shift[1], z[i] + shift[2], i});
    }
    if (selected.empty())
        throw std::runtime_error("FixMove: no atoms of requested type");
    std::sort(selected.begin(), selected.end(),
              [](const auto& a, const auto& b) { return a.tag < b.tag; });
    std::vector<int> index(n, -1);
    for (int j = 0; j < static_cast<int>(selected.size()); ++j) {
        if (j && selected[j - 1].tag == selected[j].tag)
            throw std::invalid_argument(
                "FixMove: selected tags must be unique");
        index[selected[j].row] = j;
    }
    origins_ = selected;
    index_ = index;
    ++epoch_; // Captured pointers and the step origin belong to this build.
    start_.reset();
}

void FixMove::initialize_forces(const LaunchContext& ctx) {
    if (!start_)
        start_ = ctx.step;
    if (ctx.at(ATV::md::Phase::post_force))
        launch(ctx);
}

void FixMove::launch(const LaunchContext& ctx) {
    const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    const int n = ctx.frame.n_local();
    if (ctx.at(ATV::md::Phase::initial_integrate)) {
        drift<<<grid_size(n), kDefaultBlock, 0, stream>>>(
            ctx.frame.atoms, n, type_, ctx.runtime.host_box,
            origins_.data().get(), index_.data().get(),
            static_cast<int>(origins_.size()), ctx.runtime.device_step,
            ctx.step, start_.value_or(0), dt_, vx_, vy_, vz_,
            ctx.frame.force_fault);
    } else if (ctx.at(ATV::md::Phase::post_force) && ctx.forces_requested) {
        project<<<grid_size(n), kDefaultBlock, 0, stream>>>(ctx.frame.atoms, n,
                                                            type_);
    }
}

void FixMove::destroy(const DestroyContext&) {
    origins_ = decltype(origins_){};
    index_ = decltype(index_){};
    start_.reset();
}

} // namespace ATV::cuda::md
