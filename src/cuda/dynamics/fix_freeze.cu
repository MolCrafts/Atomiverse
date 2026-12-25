/// @file cuda/dynamics/fix_freeze.cu
/// @brief Tag-indexed frozen walls, matching cpu::md::FixFreeze.
#include "atomiverse/cuda/dynamics/fix_freeze.cuh"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include <atomiverse/cuda/device/compat/thrust/binary_search.h>
#include <atomiverse/cuda/device/compat/thrust/execution_policy.h>

#include <algorithm>
#include <stdexcept>

namespace ATV::cuda::md {
namespace {

enum class Projection { snapshot, restore, force, velocity };

struct Position {
    pos_t xyz[kPositionCorrection ? 6 : 3];
};

__global__ void project(Frame::Atoms a, int n, int type, Projection action,
                        const std::int64_t* tags, int count,
                        Position* positions, ForceFault* fault,
                        const long long* step_ptr, long long step) {
    if (!forces_consumable(fault, a.tag, step_ptr, step))
        return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || a.type[i] != type)
        return;
    if (action == Projection::force || action == Projection::snapshot)
        a.fx[i] = a.fy[i] = a.fz[i] = fixed_t{};
    if (action == Projection::force)
        return;
    a.vx[i] = a.vy[i] = a.vz[i] = 0;
    if (action == Projection::velocity)
        return;

    const auto it =
        thrust::lower_bound(thrust::seq, tags, tags + count, a.tag[i]);
    if (it == tags + count || *it != a.tag[i]) {
        raise_force_fault(fault, ForceFault::kConstraint, i);
        return;
    }
    // Preserve the original split even when the primary rounds to a cell face.
    auto& ref = positions[it - tags];
    pos_t* columns[] = {a.x, a.y, a.z, a.x_corr, a.y_corr, a.z_corr};
#pragma unroll
    for (int d = 0; d < (kPositionCorrection ? 6 : 3); ++d) {
        if (action == Projection::snapshot)
            ref.xyz[d] = columns[d][i];
        else
            columns[d][i] = ref.xyz[d];
    }
}

} // namespace

struct FixFreeze::State {
    std::int64_t* tags = nullptr;
    Position* positions = nullptr;
    int count = 0;

    ~State() {
        cudaFree(positions);
        cudaFree(tags);
    }

    void apply(const LaunchContext& ctx, int type, Projection action) const {
        auto& frame = ctx.frame;
        const int n = frame.n_local();
        if (!count || !n)
            return;
        auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        project<<<cuda::grid_size(n), cuda::kDefaultBlock, 0, stream>>>(
            frame.atoms, n, type, action, tags, count, positions,
            frame.force_fault, ctx.runtime.device_step, ctx.step);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
};

FixFreeze::FixFreeze(int type_id) : type_id_(type_id) {}
FixFreeze::~FixFreeze() = default;
FixFreeze::FixFreeze(FixFreeze&&) noexcept = default;
FixFreeze& FixFreeze::operator=(FixFreeze&&) noexcept = default;

BigInt FixFreeze::n_constraints(const cpu::Frame& frame) const {
    const auto types = frame.span(kAtom_type);
    return BigInt{3}
           * std::count(types.data(), types.data() + frame.nlocal(), type_id_);
}

void FixFreeze::count_constraints_by_type(const cpu::Frame& frame,
                                          std::vector<BigInt>& by_type) const {
    if (const auto count = n_constraints(frame))
        cpu::tally_constraints(by_type, type_id_, count);
}

void FixFreeze::build(const BuildContext& ctx) {
    const auto& a = ctx.frame.atoms;
    const int n = ctx.frame.n_local();
    if (ctx.frame.n_ghost() != 0 || n != ctx.frame.n_atoms()
        || ctx.frame.row_counts)
        throw std::runtime_error("cuda::md::FixFreeze requires a single-GPU "
                                 "frame without halo or migrating rows");
    if (n && !a.type)
        throw std::invalid_argument(atom_field_how_to("type"));
    if (n && !a.tag)
        throw std::invalid_argument(
            "FixFreeze requires unique kAtom_tag values");
    state_ = std::make_unique<State>();
    if (!n)
        return;
    std::vector<int> types(n);
    std::vector<std::int64_t> tags(n);
    ATV_CUDA_CHECK(cudaMemcpy(types.data(), a.type, n * sizeof(int),
                              cudaMemcpyDeviceToHost));
    ATV_CUDA_CHECK(cudaMemcpy(tags.data(), a.tag, n * sizeof(std::int64_t),
                              cudaMemcpyDeviceToHost));
    int count = 0;
    for (int i = 0; i < n; ++i)
        if (types[i] == type_id_)
            tags[count++] = tags[i];
    if (!count)
        return;
    tags.resize(count);
    std::sort(tags.begin(), tags.end());
    if (std::adjacent_find(tags.begin(), tags.end()) != tags.end())
        throw std::invalid_argument(
            "FixFreeze requires unique frozen atom tags");
    state_->count = count;
    const auto bytes = count * sizeof(std::int64_t);
    ATV_CUDA_CHECK(device_malloc(&state_->tags, bytes));
    ATV_CUDA_CHECK(device_malloc(&state_->positions, count * sizeof(Position)));
    auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    ATV_CUDA_CHECK(cudaMemcpyAsync(state_->tags, tags.data(), bytes,
                                   cudaMemcpyHostToDevice, stream));
    state_->apply({ctx.runtime, ctx.frame, 0, 0}, type_id_,
                  Projection::snapshot);
    ATV_CUDA_CHECK(
        cudaStreamSynchronize(stream)); // setup owns the upload buffer
}

void FixFreeze::invalidate_inputs(InputChange changes,
                                  const BuildContext& ctx) {
    if (has_input_change(changes, InputChange::Geometry)
        || has_input_change(changes, InputChange::Velocity))
        state_->apply({ctx.runtime, ctx.frame, 0, 0}, type_id_,
                      Projection::restore);
}

void FixFreeze::launch(const LaunchContext& ctx) {
    using ATV::md::Phase;
    if (ctx.at(Phase::post_force))
        state_->apply(ctx, type_id_, Projection::force);
    else if (ctx.at(Phase::post_integrate))
        state_->apply(ctx, type_id_, Projection::restore);
    else if (ctx.at(Phase::final_integrate))
        state_->apply(ctx, type_id_, Projection::velocity);
}

void FixFreeze::destroy(const DestroyContext&) { state_.reset(); }

std::size_t FixFreeze::memory_bytes() const {
    return state_ ? state_->count * (sizeof(std::int64_t) + sizeof(Position))
                  : 0;
}

} // namespace ATV::cuda::md
