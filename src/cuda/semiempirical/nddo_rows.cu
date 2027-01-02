/// @file cuda/semiempirical/nddo_rows.cu
/// @brief Pack complete directed cluster masks into one device entry per distinct NDDO pair.
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_rows.cuh"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
constexpr int width = kNeighborClusterSize;

// One warp per directed tile. A complete molecular CSR has every column
// in each sorted row. Check both directions even though we contract once.
__global__ void pack_rows(PairList list, int n, int2* entries, int* flags)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int nc = list.num_clusters;
    const int tile = k / width;
    const int ci = tile / nc;
    const int lane = k % width;
    const int slot = ci * width + lane;
    if (slot >= n)
        return;
    const int cj = tile % nc;
    if (!*list.generation || list.cl_row_ptr[ci] != ci * nc || list.cl_row_ptr[ci + 1] != (ci + 1) * nc ||
        tile >= list.cluster_pair_capacity || list.cl_col_idx[tile] != cj)
    {
        atomicExch(flags, 1);
        return;
    }
    const int i = list.cl_orig_index[slot];
    // Each original atom must occupy exactly one live slot.
    if (i < 0 || i >= n || (cj == 0 && atomicExch(flags + 1 + i, 1) != 0))
    {
        atomicExch(flags, 1);
        return;
    }
    const int live = min(width, n - cj * width);
    auto expected = warp::kFullSubgroup >> (width - live);
    if (ci == cj)
        expected &= ~warp::lane_bit(lane);
    auto bits = cluster_mask_jbits(list.cl_mask, tile, lane);
    if (bits != expected)
    {
        atomicExch(flags, 1);
        return;
    }
    // Compact by slot, so even malformed atom maps cannot race on a write.
    // Orient by original atom number for the local integral convention.
    if (cj > ci)
        return;
    if (ci == cj)
        bits &= warp::lane_bit(lane) - 1;
    while (bits)
    {
        const int partner = cj * width + warp::first_set(bits) - 1;
        const int j = list.cl_orig_index[partner];
        entries[slot * (slot - 1) / 2 + partner] = {max(i, j), min(i, j)};
        bits &= bits - 1;
    }
}
} // namespace

void NddoRows::reserve(int atoms)
{
    if (atoms <= 0 || atoms > std::numeric_limits<int>::max() / atoms)
        throw std::invalid_argument("CUDA NDDO needs a nonempty molecule within the matrix index range");
    release();
    atoms_ = atoms;
    size_ = atoms * (atoms - 1) / 2;
    ATV_CUDA_CHECK(device_malloc(&flags_, (atoms + 1) * sizeof(int)));
    if (size_)
        ATV_CUDA_CHECK(device_malloc(&entries_, size_ * sizeof(int2)));
}

void NddoRows::release() noexcept
{
    cudaFree(entries_);
    cudaFree(flags_);
    entries_ = nullptr;
    flags_ = nullptr;
    atoms_ = size_ = 0;
}

void NddoRows::require(const PairList* list) const
{
    if (!flags_ || !list || !list->cl_orig_index || !list->generation ||
        list->num_clusters != (atoms_ + width - 1) / width)
        throw std::invalid_argument("CUDA NDDO needs a registered NeighborList covering the whole molecule");
    list->hooks->require_cluster_pairs();
}

void NddoRows::pack(const PairList* list, cudaStream_t stream) const
{
    if (!flags_ || !list || !list->cl_row_ptr || !list->generation ||
        list->num_clusters != (atoms_ + width - 1) / width)
        throw std::invalid_argument("CUDA NDDO needs a launched NeighborList covering the whole molecule");
    ATV_CUDA_CHECK(cudaMemsetAsync(flags_, 0, (atoms_ + 1) * sizeof(int), stream));
    const int nc = list->num_clusters;
    pack_rows<<<grid_size(nc * nc * width), kDefaultBlock, 0, stream>>>(*list, atoms_, entries_, flags_);
    ATV_CUDA_CHECK(cudaGetLastError());
}

void NddoNeighbors::build(Context& ctx, Frame& frame)
{
    // No distance truncation: cover every representable squared separation.
    const int nc = (frame.n_atoms() + width - 1) / width;
    list_ = std::make_unique<NeighborList>(std::sqrt(std::numeric_limits<force_t>::max()), 0.);
    auto& list = *list_;
    list.set_cluster_pair_capacity(nc * nc);
    list.build({ctx, frame});
}

void NddoNeighbors::launch(Context& ctx, Frame& frame)
{
    if (!list_ || ctx.md.pair_list != &list_->pairs())
        throw std::logic_error("Build the CUDA NDDO molecular NeighborList before evaluation");
    list_->rebuild_issue({ctx, frame});
}

void NddoNeighbors::destroy(Context& ctx, Frame& frame)
{
    if (list_)
        list_->destroy({ctx, frame});
    list_.reset();
}
} // namespace ATV::cuda::semiempirical::internal
