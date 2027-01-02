/// @file cuda/semiempirical/internal/nddo_rows.cuh
/// @brief Resident molecular partners shared by all NDDO pair kernels.
#pragma once

#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <memory>
#include <utility>

namespace ATV::cuda::semiempirical::internal
{
struct NddoPairs
{
    const int2* entries;
    const int* invalid;
};

// A failed pack may leave holes in the table. No lane may dereference it.
__device__ inline bool incomplete_rows(NddoPairs pairs, int* status)
{
    if (!*pairs.invalid)
        return false;
    if (blockIdx.x == 0 && threadIdx.x == 0)
        atomicExch(status, 1);
    return true;
}

class NddoRows
{
  public:
    NddoRows() = default;
    ~NddoRows() { release(); }
    NddoRows(const NddoRows&) = delete;
    NddoRows& operator=(const NddoRows&) = delete;
    NddoRows(NddoRows&& other) noexcept { *this = std::move(other); }
    NddoRows& operator=(NddoRows&& other) noexcept
    {
        std::swap(atoms_, other.atoms_);
        std::swap(size_, other.size_);
        std::swap(entries_, other.entries_);
        std::swap(flags_, other.flags_);
        return *this;
    }

    void reserve(int atoms);
    void release() noexcept;
    /// Call once while the method is built: the list then keeps its cluster pairs.
    void require(const PairList* list) const;
    /// Reads the cluster pairs, so the list must have been launched.
    void pack(const PairList* list, cudaStream_t stream) const;
    [[nodiscard]] int atoms() const { return atoms_; }
    [[nodiscard]] int size() const { return size_; }
    [[nodiscard]] NddoPairs view() const { return {entries_, flags_}; }

  private:
    int atoms_ = 0, size_ = 0;
    int2* entries_ = nullptr;
    int* flags_ = nullptr;
};

// Standalone Frame calls own the provider. A mounted method must instead
// read the list registered by its parent, including any exclusions.
class NddoNeighbors
{
  public:
    void build(Context& ctx, Frame& frame);
    void launch(Context& ctx, Frame& frame);
    void destroy(Context& ctx, Frame& frame);

  private:
    std::unique_ptr<NeighborList> list_; // The context keeps the address of its pairs.
};
} // namespace ATV::cuda::semiempirical::internal
