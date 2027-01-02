/// @file cuda/potentials/internal/packed_tiles.cuh
/// @brief Private, caller-preallocated search for the packed tiles and the
///        listed pairs of a cluster set.
#pragma once

#include "../../neighbor/rebuild_gate.cuh"

#include <atomiverse/cuda/device/compat/cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace ATV::cuda
{
struct ForceFault;
namespace md::nlist
{
struct TileSource;
}
namespace internal
{

/// @brief Live sizes of the last search, and the counters of a running one.
struct PackedCounts
{
    int tiles, pairs;             ///< Published.
    int found_tiles, found_pairs; ///< Zero between searches.
};

// Each tile keeps one 32-atom I cluster and 32 arbitrary sorted J slots.
// Masks are row-oriented: bit j of mask[32*tile+i] selects J lane j. Partial
// tiles have J=-1 and zero mask bits in their padding columns. No pair is
// listed twice and no atom with itself.
struct PackedTiles
{
    PackedCounts* counts = nullptr;
    int* ci = nullptr;              // capacity tiles.
    int* j = nullptr;               // capacity*32 sorted atom slots.
    std::uint32_t* masks = nullptr; // capacity*32 rows.
    int2* pairs = nullptr;          // pair_capacity (slot, slot), -1 for none.
    int capacity = 0;
    int pair_capacity = 0;
    int sparse_limit = 0; // A J column with at most this many partners is listed.
    // Measured time of one tile and of one listed pair in the force kernels
    // [ms], zero before the measurement, and where a search adds the time of
    // all it found (`PairList::step_time`), or null.
    float tile_time = 0, pair_time = 0;
    float* step_time = nullptr;
};

// Finds every pair of atoms within cutoff + b_i + b_j that is not excluded,
// once, and writes it either to a tile or to the pair list. One block serves
// one I cluster in a single pass, as in Eastman and Pande, J. Comput. Chem.
// 31, 1268 (2010), doi:10.1002/jcc.21413: a hierarchy of bounding boxes
// rejects clusters, the box of the I cluster rejects single J atoms, and only
// the survivors take the exact test, 32 at a time. J columns with few
// partners go to the list, where a pair costs one slot instead of 32.
// Enqueue-only, no allocation. The sizes stay on the device. More tiles than
// `capacity` empty the result and raise ForceFault::kCapacity (null fault:
// ignored). A full pair list is no fault: its columns stay in the tiles.
void search_tiles(const md::nlist::TileSource& source, const PackedTiles& out, ForceFault* fault,
                  cudaStream_t stream ATV_REBUILD_GATE_DEFAULT);

} // namespace internal
} // namespace ATV::cuda
