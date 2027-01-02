/// @file cuda/neighbor/neighbor_list.cu
/// @brief NeighborList Component — build/launch/destroy lifecycle with a
///        device-decided Verlet-skin rebuild.
///
/// build():   allocates PairList + internal buffers + device control words;
///            pre-sizes CUB sort/scan temps so no rebuild allocates.
/// launch(): one graph launch per step. A skin-gate kernel decides on the
///            device whether the current positions and cell (reduced by the
///            box-corner motion) need a rebuild and sets a conditional node
///            whose body is the Hilbert → cluster pipeline, the CSR and its
///            masks if a consumer reads them, and the consumer hooks. No
///            host readback.
/// destroy(): frees PairList, graph and buffers.

#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "nlist_impl.cuh"
#include "rebuild_scan.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/neighbor_check.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/device/event_ring.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

using namespace ATV::cuda::md::nlist;

namespace ATV::cuda
{

namespace
{
// Model a cluster as a sphere of radius h occupying V/nc. Searching
// for centres within 2h + r then visits nc * (2 + r/h)^3 entries.
// Keep the ordinary schedule if it already launches fewer warps or if
// typical interacting clusters could span a half-cell boundary (their
// most distant atoms are another 2h beyond the centre separation).
__host__ __device__ int shared_image_tiles(int nc, int capacity, force_t search_sq, const Box& box)
{
    if (!box.ortho || nc <= 0 || !(box.volume() > 0))
        return 0;
    const double radius = ::sqrt(static_cast<double>(search_sq));
    const double h = ::cbrt(3 * box.volume() / (4 * std::numbers::pi * nc));
    if (radius + 4 * h >= 0.5 * ::fmin(box.length(0), ::fmin(box.length(1), box.length(2))))
        return 0;
    const double reach = 2 + radius / h;
    const double tiles = ::ceil(nc * reach * reach * reach);
    return tiles < (capacity / 2 + capacity % 2) ? static_cast<int>(tiles) : 0;
}

// Leading bits of the Hilbert key that the sort must look at. A digit more
// costs a whole pass and only refines the order, so stop at the first digit
// that gives every atom a key cell of its own with one level of the curve
// (three bits) to spare. The atoms may fill only part of the cell: the
// median cluster box measures how much. Nothing but the compactness of the
// clusters depends on this.
int sufficient_key_bits(const ClusterBounds& bounds, int clusters, int atoms, double volume)
{
    std::vector<double> size(static_cast<std::size_t>(clusters), 1.0);
    std::vector<force_t> lo(size.size());
    std::vector<force_t> hi(size.size());
    const std::array<std::pair<const force_t*, const force_t*>, 3> axes{
        {{bounds.min_x, bounds.max_x}, {bounds.min_y, bounds.max_y}, {bounds.min_z, bounds.max_z}}};
    for (const auto& [min, max] : axes)
    {
        ATV_CUDA_CHECK(cudaMemcpy(lo.data(), min, lo.size() * sizeof(force_t), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(hi.data(), max, hi.size() * sizeof(force_t), cudaMemcpyDeviceToHost));
        for (std::size_t c = 0; c < size.size(); ++c)
            size[c] *= static_cast<double>(hi[c]) - static_cast<double>(lo[c]);
    }
    const auto middle = size.begin() + clusters / 2;
    std::ranges::nth_element(size, middle);
    const double filled = std::min(1.0, *middle * clusters / volume);
    const double bits = std::log2(atoms / filled) + 3;
    if (!(bits < kSpatialKeyBits))
        return kSpatialKeyBits;
    const int digits = std::max(1, static_cast<int>(std::ceil(bits / kRadixDigitBits)));
    return std::min(digits * kRadixDigitBits, kSpatialKeyBits);
}

// Lists that the mean motion of a class remembers. The largest displacement
// in one list scatters by some ten percent, its mean over 16 by a few.
constexpr int kMotionMemory = 16;

// Each atom's part of the skin. A list serves until the first atom has used
// up its buffer, so at a given list size it serves longest when all classes
// get there at the same time: each buffer is proportional to the motion
// measured for its class. `largest` bounds cutoff + 2 b. One warp, one class
// per lane; without `measured` every class gets half the skin.
__device__ void size_buffers(MotionBuffers& m, bool measured, float cutoff, float skin, float largest)
{
    static_assert(kMassClasses == warp::kSubgroupSize);
    const int c = warp::lane();
    auto group = warp::subgroup();
    const auto sum = [&group](float value) { return warp::reduce(group, value, warp::Plus<float>{}); };
    float share = 0;
    float part = 0;
    if (measured)
    {
        share = m.share[c];
        const auto here = static_cast<float>(m.atoms[c]);
        const float all = sum(here);
        part = all > 0 ? here / all : 0.F;
        const float mean = sum(part * m.moved[c]);
        if (mean > 0 && mean < ::cuda::std::numeric_limits<float>::infinity())
        {
            const int lists = min(m.lists + 1, kMotionMemory);
            const float sample = m.moved[c] / mean;
            share = share > 0 ? share + (sample - share) / static_cast<float>(lists) : sample;
            warp::sync();
            m.share[c] = share;
            if (c == 0)
                m.lists = lists;
        }
    }
    else
    {
        m.share[c] = 0;
        if (c == 0)
            m.lists = 0;
    }
    m.moved[c] = 0;
    m.atoms[c] = 0;

    const float w1 = sum(part * share);
    float size = 0.5F * skin;
    if (w1 > 0)
    {
        // With b = s share, the mean of (cutoff + b_i + b_j)^3 over all pairs
        // of atoms is a cubic in s. It shall be (cutoff + skin)^3, the size
        // of the list with equal buffers. The cubic is convex and the s that
        // only keeps the mean buffer is not below its root, so Newton's
        // method falls to the root.
        const float w2 = sum(part * share * share);
        const float w3 = sum(part * share * share * share);
        const float widest = warp::reduce(group, part > 0 ? share : 0.F, warp::Max<float>{});
        const float h = 0.5F * cutoff;
        const float radius = cutoff + skin;
        float s = size / w1;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass)
        {
            const float m1 = h + s * w1;
            const float m2 = h * h + s * (2 * h * w1 + s * w2);
            const float m3 = h * h * h + s * (3 * h * h * w1 + s * (3 * h * w2 + s * w3));
            const float d2 = 2 * (h * w1 + s * w2);
            const float d3 = 3 * (h * h * w1 + s * (2 * h * w2 + s * w3));
            s -= (2 * m3 + 6 * m1 * m2 - radius * radius * radius) / (2 * d3 + 6 * (w1 * m2 + m1 * d2));
        }
        size = fminf(fmaxf(s, 0.F), largest / widest) * share;
    }
    m.size[c] = static_cast<force_t>(size);
    const float most = warp::reduce(group, size, warp::Max<float>{});
    if (c == 0)
        m.largest = static_cast<force_t>(most);
}

// The largest buffer that a class may get. Twice the volume of the plain
// search sphere leaves half of the reserve of cluster pairs, which was counted
// with that sphere, for changes of the density. In a skew cell the rounded
// image is the nearest one only inside half of every plane spacing.
__device__ float buffer_bound(const Box& box, double cutoff, double skin)
{
    double reach = 1.259921 * (cutoff + skin);
    if (!box.ortho)
    {
        for (int k = 0; k < 3; ++k)
        {
            const double* b = box.inv_cell + 3 * k;
            reach = ::fmin(reach, 0.5 / ::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
        }
    }
    return static_cast<float>(0.5 * (::fmax(reach, cutoff + skin) - cutoff));
}

// What the head of a rebuild reads and writes.
struct RebuildStart
{
    Box box;
    Box* reference;
    const geom_t* cell;
    force_t* inverse;
    int nc, capacity;
    force_t search_sq;
    Control* control;
    std::uint8_t* images;
    ClusterSlots slots;  ///< Of the list that ends here.
    const mixed_t* mass; ///< Null: every atom gets half the skin.
    double cutoff, skin;
    bool keeps_order; ///< `Control::sort` decides, else every rebuild sorts.
};

// The head of every rebuild: the motion of each mass class in the life of the
// old list and the buffers for the new one, the reference cell for the next
// skin gate and the narrowed inverse cell for the Hilbert keys. It also sets
// the handle of the sort, if there is one.
__global__ void begin_rebuild_k(RebuildStart start, SkinGateHandle handle ATV_REBUILD_GATE_PARAM)
{
    ATV_REBUILD_GATE_RETURN;
    auto* const control = start.control;
    auto& motion = control->motion_buffers;
    const Box current = start.box.current();
    // An edit of the input moved the atoms of a forced rebuild.
    const bool measures = start.mass != nullptr && !control->forced;
    const int t = threadIdx.x;
    __shared__ float moved[kMassClasses];
    __shared__ int atoms[kMassClasses];
    __shared__ float cell_motion;
    __shared__ bool last;
    if (measures)
    {
        if (t < kMassClasses)
        {
            moved[t] = 0;
            atoms[t] = 0;
        }
        if (t == 0)
        {
            const double trigger = ATV::md::skin_trigger_sq(start.reference->cell, current.cell, start.skin);
            cell_motion = static_cast<float>(0.5 * start.skin - (trigger > 0 ? ::sqrt(trigger) : 0.0));
        }
        __syncthreads();
        const auto& slots = start.slots;
        const int k = blockIdx.x * blockDim.x + t;
        const int row = k < slots.num_slots ? slots.orig_index[k] : -1;
        if (row >= 0)
        {
            const auto box = current.as<force_t>();
            force_t dx = slots.cl_x[k] - slots.ref_x[k];
            force_t dy = slots.cl_y[k] - slots.ref_y[k];
            force_t dz = slots.cl_z[k] - slots.ref_z[k];
            box.min_image(dx, dy, dz);
            const int c = mass_class(start.mass[row]);
            atomic_max_nonneg(moved + c, static_cast<float>(sqrt(dx * dx + dy * dy + dz * dz)) + cell_motion);
            atomicAdd(atoms + c, 1);
        }
        __syncthreads();
        if (t < kMassClasses && atoms[t] > 0)
        {
            atomic_max_nonneg(motion.moved + t, moved[t]);
            atomicAdd(motion.atoms + t, atoms[t]);
        }
    }
    __syncthreads();
    if (t == 0)
    {
        __threadfence();
        // atomicInc wraps to zero on the last ticket, for the next gate.
        last = atomicInc(&control->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last)
        return;
    if (t < kMassClasses)
    {
        size_buffers(motion, measures, static_cast<float>(start.cutoff), static_cast<float>(start.skin),
                     buffer_bound(current, start.cutoff, start.skin));
    }
    if (t != 0)
        return;
    *start.reference = current;
    const bool sort = !start.keeps_order || control->sort;
    if (sort)
    {
        control->sorted = 1;
        const int* live = start.slots.live_atoms;
        control->sorted_rows = live != nullptr ? min(start.slots.num_rows, *live) : start.slots.num_rows;
    }
    control->step_time = 0;
#ifndef ATV_GPU_HIP
    if (handle != 0)
        cudaGraphSetConditional(handle, sort ? 1u : 0u);
#endif
    // Graph launch dimensions are fixed until recapture. A device cell
    // writer can cross the image-sharing threshold on any replay, so both
    // CSR kernels use the decision from this rebuild's resident geometry.
    control->mask_images =
        start.images && shared_image_tiles(start.nc, start.capacity, start.search_sq, current) ? start.images : nullptr;
    geom_t inv[9];
    invert_3x3(start.cell, inv);
    for (int i = 0; i < 9; ++i)
        start.inverse[i] = static_cast<force_t>(inv[i]);
}

// Everything a captured graph bakes into its kernel arguments. A change in
// any field re-captures before the next launch.
struct GraphKey
{
    int num_atoms = -1;
    int num_clusters = -1;
    const pos_t* x = nullptr;
    const pos_t* y = nullptr;
    const pos_t* z = nullptr;
    const geom_t* cell = nullptr;
    ForceFault* fault = nullptr;
    const Box* resident = nullptr;
    bool ortho = false;
    int shared_tiles = 0; // The same resident cell pointer can acquire a different mask grid.
    const int* excl_offsets = nullptr;
    const int* excl_partners = nullptr;
    double s_excl = 1.0;
    std::uint64_t hooks = 0;
    unsigned long long* rebuilds = nullptr; ///< profile counter (or null)
    const int* enabled = nullptr;
    RebuildCadence cadence;
    bool sizes_buffers = false;
    bool operator==(const GraphKey&) const = default;
};

/// One rebuild into the profile's `neighbor_rebuilds` counter of this
/// launch's site; inside the conditional body, or behind the HIP gate.
__global__ void count_rebuild_k(unsigned long long* counter, const int* gate)
{
    if (gate == nullptr || *gate != 0)
        atomicAdd(counter, 1ull);
}

void count_rebuild(unsigned long long* counter, cudaStream_t stream, const int* gate = nullptr)
{
    if (counter == nullptr)
        return;
    count_rebuild_k<<<1, 1, 0, stream>>>(counter, gate);
    ATV_CUDA_CHECK(cudaGetLastError());
}
} // namespace

// ============================================================================
// State
// ============================================================================

struct NeighborList::State
{
    NListBuffers<force_t> buf;

    DeviceVector<force_t> d_inv_cell{9}; // narrowed from the FP64 cell
    DeviceVector<Control> control{1};
    DeviceVector<Box> reference_box{1};

    int num_atoms = 0;
    int num_clusters = 0;
    int max_atoms = 0; // build-time atom capacity (buffers sized for this)
    int pair_capacity = 0;
    bool periodic = true;

    // Cached force-path scalars (computed once in build())
    force_t cut_skin_sq = static_cast<force_t>(0);
    force_t cutoff_sq = static_cast<force_t>(0);

    bool first_launch = true;
    bool cluster_pairs = false; // the current list carries the CSR
    int key_bits = kSpatialKeyBits;
    float sort_time = 0; // One sort [ms], measured for an MD run.
    TileSource source;
    std::uint64_t epoch = 0; // bumps when the active set changes

    // Step graph: skin gate → IF(rebuild). Captured on a private stream.
    cudaStream_t capture_stream = nullptr;
    cudaStream_t sort_stream = nullptr; // Records the sort inside the rebuild.
    GraphRing step_graph;
    GraphKey key;
    bool exclusions_baked = false;

    // Build-time measurement and the multi-GPU host-cadence rebuild only.
    int* h_cluster_pair_count = nullptr;

    void release_graph()
    {
        step_graph.reset();
        key = {};
    }
    State() = default;
    ~State()
    {
        release_graph();
        if (capture_stream)
            cudaStreamDestroy(capture_stream);
        if (sort_stream)
            cudaStreamDestroy(sort_stream);
        if (h_cluster_pair_count)
            cudaFreeHost(h_cluster_pair_count);
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
};

// ============================================================================
// build() — one-time resource preparation
// ============================================================================

void NeighborList::build(const BuildContext& ctx)
{
    // A list without an explicit skin takes the run style's default.
    if (!skin_explicit_)
        skin_ = ctx.runtime.units.skin;
    state_ = std::make_unique<State>();
    auto& s = *state_;
    ATV_CUDA_CHECK(cudaMallocHost(&s.h_cluster_pair_count, sizeof(int)));
#ifndef ATV_GPU_HIP
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&s.capture_stream, cudaStreamNonBlocking));
    ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&s.sort_stream, cudaStreamNonBlocking));
#endif
    ATV_CUDA_CHECK(cudaMemset(s.control.data(), 0, sizeof(Control)));
    ATV_CUDA_CHECK(cudaMemset(s.reference_box.data(), 0, sizeof(Box)));
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;
    s.num_atoms = ctx.frame.n_atoms();
    int n = s.num_atoms;
    int nc = (n + kClusterSize - 1) / kClusterSize;
    s.num_clusters = nc;
    s.max_atoms = n; // all buffers below are sized for this atom count
    s.periodic = true;

    auto r_search = static_cast<force_t>(cutoff_ + skin_);

    // Cache squared cutoffs so launch() doesn't recompute every step.
    s.cut_skin_sq = r_search * r_search;
    s.cutoff_sq = static_cast<force_t>(cutoff_) * static_cast<force_t>(cutoff_);

    // Hilbert keys need the inverse cell; the hierarchy needs no cell grid,
    // atom-sized stencil, or dimensions readback.
    launch_update_inverse_cell(frame.box, s.d_inv_cell.data(), stream);
    const auto box_vol = static_cast<double>(ctx.runtime.host_box.volume());

    // The full directed CSR has at most nc*nc entries. The default reserve
    // combines a density estimate with the measured initial hierarchy count
    // below; an explicit reserve keeps its exact override meaning.
    const double kPi = std::numbers::pi;
    long long cluster_cap_ll = static_cast<long long>(nc) * 128;
    if (box_vol > 0.0 && n > 0)
    {
        double density = static_cast<double>(n) / box_vol;
        auto rs = static_cast<double>(r_search);
        double sphere = (4.0 / 3.0) * kPi * rs * rs * rs;
        double neigh_clusters = density * sphere / static_cast<double>(kClusterSize);
        double per_cluster = std::max(128.0, 8.0 * neigh_clusters);
        cluster_cap_ll = std::max(cluster_cap_ll, static_cast<long long>(static_cast<double>(nc) * per_cluster));
    }
    cluster_cap_ll = std::min(cluster_cap_ll, static_cast<long long>(std::numeric_limits<int>::max()));
    const long long dense_limit = static_cast<long long>(nc) * nc;
    cluster_cap_ll = std::min(cluster_cap_ll, dense_limit);
    if (cluster_pair_capacity_ > 0)
        cluster_cap_ll = std::min(dense_limit, static_cast<long long>(cluster_pair_capacity_));
    s.pair_capacity = static_cast<int>(cluster_cap_ll);

    // The cluster pipeline is the CUDA neighbor source of truth.
    s.buf.resize_cluster_csr(n, nc);
    // The skin gate of the forced first rebuild reads the slot map before
    // that rebuild writes it: start with every slot a pad slot.
    ATV_CUDA_CHECK(
        cudaMemsetAsync(s.buf.original_index.data(), 0xff, std::size_t(nc) * kClusterSize * sizeof(int), stream));
    CubTempBytes cub_bytes = query_cub_temp_bytes(n, nc);
    if (cub_bytes.sort_bytes > 0)
        s.buf.sort_temp.resize(cub_bytes.sort_bytes);
    {
        std::size_t scan_max = std::max(cub_bytes.scan_bytes_clusters, cub_bytes.scan_bytes_atoms);
        if (scan_max > 0)
            s.buf.prefix_temp.resize(scan_max);
    }
    // MultiGpu may temporarily set n_atoms() to its reservation size while
    // building scratch. Only n_all() owned+ghost rows contain coordinates;
    // never sort the uninitialized reservation tail when measuring occupancy.
    const int initial_atoms = frame.n_all();
    if (initial_atoms < 0 || initial_atoms > n)
        throw std::invalid_argument("NeighborList: active owned+ghost count exceeds build reservation");
    const int initial_clusters = (initial_atoms + kClusterSize - 1) / kClusterSize;

    const ClusterBounds bounds{s.buf.aabb_min_x.data(), s.buf.aabb_min_y.data(), s.buf.aabb_min_z.data(),
                               s.buf.aabb_max_x.data(), s.buf.aabb_max_y.data(), s.buf.aabb_max_z.data()};
    // Build the initial clusters after all count/sort scratch is allocated.
    // Build-time synchronization is allowed; the run loop never reads back.
    if (initial_clusters > 0)
    {
        const auto sort = [&] {
            launch_compute_spatial_keys<force_t>(frame.atoms.x, frame.atoms.y, frame.atoms.z, initial_atoms, nullptr,
                                                 s.d_inv_cell.data(), s.periodic, s.buf.spatial_keys.data(),
                                                 s.buf.atom_indices.data(), stream);
            launch_radix_sort(s.buf.spatial_keys.data(), s.buf.spatial_sorted.data(), s.buf.atom_indices.data(),
                              s.buf.indices_sorted.data(), initial_atoms, s.key_bits, s.buf.sort_temp, stream);
        };
        sort();
        launch_scatter_and_aabb<force_t>(s.buf.indices_sorted.data(), frame.atoms.x, frame.atoms.y, frame.atoms.z,
                                         initial_atoms, nullptr, initial_clusters, s.buf.cluster_x.data(),
                                         s.buf.cluster_y.data(), s.buf.cluster_z.data(), s.buf.original_index.data(),
                                         s.buf.atom_slot.data(), s.buf.cluster_count.data(), s.buf.aabb_min_x.data(),
                                         s.buf.aabb_min_y.data(), s.buf.aabb_min_z.data(), s.buf.aabb_max_x.data(),
                                         s.buf.aabb_max_y.data(), s.buf.aabb_max_z.data(), stream);
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        s.key_bits = sufficient_key_bits(bounds, initial_clusters, initial_atoms, box_vol);
        // Only an MD run rebuilds often enough to keep an order.
        if (ctx.runtime.md.md_cadence)
            s.sort_time = measure_milliseconds(stream, 4, sort);
    }
    // Wide Hilbert clusters can overlap more groups than a homogeneous-density
    // estimate predicts. Reserve twice the exact initial count, while keeping
    // every subsequent rebuild allocation-free and overflow-checked.
    if (cluster_pair_capacity_ == 0 && initial_clusters > 0)
    {
        launch_large_cluster_bounds(bounds, initial_clusters, s.buf.large_bounds.data(), stream);
        launch_count_cluster_pairs<force_t>(bounds, s.buf.large_bounds.data(), initial_clusters, s.periodic,
                                            s.cut_skin_sq, ctx.runtime.host_box, s.buf.pair_counts.data(), stream);
        launch_exclusive_sum(s.buf.pair_counts.data(), s.buf.row_ptr.data(), initial_clusters, s.buf.prefix_temp,
                             stream);
        launch_close_csr(s.buf.row_ptr.data(), s.buf.pair_counts.data(), initial_clusters,
                         std::numeric_limits<int>::max(), &s.control.data()->overflow, nullptr, stream);
        ATV_CUDA_CHECK(cudaMemcpyAsync(s.h_cluster_pair_count, s.buf.row_ptr.data() + initial_clusters, sizeof(int),
                                       cudaMemcpyDeviceToHost, stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        const int initial_count = *s.h_cluster_pair_count;
        if (initial_count < 0)
            throw std::overflow_error("NeighborList: initial cluster CSR exceeds int indexing");
        const long long measured_reserve = static_cast<long long>(initial_count) * 2;
        s.pair_capacity =
            static_cast<int>(std::min({dense_limit, static_cast<long long>(std::numeric_limits<int>::max()),
                                       std::max(cluster_cap_ll, measured_reserve)}));
    }

    // Publish the clusters. Contents filled on first rebuild in launch();
    // addresses stable for the run. The CSR follows once every consumer has
    // said whether it reads it.
    pairs_.cutoff = cutoff_;
    pairs_.skin = skin_;
    pairs_.cl_orig_index = s.buf.original_index.data();
    pairs_.cl_x = s.buf.cluster_x.data();
    pairs_.cl_y = s.buf.cluster_y.data();
    pairs_.cl_z = s.buf.cluster_z.data();
    pairs_.cl_image = s.buf.images.data();
    pairs_.cl_site = s.buf.site.data();
    pairs_.box = &s.control.data()->box;
    pairs_.step_time = &s.control.data()->step_time;
    pairs_.num_clusters = nc;
    pairs_.cluster_pair_capacity = s.pair_capacity;
    pairs_.rebuilt = &s.control.data()->rebuilt;
    pairs_.generation = &s.control.data()->generation;
    pairs_.hooks = &hooks_;
    pairs_.source = &s.source;
    ++s.epoch;

    // Publish the pair list to the execution context for downstream pair
    // mirroring cpu::NeighborList.
    ctx.runtime.md.pair_list = &pairs_;
    ctx.runtime.md.neighbor_cutoff = cutoff_;
    ctx.runtime.md.exclusions_baked = false;
}

// ============================================================================
// invalidate_inputs() — reuse build()-time buffers for a different atom count
// ============================================================================
//
// A geometry or cell input change resets the active atom/cluster count (<= the
// build-time reservation) and forces a full CSR rebuild on the next launch(),
// with no allocation. (A frame whose live rows the device decides keeps the
// reservation here; `Frame::row_counts` bounds every rebuild instead.)
void NeighborList::invalidate_inputs(InputChange changes, const BuildContext& ctx)
{
    if (!has_input_change(changes, InputChange::Geometry) && !has_input_change(changes, InputChange::Cell))
        return;
    auto& s = *state_;
    const int n_active = ctx.frame.n_atoms();
    if (n_active > s.max_atoms)
    {
        throw std::runtime_error("NeighborList: " + std::to_string(n_active) + " atoms exceed the build capacity " +
                                 std::to_string(s.max_atoms));
    }
    s.num_atoms = n_active;
    s.num_clusters = (n_active + kClusterSize - 1) / kClusterSize;
    s.first_launch = true; // the atom SET changed — skin-gate cannot be trusted
    ++s.epoch;
}

// ============================================================================
// Rebuild body — enqueued into the conditional graph body (and, for the
// multi-GPU host cadence, eagerly). Same pipeline either way.
// ============================================================================

namespace
{
struct RebuildArgs
{
    NListBuffers<force_t>* buf;
    force_t* inv_cell;
    Control* control;
    Box* reference_box;
    int n;
    /// Device count of the live rows (`Frame::row_counts[1]`), or null when
    /// all `n` rows are live.
    const int* live;
    int nc;
    int capacity;
    bool periodic;
    force_t cut_skin_sq;
    double cutoff;
    double skin;
    int shared_tiles;
    bool cluster_pairs;
    int key_bits;
    /// Time of one sort if a rebuild may keep the old order, else zero.
    float sort_time;
    /// Size the buffers by the motion of each mass.
    bool sizes_buffers;
    cudaStream_t sort_stream;
    TileSource* source;

    // Even with zero search radius, 4h must fit below half the
    // shortest edge, bounded above by half the cube root of V.
    bool can_share(const Box& box) const { return box.ortho && nc > 3 * 8 * 8 * 8 / (4 * std::numbers::pi); }
};

// The device count of the live rows when a driver decides it on the device
// (`Frame::row_counts`: owned + ghost), else null (all `n` rows live).
const int* live_rows(const Frame& frame) { return frame.row_counts != nullptr ? frame.row_counts + 1 : nullptr; }

// The slot-ordered live state the gate reads and publishes.
ClusterSlots cluster_slots(NListBuffers<force_t>& b, Control* control, int nc, double cutoff)
{
    ClusterSlots slots;
    slots.orig_index = b.original_index.data();
    slots.num_slots = nc * kClusterSize;
    slots.ref_x = b.ref_x.data();
    slots.ref_y = b.ref_y.data();
    slots.ref_z = b.ref_z.data();
    slots.cl_x = b.cluster_x.data();
    slots.cl_y = b.cluster_y.data();
    slots.cl_z = b.cluster_z.data();
    slots.images = b.images.data();
    slots.image_cut = cutoff;
    slots.site = b.site.data();
    slots.box = &control->box;
    slots.buffer = b.buffer.data();
    return slots;
}

// The same for the gate of a step, which also decides about the sort.
ClusterSlots gate_slots(const RebuildArgs& a, const int* enabled, RebuildCadence cadence)
{
    ClusterSlots slots = cluster_slots(*a.buf, a.control, a.nc, a.cutoff);
    slots.enabled = enabled;
    slots.cadence = cadence;
    slots.sort_time = a.sort_time;
    slots.num_rows = a.n;
    slots.live_atoms = a.live;
    return slots;
}

void enqueue_hierarchy(const RebuildArgs& a, const LaunchContext& ctx, cudaStream_t stream ATV_REBUILD_GATE_DEFAULT)
{
    auto& b = *a.buf;
    auto& frame = ctx.frame;
    auto& motion = a.control->motion_buffers;
    RebuildStart start{ctx.runtime.host_box,
                       a.reference_box,
                       frame.box,
                       a.inv_cell,
                       a.nc,
                       a.capacity,
                       a.cut_skin_sq,
                       a.control,
                       a.can_share(ctx.runtime.host_box) ? b.pair_images.data() : nullptr,
                       cluster_slots(b, a.control, a.nc, a.cutoff),
                       a.sizes_buffers ? frame.atoms.mass : nullptr,
                       a.cutoff,
                       a.skin,
                       a.sort_time > 0};
    start.slots.num_rows = a.n;
    start.slots.live_atoms = a.live;
    const auto begin = [&](SkinGateHandle handle) {
        const int grid = start.mass != nullptr ? grid_size(start.slots.num_slots) : 1;
        begin_rebuild_k<<<grid, kDefaultBlock, 0, stream>>>(start, handle ATV_REBUILD_GATE_ARG);
        ATV_CUDA_CHECK(cudaGetLastError());
    };
    const auto sort = [&](cudaStream_t on ATV_REBUILD_GATE_PARAM) {
        launch_compute_spatial_keys<force_t>(frame.atoms.x, frame.atoms.y, frame.atoms.z, a.n, a.live, a.inv_cell,
                                             a.periodic, b.spatial_keys.data(), b.atom_indices.data(),
                                             on ATV_REBUILD_GATE_ARG);
        launch_radix_sort(b.spatial_keys.data(), b.spatial_sorted.data(), b.atom_indices.data(),
                          b.indices_sorted.data(), a.n, a.key_bits, b.sort_temp, on ATV_REBUILD_GATE_ARG);
    };
#ifdef ATV_GPU_HIP
    begin({});
    // The gate clears both flags in a step without a rebuild.
    sort(stream, rebuild_gate != nullptr && start.keeps_order ? &a.control->sort : rebuild_gate);
#else
    if (start.keeps_order && graph_capture::active(stream))
    {
        graph_capture::splice_conditional(stream, a.sort_stream, cudaGraphCondTypeIf, begin,
                                          [&](cudaStream_t body, cudaGraphConditionalHandle) { sort(body); });
    }
    else
    {
        start.keeps_order = false;
        begin({});
        sort(stream);
    }
#endif
    // The cluster-pair CSR tells images by the boxes of the stored positions.
    const bool nearest = !a.cluster_pairs;
    const SearchLayout search{start.mass, motion.size, b.buffer.data(), nearest, ctx.runtime.host_box};
    launch_scatter_and_aabb<force_t>(b.indices_sorted.data(), frame.atoms.x, frame.atoms.y, frame.atoms.z, a.n, a.live,
                                     a.nc, b.cluster_x.data(), b.cluster_y.data(), b.cluster_z.data(),
                                     b.original_index.data(), b.atom_slot.data(), b.cluster_count.data(),
                                     b.aabb_min_x.data(), b.aabb_min_y.data(), b.aabb_min_z.data(), b.aabb_max_x.data(),
                                     b.aabb_max_y.data(), b.aabb_max_z.data(), stream, search ATV_REBUILD_GATE_ARG);
    // The new layout's cluster images (the gate computed the old one's).
    launch_refresh_clusters<force_t>(cluster_slots(b, a.control, a.nc, a.cutoff), frame.atoms.x, frame.atoms.y,
                                     frame.atoms.z, ctx.runtime.host_box, stream ATV_REBUILD_GATE_ARG);
    ClusterBounds bounds{b.aabb_min_x.data(), b.aabb_min_y.data(), b.aabb_min_z.data(),
                         b.aabb_max_x.data(), b.aabb_max_y.data(), b.aabb_max_z.data()};
    launch_large_cluster_bounds(bounds, a.nc, b.large_bounds.data(), stream,
                                nearest ? &ctx.runtime.host_box : nullptr ATV_REBUILD_GATE_ARG);
    launch_snapshot_ref_slots(b.cluster_x.data(), b.cluster_y.data(), b.cluster_z.data(), b.ref_x.data(),
                              b.ref_y.data(), b.ref_z.data(), a.nc * kClusterSize, stream ATV_REBUILD_GATE_ARG);
}

void enqueue_csr(const RebuildArgs& a, const LaunchContext& ctx, cudaStream_t stream ATV_REBUILD_GATE_DEFAULT)
{
    auto& b = *a.buf;
    auto& frame = ctx.frame;
    ClusterBounds bounds{b.aabb_min_x.data(), b.aabb_min_y.data(), b.aabb_min_z.data(),
                         b.aabb_max_x.data(), b.aabb_max_y.data(), b.aabb_max_z.data()};
    launch_count_cluster_pairs<force_t>(bounds, b.large_bounds.data(), a.nc, a.periodic, a.cut_skin_sq,
                                        ctx.runtime.host_box, b.pair_counts.data(), stream ATV_REBUILD_GATE_ARG);
#ifdef ATV_GPU_HIP
    if (rebuild_gate != nullptr)
    {
        gated_exclusive_sum<kDefaultBlock>
            <<<1, kDefaultBlock, 0, stream>>>(b.pair_counts.data(), b.row_ptr.data(), a.nc, rebuild_gate);
        ATV_CUDA_CHECK(cudaGetLastError());
    }
    else
    {
#endif
        launch_exclusive_sum(b.pair_counts.data(), b.row_ptr.data(), a.nc, b.prefix_temp, stream);
#ifdef ATV_GPU_HIP
    }
#endif
    launch_close_csr(b.row_ptr.data(), b.pair_counts.data(), a.nc, a.capacity, &a.control->overflow, frame.force_fault,
                     stream ATV_REBUILD_GATE_ARG);
    // The estimate only sizes the first pass. The device strides over
    // the actual CSR even if density, active rows or the box change.
    const int ordinary_tiles = a.capacity / 2 + a.capacity % 2;
    const auto* image_control = a.can_share(ctx.runtime.host_box) ? a.control : nullptr;
    launch_fill_cluster_pairs<force_t>(bounds, b.large_bounds.data(), a.nc, a.periodic, a.cut_skin_sq,
                                       ctx.runtime.host_box, b.row_ptr.data(), b.col_idx.data(), b.owner.data(),
                                       image_control, &a.control->overflow, stream ATV_REBUILD_GATE_ARG);
    launch_compute_csr_masks<force_t>(b.cluster_x.data(), b.cluster_y.data(), b.cluster_z.data(), b.row_ptr.data(),
                                      b.col_idx.data(), b.owner.data(), b.original_index.data(), image_control, a.nc,
                                      a.shared_tiles ? a.shared_tiles : ordinary_tiles, a.cut_skin_sq,
                                      ctx.runtime.host_box, b.interaction_mask.data(), stream ATV_REBUILD_GATE_ARG);
    launch_bake_csr_exclusions(b.row_ptr.data(), b.col_idx.data(), b.original_index.data(), b.atom_slot.data(), a.n,
                               a.live, a.nc, ctx.runtime.md.excl_offsets, ctx.runtime.md.excl_partners,
                               ctx.runtime.md.s_excl, b.interaction_mask.data(), stream ATV_REBUILD_GATE_ARG);
}

// The whole rebuild. Returns whether the list leaves out excluded pairs.
bool enqueue_rebuild(const RebuildArgs& a, const LaunchContext& ctx, const RebuildHooks& hooks,
                     cudaStream_t stream ATV_REBUILD_GATE_DEFAULT)
{
    const auto& md = ctx.runtime.md;
    const bool excludes = md.excl_offsets != nullptr && md.s_excl == 0.0;
    enqueue_hierarchy(a, ctx, stream ATV_REBUILD_GATE_ARG);
    if (a.cluster_pairs)
        enqueue_csr(a, ctx, stream ATV_REBUILD_GATE_ARG);
    auto& b = *a.buf;
    auto& source = *a.source;
    source.x = b.ref_x.data();
    source.y = b.ref_y.data();
    source.z = b.ref_z.data();
    source.orig_index = b.original_index.data();
    source.atom_slot = b.atom_slot.data();
    source.bounds = {b.aabb_min_x.data(), b.aabb_min_y.data(), b.aabb_min_z.data(),
                     b.aabb_max_x.data(), b.aabb_max_y.data(), b.aabb_max_z.data()};
    source.large_bounds = b.large_bounds.data();
    source.num_clusters = a.nc;
    source.num_rows = a.n;
    source.live_atoms = a.live;
    source.periodic = a.periodic;
    source.cutoff = static_cast<force_t>(a.cutoff);
    source.buffer = b.buffer.data();
    source.largest_buffer = &a.control->motion_buffers.largest;
    source.box = ctx.runtime.host_box;
    source.excl_offsets = excludes ? md.excl_offsets : nullptr;
    source.excl_partners = excludes ? md.excl_partners : nullptr;
    for (const auto& hook : hooks.list)
        hook.enqueue(stream ATV_REBUILD_GATE_ARG);
    return excludes;
}

void check_graph(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        cuda::throw_error(e, std::string("NeighborList: ") + what);
}
} // namespace

// ============================================================================
// launch() — one graph launch: device skin gate + conditional rebuild
// ============================================================================

// Consumers declare what they read while they are built, so the first
// launch is the first to know. A demand that arrives later rebuilds a list
// without the CSR.
void NeighborList::publish_cluster_pairs_()
{
    auto& s = *state_;
    const bool wanted = hooks_.cluster_pairs();
    if (wanted && !s.cluster_pairs)
    {
        // The consumers are built after the list, so the first launch, before
        // the loop, is where their answer is known.
        s.buf.resize_pairs(std::max(s.pair_capacity, 1));
        s.first_launch = true;
    }
    s.cluster_pairs = wanted;
    pairs_.cl_row_ptr = wanted ? s.buf.row_ptr.data() : nullptr;
    pairs_.cl_col_idx = wanted ? s.buf.col_idx.data() : nullptr;
    pairs_.cl_mask = wanted ? s.buf.interaction_mask.data() : nullptr;
}

// Each mass class gets its own buffer where a step moves atoms by less than the
// skin, as in MD, and where no reader needs one radius for all. An explicit
// reserve was counted for that radius.
bool NeighborList::sizes_buffers_(const Context& ctx) const
{
    return ctx.md.md_cadence && !rebuild_on_request_ && !state_->cluster_pairs && cluster_pair_capacity_ == 0;
}

void NeighborList::launch(const LaunchContext& ctx)
{
    auto& s = *state_;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    auto& frame = ctx.frame;

    // Re-publish the pair list (address is stable across the run). num_clusters
    // can change between runs via invalidate_inputs(), so republish it too
    // (the force kernel sizes its grid from pairs_.num_clusters).
    ctx.runtime.md.pair_list = &pairs_;
    const int n = s.num_atoms;
    const int nc = s.num_clusters;
    pairs_.num_clusters = nc;
    if (n > s.max_atoms)
        throw std::runtime_error("NeighborList: active atoms exceed build capacity");
    publish_cluster_pairs_();

    // rRESPA level 0 (ghosts refreshed after each innermost drift): republish
    // the slot positions; the skin decision is the outermost level's, once per
    // step.
    if (ctx.runtime.md.respa_level >= 0)
    {
        launch_refresh_clusters<force_t>(cluster_slots(s.buf, s.control.data(), nc, cutoff_), frame.atoms.x,
                                         frame.atoms.y, frame.atoms.z, ctx.runtime.host_box, stream);
        return;
    }

    // Multi-GPU owns the cadence: rebuilds are issued explicitly; a launch
    // only republishes (an input change without an issued rebuild still
    // rebuilds once, on that loop's host path).
    if (rebuild_on_request_)
    {
        if (s.first_launch)
        {
            rebuild_issue(ctx);
        }
        else
        {
            launch_refresh_clusters<force_t>(cluster_slots(s.buf, s.control.data(), nc, cutoff_), frame.atoms.x,
                                             frame.atoms.y, frame.atoms.z, ctx.runtime.host_box, stream);
        }
        return;
    }

    const RebuildArgs args{&s.buf,
                           s.d_inv_cell.data(),
                           s.control.data(),
                           s.reference_box.data(),
                           n,
                           live_rows(ctx.frame),
                           nc,
                           s.pair_capacity,
                           s.periodic,
                           s.cut_skin_sq,
                           cutoff_,
                           skin_,
                           shared_image_tiles(nc, s.pair_capacity, s.cut_skin_sq, ctx.runtime.host_box),
                           s.cluster_pairs,
                           s.key_bits,
                           s.cluster_pairs ? 0.F : s.sort_time,
                           sizes_buffers_(ctx.runtime),
                           s.sort_stream,
                           &s.source};
    // Only MD drifts by less than the skin per step. Every other loop moves
    // atoms freely and checks on each launch.
    const RebuildCadence cadence =
        ctx.runtime.md.md_cadence ? RebuildCadence{every_, delay_, check_} : RebuildCadence{};
    // Device-decided rebuilds are counted on the device (profiling only).
    unsigned long long* rebuilds =
        ctx.runtime.profile ? ctx.runtime.profile->counter(Metric::neighbor_rebuilds) : nullptr;
#ifdef ATV_GPU_HIP
    if (s.first_launch)
        ATV_CUDA_CHECK(cudaMemsetAsync(&s.control.data()->force, 1, sizeof(int), stream));
    launch_hip_skin_gate(gate_slots(args, ctx.runtime.opt.enabled, cadence), frame.atoms.x, frame.atoms.y,
                         frame.atoms.z, skin_, ctx.runtime.host_box, s.reference_box.data(), s.control.data(), stream);
    const int* rebuild_gate = &s.control.data()->rebuilt;
    s.exclusions_baked = enqueue_rebuild(args, ctx, hooks_, stream, rebuild_gate);
    count_rebuild(rebuilds, stream, rebuild_gate);
    s.first_launch = false;
    ctx.runtime.md.exclusions_baked = s.exclusions_baked;
#else
    // Inside a step segment the gate and the conditional rebuild join the
    // step graph: one launch for the whole step instead of a graph of our
    // own (each separately launched conditional graph costs ~16 us of idle
    // device time on GH200). The forced first rebuild never gets here
    // (graph_capturable() is false until it ran).
    if (graph_capture::active(stream))
    {
        graph_capture::splice_conditional(
            stream, s.capture_stream, cudaGraphCondTypeIf,
            [&](cudaGraphConditionalHandle handle) {
                launch_skin_gate<force_t>(gate_slots(args, ctx.runtime.opt.enabled, cadence), frame.atoms.x,
                                          frame.atoms.y, frame.atoms.z, skin_, ctx.runtime.host_box,
                                          s.reference_box.data(), s.control.data(), handle, stream);
            },
            [&](cudaStream_t body, cudaGraphConditionalHandle) {
                s.exclusions_baked = enqueue_rebuild(args, ctx, hooks_, body);
                count_rebuild(rebuilds, body);
            });
        ctx.runtime.md.exclusions_baked = s.exclusions_baked;
        return;
    }

    const GraphKey key{n,
                       nc,
                       frame.atoms.x,
                       frame.atoms.y,
                       frame.atoms.z,
                       frame.box,
                       frame.force_fault,
                       ctx.runtime.host_box.resident,
                       ctx.runtime.host_box.ortho,
                       args.shared_tiles,
                       ctx.runtime.md.excl_offsets,
                       ctx.runtime.md.excl_partners,
                       ctx.runtime.md.s_excl,
                       hooks_.version,
                       rebuilds,
                       ctx.runtime.opt.enabled,
                       cadence,
                       args.sizes_buffers};
    if (!s.step_graph.ready() || !(s.key == key))
    {
        s.release_graph();
        auto* const cs = s.capture_stream;
        constexpr auto mode = cudaStreamCaptureModeThreadLocal;
        // One capture per ring slot: a graph with a conditional node can be
        // instantiated only once.
        auto make = [&](int) -> cudaGraph_t {
            cudaGraph_t graph = nullptr;
            check_graph(cudaGraphCreate(&graph, 0), "graph create");
            try
            {
                cudaGraphConditionalHandle handle = 0;
                check_graph(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault),
                            "conditional handle");
                // Root: the skin gate, which sets the handle for this launch.
                check_graph(cudaStreamBeginCaptureToGraph(cs, graph, nullptr, nullptr, 0, mode), "capture gate");
                try
                {
                    launch_skin_gate<force_t>(gate_slots(args, ctx.runtime.opt.enabled, cadence), frame.atoms.x,
                                              frame.atoms.y, frame.atoms.z, skin_, ctx.runtime.host_box,
                                              s.reference_box.data(), s.control.data(), handle, cs);
                }
                catch (...)
                {
                    cudaGraph_t discard = nullptr;
                    cudaStreamEndCapture(cs, &discard);
                    throw;
                }
                cudaGraph_t captured = nullptr;
                check_graph(cudaStreamEndCapture(cs, &captured), "end gate");
                std::size_t roots = 1;
                cudaGraphNode_t gate = nullptr;
                check_graph(cudaGraphGetRootNodes(graph, &gate, &roots), "gate node");
                if (roots != 1)
                    throw std::logic_error("NeighborList: skin gate must be one kernel node");

                // IF(rebuild): the whole pipeline.
                cudaGraphNodeParams params{};
                params.type = cudaGraphNodeTypeConditional;
                params.conditional.handle = handle;
                params.conditional.type = cudaGraphCondTypeIf;
                params.conditional.size = 1;
                cudaGraphNode_t branch = nullptr;
                check_graph(cudaGraphAddNode(&branch, graph, &gate, nullptr, 1, &params), "conditional node");
                cudaGraph_t body = params.conditional.phGraph_out[0];
                check_graph(cudaStreamBeginCaptureToGraph(cs, body, nullptr, nullptr, 0, mode), "capture rebuild");
                try
                {
                    s.exclusions_baked = enqueue_rebuild(args, ctx, hooks_, cs);
                    count_rebuild(rebuilds, cs);
                }
                catch (...)
                {
                    cudaGraph_t discard = nullptr;
                    cudaStreamEndCapture(cs, &discard);
                    throw;
                }
                check_graph(cudaStreamEndCapture(cs, &captured), "end rebuild");
            }
            catch (...)
            {
                cudaGraphDestroy(graph);
                throw;
            }
            return graph;
        };
        try
        {
            s.step_graph.build(make);
        }
        catch (...)
        {
            s.release_graph();
            throw;
        }
        s.key = key;
    }

    // The first launch after build or an input change always rebuilds.
    if (s.first_launch)
        ATV_CUDA_CHECK(cudaMemsetAsync(&s.control.data()->force, 1, sizeof(int), stream));
    s.first_launch = false;
    ATV_CUDA_CHECK(s.step_graph.launch(stream));
    ctx.runtime.md.exclusions_baked = s.exclusions_baked;
#endif
}

// ============================================================================
// rebuild_issue() — multi-GPU concurrent reneighbor
// ============================================================================
//
// Cluster rebuild (same pipeline as the single-GPU graph body) on the multi-GPU
// driver's cadence. Nothing is read back: the CSR capacity verdict stays on the
// device (an outgrown reserve empties the CSR and raises ForceFault::kCapacity,
// freezing the run), and the live row count comes from `Frame::row_counts`.

void NeighborList::rebuild_issue(const LaunchContext& ctx)
{
    auto& s = *state_;
    auto* stream = static_cast<cudaStream_t>(ctx.runtime.stream);
    ctx.runtime.md.pair_list = &pairs_;
    const int n = s.num_atoms;
    const int nc = s.num_clusters;
    pairs_.num_clusters = nc;
    publish_cluster_pairs_();
    const RebuildArgs args{&s.buf,
                           s.d_inv_cell.data(),
                           s.control.data(),
                           s.reference_box.data(),
                           n,
                           live_rows(ctx.frame),
                           nc,
                           s.pair_capacity,
                           s.periodic,
                           s.cut_skin_sq,
                           cutoff_,
                           skin_,
                           shared_image_tiles(nc, s.pair_capacity, s.cut_skin_sq, ctx.runtime.host_box),
                           s.cluster_pairs,
                           s.key_bits,
                           0.F,
                           false,
                           s.sort_stream,
                           &s.source};
    ctx.runtime.md.exclusions_baked = enqueue_rebuild(args, ctx, hooks_, stream);
    launch_publish_generation(s.control.data(), stream);
    s.first_launch = false;
}

// ============================================================================
// destroy() — release build-time resources
// ============================================================================

void NeighborList::destroy(const DestroyContext& ctx)
{
    pairs_ = {};
    hooks_.required = false;
    ctx.runtime.md.pair_list = nullptr;
    ctx.runtime.md.neighbor_cutoff = 0;
    ctx.runtime.md.exclusions_baked = false;
    // Graph, capture stream, pinned scratch and DeviceVectors are released by
    // the State destructor.
    state_.reset();
}

// ============================================================================
// Constructor / move / introspection
// ============================================================================

NeighborList::NeighborList(double cutoff, std::optional<double> skin, int every, int delay, bool check)
    : cutoff_(cutoff), skin_(skin.value_or(units::UnitSystem::lj().skin)), skin_explicit_(skin.has_value()),
      every_(every), delay_(delay), check_(check)
{
    if (!std::isfinite(cutoff_) || cutoff_ <= 0 || !std::isfinite(skin_) || skin_ < 0)
        throw std::invalid_argument("NeighborList: give a positive finite cutoff and a finite skin of at least 0");
    if (every_ < 1 || delay_ < 0)
        throw std::invalid_argument("NeighborList: `every` must be at least 1 and `delay` at least 0");
}

void NeighborList::set_cluster_pair_capacity(int entries)
{
    if (entries < 0)
        throw std::invalid_argument("NeighborList: the cluster pair capacity must not be negative");
    cluster_pair_capacity_ = entries;
}

NeighborList::~NeighborList() = default;
NeighborList::NeighborList(NeighborList&&) noexcept = default;
NeighborList& NeighborList::operator=(NeighborList&&) noexcept = default;

bool NeighborList::graph_capturable() const
{
    return state_ && !rebuild_on_request_ && !state_->first_launch &&
           (state_->cluster_pairs || !hooks_.cluster_pairs());
}

std::uint64_t NeighborList::graph_epoch() const { return state_ ? (state_->epoch << 32) ^ hooks_.version : 0; }

int NeighborList::rebuild_count() const
{
    if (!state_)
        return 0;
    int count = 0;
    ATV_CUDA_CHECK(cudaMemcpy(&count, &state_->control.data()->rebuilds, sizeof(int), cudaMemcpyDeviceToHost));
    return count;
}

int NeighborList::candidate_tiles() const
{
    if (!state_ || !state_->cluster_pairs)
        return 0;
    int count = 0;
    ATV_CUDA_CHECK(
        cudaMemcpy(&count, state_->buf.row_ptr.data() + state_->num_clusters, sizeof(int), cudaMemcpyDeviceToHost));
    return count;
}

} // namespace ATV::cuda
