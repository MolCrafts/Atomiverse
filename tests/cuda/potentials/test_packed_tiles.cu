/// @file tests/cuda/potentials/test_packed_tiles.cu
/// @brief Unit tests of the cluster-tile engine
///        (src/cuda/potentials/internal/cluster_tile.cuh) and of its search,
///        `internal::search_tiles` (src/cuda/potentials/internal/packed_tiles.cuh,
///        src/cuda/potentials/packed_tiles.cu): the tiles and the listed pairs
///        together hold each pair of a direct search once, and give its
///        forces, energy, virial and curvature. The list holds them until the
///        next rebuild, and a kept order of the atoms changes no force.
#include "../../../src/cuda/neighbor/cluster_bounds.cuh"
#include "../../../src/cuda/potentials/internal/cluster_tile.cuh"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_kernel.cuh"
#include "cuda/precision_helpers.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace ATV;

namespace
{
constexpr double kCut = 7;
constexpr double kSkin = 1;
constexpr double kAlpha = 0.35;
constexpr int kLanes = 32;

template <class T>
std::vector<T> read_device(const T* data, std::size_t size)
{
    std::vector<T> host(size);
    if (size)
        ATV_CUDA_CHECK(cudaMemcpy(host.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

template <class T>
struct DeviceArray
{
    T* data = nullptr;
    explicit DeviceArray(std::size_t size)
    {
        ATV_CUDA_CHECK(cudaMalloc(&data, size * sizeof(T)));
        ATV_CUDA_CHECK(cudaMemset(data, 0, size * sizeof(T)));
    }
    explicit DeviceArray(const std::vector<T>& values) : DeviceArray(values.size())
    {
        ATV_CUDA_CHECK(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
};

struct Case
{
    std::string name;
    Mat3 cell;
};

// In the last cell, half the edge is less than the radius of the search plus
// that of a cluster, so a cluster can meet two images of another.
std::vector<Case> cells()
{
    Mat3 skew = Mat3::diagonal(38, 34, 36);
    skew(0, 1) = 14;
    skew(0, 2) = -9;
    skew(1, 2) = 11;
    return {{"orthorhombic", Mat3::diagonal(34, 36, 40)}, {"triclinic", skew}, {"small", Mat3::diagonal(17, 18, 17)}};
}

// Atoms on a jittered lattice of the cell. Atoms i and i+1 exclude each
// other unless i+1 is a multiple of 5, and so do i and i+600: partners both
// inside a cluster and far from it.
struct System
{
    Mat3 cell;
    cpu::Frame frame;
    std::vector<int> offsets{0}, partners;

    explicit System(const Mat3& h) : cell(h), frame(0)
    {
        std::array<int, 3> side{};
        for (int d = 0; d < 3; ++d)
            side[d] = static_cast<int>(h(d, d) / 2.2);
        // Leave the last cluster partly filled.
        int n = side[0] * side[1] * side[2];
        n -= n % kLanes == 0 ? 1 : 0;
        frame = cpu::Frame(n);
        frame.box.set_cell(h);
        std::uint64_t state = 12345;
        const auto uniform = [&state] {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
        };
        for (int i = 0; i < n; ++i)
        {
            const std::array<int, 3> site{i / (side[1] * side[2]), i / side[2] % side[1], i % side[2]};
            std::array<double, 3> s{};
            for (int d = 0; d < 3; ++d)
                s[d] = (site[d] + 0.25 + 0.5 * uniform()) / side[d];
            for (int d = 0; d < 3; ++d)
            {
                const auto& key = d == 0 ? kAtom_x : (d == 1 ? kAtom_y : kAtom_z);
                frame.span(key)[i] = h(d, 0) * s[0] + h(d, 1) * s[1] + h(d, 2) * s[2];
            }
            frame.span(kAtom_mass)[i] = 1;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_charge)[i] = (i % 2 ? -1 : 1) * (0.3 + 0.7 * uniform());
            frame.span(kAtom_tag)[i] = i;
            for (const int j : {i - 600, i - 1, i + 1, i + 600})
            {
                if (j >= 0 && j < n && excluded(i, j))
                    partners.push_back(j);
            }
            offsets.push_back(static_cast<int>(partners.size()));
        }
        frame.rebuild_tag_index(0, n);
    }
    [[nodiscard]] int size() const { return static_cast<int>(offsets.size()) - 1; }
    static bool excluded(int i, int j)
    {
        const int gap = std::abs(i - j);
        return gap == 600 || (gap == 1 && std::max(i, j) % 5 != 0);
    }

    [[nodiscard]] std::array<double, 3> position(int i) const
    {
        return {frame.span(kAtom_x)[i], frame.span(kAtom_y)[i], frame.span(kAtom_z)[i]};
    }

    // Put atom i at the copy of r that lies in the cell.
    void place(int i, std::array<double, 3> r)
    {
        const Mat3 inverse = frame.box.inv_cell();
        std::array<double, 3> s{};
        for (int k = 0; k < 3; ++k)
            s[k] = std::floor(inverse(k, 0) * r[0] + inverse(k, 1) * r[1] + inverse(k, 2) * r[2]);
        for (int a = 0; a < 3; ++a)
            r[a] -= cell(a, 0) * s[0] + cell(a, 1) * s[1] + cell(a, 2) * s[2];
        frame.span(kAtom_x)[i] = r[0];
        frame.span(kAtom_y)[i] = r[1];
        frame.span(kAtom_z)[i] = r[2];
    }

    // Nearest image of r_j - r_i. The search radius is below half of every
    // plane spacing, so any pair inside it has a rounded image.
    [[nodiscard]] std::array<double, 3> separation(int i, int j) const
    {
        const std::array<double, 3> d{frame.span(kAtom_x)[j] - frame.span(kAtom_x)[i],
                                      frame.span(kAtom_y)[j] - frame.span(kAtom_y)[i],
                                      frame.span(kAtom_z)[j] - frame.span(kAtom_z)[i]};
        const Mat3 inverse = frame.box.inv_cell();
        std::array<double, 3> r = d;
        for (int k = 0; k < 3; ++k)
        {
            const double image = std::nearbyint(inverse(k, 0) * d[0] + inverse(k, 1) * d[1] + inverse(k, 2) * d[2]);
            for (int a = 0; a < 3; ++a)
                r[a] -= cell(a, k) * image;
        }
        return r;
    }
};

// The system on the device with a neighbor list, ready to launch.
struct Device
{
    ATV::cuda::Backend backend;
    ATV::cuda::NeighborList list{kCut, kSkin};
    DeviceArray<int> offsets, partners;

    explicit Device(System& system) : offsets(system.offsets), partners(system.partners)
    {
        backend.init();
        backend.materialize(system.frame);
        auto& md = runtime().md;
        md.md_cadence = true;
        md.setup_only = true; // No measured sparse limit: the test sets it.
        md.excl_offsets = offsets.data;
        md.excl_partners = partners.data;
        md.s_excl = 0;
        list.build(build_context());
    }
    ~Device()
    {
        list.destroy({runtime(), backend.frame()});
        backend.shutdown();
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ATV::cuda::Context& runtime() { return backend.context(); }
    ATV::cuda::BuildContext build_context() { return {runtime(), backend.frame()}; }
    ATV::cuda::LaunchContext launch_context() { return {runtime(), backend.frame(), 0, 0}; }
    cudaStream_t stream() { return static_cast<cudaStream_t>(runtime().stream); }

    // What a step writes: the positions and the cell.
    void move_to(const System& system)
    {
        auto& frame = backend.frame();
        const auto write = [&system](ATV::cuda::pos_t* to, const auto& from) {
            std::vector<ATV::cuda::pos_t> values(system.size());
            for (int i = 0; i < system.size(); ++i)
                values[i] = static_cast<ATV::cuda::pos_t>(from[i]);
            ATV_CUDA_CHECK(cudaMemcpy(to, values.data(), values.size() * sizeof(values[0]), cudaMemcpyHostToDevice));
        };
        write(frame.atoms.x, system.frame.span(kAtom_x));
        write(frame.atoms.y, system.frame.span(kAtom_y));
        write(frame.atoms.z, system.frame.span(kAtom_z));
        std::array<ATV::cuda::geom_t, 9> cell{};
        for (int k = 0; k < 9; ++k)
            cell[k] = system.cell(k / 3, k % 3);
        ATV_CUDA_CHECK(cudaMemcpy(frame.box, cell.data(), sizeof(cell), cudaMemcpyHostToDevice));
        ATV::cuda::Box box;
        box.assign_cell(cell.data());
        auto* resident = const_cast<ATV::cuda::Box*>(runtime().host_box.resident);
        ATV_CUDA_CHECK(cudaMemcpy(resident, &box, sizeof(box), cudaMemcpyHostToDevice));
    }

    // Launch the list as in a step whose pair kernels take `step_time`.
    bool launch_list(float step_time)
    {
        ATV_CUDA_CHECK(cudaMemcpy(list.pairs().step_time, &step_time, sizeof(float), cudaMemcpyHostToDevice));
        list.launch(launch_context());
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream()));
        return read_device(list.pairs().rebuilt, 1)[0] != 0;
    }
    std::vector<int> order()
    {
        const auto& source = *list.pairs().source;
        return read_device(source.orig_index, std::size_t(source.num_clusters) * kLanes);
    }
};

// Storage of one search, as the engine reserves it.
struct Storage
{
    DeviceArray<ATV::cuda::internal::PackedCounts> counts{1};
    DeviceArray<int> ci, j;
    DeviceArray<std::uint32_t> masks;
    DeviceArray<int2> pairs;
    DeviceArray<ATV::cuda::ForceFault> fault{1};
    ATV::cuda::internal::PackedTiles tiles;

    Storage(int capacity, int pair_capacity, int limit)
        : ci(capacity), j(std::size_t(capacity) * kLanes), masks(std::size_t(capacity) * kLanes), pairs(pair_capacity)
    {
        tiles = {counts.data, ci.data, j.data, masks.data, pairs.data, capacity, pair_capacity, limit};
    }
};

struct Found
{
    int tiles = 0, listed = 0;
    std::vector<std::pair<int, int>> pairs; // Atom rows, low first, sorted.
};

Found search(Device& device, Storage& out)
{
    const auto& source = *device.list.pairs().source;
    ATV::cuda::internal::search_tiles(source, out.tiles, out.fault.data, device.stream());
    ATV_CUDA_CHECK(cudaStreamSynchronize(device.stream()));
    const auto counts = read_device(out.counts.data, 1)[0];
    EXPECT_EQ(counts.found_tiles, 0);
    EXPECT_EQ(counts.found_pairs, 0);
    const auto rows = read_device(source.orig_index, std::size_t(source.num_clusters) * kLanes);
    Found found{counts.tiles, 0, {}};
    const auto add = [&](int a, int b) { found.pairs.emplace_back(std::minmax(rows.at(a), rows.at(b))); };
    const auto ci = read_device(out.ci.data, counts.tiles);
    const auto j = read_device(out.j.data, std::size_t(counts.tiles) * kLanes);
    const auto masks = read_device(out.masks.data, std::size_t(counts.tiles) * kLanes);
    for (int t = 0; t < counts.tiles; ++t)
    {
        for (int i = 0; i < kLanes; ++i)
        {
            for (int c = 0; c < kLanes; ++c)
            {
                if (masks[t * kLanes + i] >> c & 1)
                    add(ci[t] * kLanes + i, j[t * kLanes + c]);
            }
        }
    }
    for (const int2 pair : read_device(out.pairs.data, counts.pairs))
    {
        if (pair.x < 0)
            continue;
        ++found.listed;
        add(pair.x, pair.y);
    }
    std::ranges::sort(found.pairs);
    return found;
}

// Direct sum of q_i q_j erfc(alpha r)/r over the pairs that are not excluded.
struct Coulomb
{
    std::vector<std::array<double, 3>> force, magnitude;
    double energy = 0, energy_scale = 0;
    std::array<double, 3> virial{};
    double virial_scale = 0;

    explicit Coulomb(const System& system) : force(system.size()), magnitude(system.size())
    {
        const int n = system.size();
        const auto charge = system.frame.span(kAtom_charge);
        for (int i = 0; i < n; ++i)
        {
            for (int j = i + 1; j < n; ++j)
            {
                const auto d = system.separation(i, j);
                const double r = std::hypot(d[0], d[1], d[2]);
                if (r >= kCut || System::excluded(i, j))
                    continue;
                const double ar = kAlpha * r;
                const double qq = charge[i] * charge[j];
                const double u = qq * std::erfc(ar) / r;
                const double f = (u + qq * 2 * kAlpha * std::exp(-ar * ar) * std::numbers::inv_sqrtpi) / (r * r);
                energy += u;
                energy_scale += std::abs(u);
                for (int a = 0; a < 3; ++a)
                {
                    force[j][a] += f * d[a];
                    force[i][a] -= f * d[a];
                    magnitude[i][a] += std::abs(f) * r;
                    magnitude[j][a] += std::abs(f) * r;
                    virial[a] += f * d[a] * d[a];
                }
                virial_scale += std::abs(f) * r * r;
            }
        }
    }

    // Displacements carry the rounding of FP32 coordinates of up to
    // about 50 A, relative to distances of 1 A and more.
    static double tolerance(double scale) { return atv_test::tolerance<ATV::cuda::pos_t>(1e-9, 200 * scale); }

    void expect_equal(const System& system, Device& device) const
    {
        const auto scalars = read_device(device.backend.frame().scalars, 1)[0];
        EXPECT_NEAR(scalars.energy_pair, energy, tolerance(energy_scale));
        for (int a = 0; a < 3; ++a)
            EXPECT_NEAR(scalars.stress[a], virial[a], tolerance(virial_scale));
        cpu::Frame result = system.frame;
        device.backend.retrieve(result);
        for (int i = 0; i < system.size(); ++i)
        {
            EXPECT_NEAR(result.span(kAtom_fx)[i], force[i][0], tolerance(magnitude[i][0])) << i;
            EXPECT_NEAR(result.span(kAtom_fy)[i], force[i][1], tolerance(magnitude[i][1])) << i;
            EXPECT_NEAR(result.span(kAtom_fz)[i], force[i][2], tolerance(magnitude[i][2])) << i;
        }
    }
};

// Each pair once, all that the radius holds and no excluded one. Coordinates
// may be stored in FP32, so the edge itself is open.
void expect_direct_search(const System& system, const Found& found)
{
    EXPECT_EQ(std::ranges::adjacent_find(found.pairs), found.pairs.end()) << "a pair was found twice";
    constexpr double kEdge = 1e-4;
    int missing = 0;
    int wrong = 0;
    const int n = system.size();
    auto next = found.pairs.begin();
    for (int i = 0; i < n; ++i)
    {
        for (int j = i; j < n; ++j)
        {
            const bool have = next != found.pairs.end() && *next == std::pair(i, j);
            next += have;
            const auto d = system.separation(i, j);
            const double r = std::hypot(d[0], d[1], d[2]);
            const bool allowed = i != j && !System::excluded(i, j);
            missing += allowed && r < kCut + kSkin - kEdge && !have;
            wrong += have && (!allowed || r > kCut + kSkin + kEdge);
        }
    }
    EXPECT_EQ(missing, 0);
    EXPECT_EQ(wrong, 0);
    EXPECT_EQ(next, found.pairs.end());
}
} // namespace

TEST(PackedTiles, SearchTilesFindsEachPairOnceInTilesOrList)
{
    for (const auto& [name, cell] : cells())
    {
        SCOPED_TRACE(name);
        System system(cell);
        Device device(system);
        // A hook that reads the clusters only: no CSR is built for it.
        device.list.pairs().hooks->add(
            &device, [](void* ATV_REBUILD_GATE_PARAM) {}, ATV::cuda::RebuildHooks::Reads::clusters);
        device.list.launch(device.launch_context());
        ATV_CUDA_CHECK(cudaStreamSynchronize(device.stream()));
        EXPECT_EQ(device.list.pairs().cl_mask, nullptr);
        const int clusters = device.list.pairs().num_clusters;

        Storage dense(clusters * clusters, 1, 0);
        const auto tiles = search(device, dense);
        EXPECT_EQ(tiles.listed, 0);
        expect_direct_search(system, tiles);

        Storage sparse(clusters * clusters, clusters * clusters * kLanes, 5);
        const auto split = search(device, sparse);
        EXPECT_GT(split.listed, 0);
        EXPECT_LT(split.tiles, tiles.tiles);
        EXPECT_EQ(split.pairs, tiles.pairs);

        // A list that is too short gives its columns back to the tiles.
        Storage full(clusters * clusters, split.listed / 2, 5);
        const auto rest = search(device, full);
        EXPECT_GT(rest.listed, 0);
        EXPECT_LE(rest.listed, split.listed / 2);
        EXPECT_EQ(rest.pairs, tiles.pairs);
        EXPECT_EQ(read_device(full.fault.data, 1)[0].kinds, 0u);

        // Too few tiles is a fault, and the result is empty.
        Storage small(tiles.tiles - 1, 1, 0);
        const auto none = search(device, small);
        EXPECT_EQ(none.tiles, 0);
        const auto fault = read_device(small.fault.data, 1)[0];
        EXPECT_EQ(fault.kinds, ATV::cuda::ForceFault::kCapacity);
        EXPECT_EQ(fault.required, tiles.tiles);
        device.list.pairs().hooks->remove(&device);
    }
}

TEST(PackedTiles, LaunchBuildsClusterPairsOnlyForTheirReaders)
{
    System system(cells()[0].cell);
    Device device(system);
    auto& hooks = *device.list.pairs().hooks;
    hooks.add(&device, [](void* ATV_REBUILD_GATE_PARAM) {}, ATV::cuda::RebuildHooks::Reads::clusters);
    device.list.launch(device.launch_context());
    EXPECT_EQ(device.list.pairs().cl_row_ptr, nullptr);
    EXPECT_EQ(device.list.candidate_tiles(), 0);

    // A reader that comes later gets a complete list at the next launch.
    hooks.require_cluster_pairs();
    device.list.launch(device.launch_context());
    ATV_CUDA_CHECK(cudaStreamSynchronize(device.stream()));
    EXPECT_NE(device.list.pairs().cl_row_ptr, nullptr);
    EXPECT_NE(device.list.pairs().cl_mask, nullptr);
    EXPECT_GT(device.list.candidate_tiles(), device.list.pairs().num_clusters);
    hooks.remove(&device);
}

TEST(PackedTiles, ListColumnsKeepsForcesEnergyVirialAndCurvature)
{
    for (const auto& [name, cell] : cells())
    {
        SCOPED_TRACE(name);
        System system(cell);
        const int n = system.size();
        const Coulomb expected(system);
        // (Hu), the Laplacian and its gradient, seven columns of n rows. The
        // pair term has its own tests: here the list must change nothing.
        std::vector<double> field(3 * n);
        for (int k = 0; k < 3 * n; ++k)
            field[k] = std::sin(1.7 * k);
        DeviceArray<double> u(field);
        std::vector<double> from_tiles;
        for (const int limit : {0, 5})
        {
            SCOPED_TRACE(limit);
            Device device(system);
            auto ctx = device.launch_context();
            ctx.energy_requested = true;
            ctx.stress_requested = true;
            ATV::cuda::internal::ClusterTileEngine<ATV::cuda::tile::Coulomb> engine;
            engine.build(device.build_context(), {{1, kAlpha, kCut * kCut}, device.backend.frame().atoms.charge}, 0);
            device.list.launch(ctx);
            if (limit > 0)
                engine.list_columns(limit, device.stream());
            engine.compute(ctx, kCut * kCut);
            ATV_CUDA_CHECK(cudaStreamSynchronize(device.stream()));
            EXPECT_EQ(engine.listed_pairs() > 0, limit > 0);
            expected.expect_equal(system, device);
            DeviceArray<double> rows(7 * std::size_t(n));
            const auto column = [&](int k) { return rows.data + std::size_t(k) * n; };
            engine.curvature(ctx, kCut * kCut,
                             {n, u.data, u.data + n, u.data + 2 * n, column(0), column(1), column(2), column(3),
                              column(4), column(5), column(6)});
            ATV_CUDA_CHECK(cudaStreamSynchronize(device.stream()));
            const auto curvature = read_device(rows.data, 7 * std::size_t(n));
            if (limit == 0)
                from_tiles = curvature;
            const double largest =
                std::abs(*std::ranges::max_element(from_tiles, {}, [](double v) { return std::abs(v); }));
            EXPECT_GT(largest, 0);
            for (std::size_t k = 0; k < curvature.size(); ++k)
                EXPECT_NEAR(curvature[k], from_tiles[k], Coulomb::tolerance(largest)) << k;
            engine.destroy();
        }
    }
}

// The skin is divided among the atoms by the motion of their mass. The light
// atoms and the massless sites move five times as far as the heavy atoms while
// the cell shrinks. The old list must hold every pair inside the cutoff in the
// last step before each rebuild.
TEST(PackedTiles, LaunchRebuildsBeforeAnyPairInsideCutoffIsMissing)
{
    const auto cases = cells();
    for (const auto& [name, cell] : {cases[0], cases[1]})
    {
        SCOPED_TRACE(name);
        System system(cell);
        const int n = system.size();
        for (int i = 0; i < n; ++i)
            system.frame.span(kAtom_mass)[i] = i % 4 == 0 ? (i % 8 == 0 ? 0 : 1) : 16;
        Device device(system);
        device.list.pairs().hooks->add(
            &device, [](void* ATV_REBUILD_GATE_PARAM) {}, ATV::cuda::RebuildHooks::Reads::clusters);
        const int clusters = device.list.pairs().num_clusters;
        Storage storage(clusters * clusters, 1, 0);

        ASSERT_TRUE(device.launch_list(1));
        Found found = search(device, storage);
        System old = system;
        constexpr double kFast = 0.06;
        int rebuilds = 0;
        int listed_at = 0;
        int longest = 0;
        for (int step = 1; step <= 45; ++step)
        {
            constexpr double kShrink = 0.9999;
            for (int k = 0; k < 9; ++k)
                system.cell(k / 3, k % 3) *= kShrink;
            system.frame.box.set_cell(system.cell);
            for (int i = 0; i < n; ++i)
            {
                // Straight paths in all directions, the same in every step.
                const double speed = i % 4 == 0 ? kFast : 0.2 * kFast;
                const double up = std::cos(2.4 * i);
                const double around = 1.7 * i;
                auto r = system.position(i);
                r[0] = kShrink * r[0] + speed * std::sqrt(1 - up * up) * std::cos(around);
                r[1] = kShrink * r[1] + speed * std::sqrt(1 - up * up) * std::sin(around);
                r[2] = kShrink * r[2] + speed * up;
                system.place(i, r);
            }
            device.move_to(system);
            if (device.launch_list(1))
            {
                ++rebuilds;
                int missing = 0;
                for (int i = 0; i < n; ++i)
                {
                    for (int j = i + 1; j < n; ++j)
                    {
                        const auto d = old.separation(i, j);
                        missing += d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < kCut * kCut && !System::excluded(i, j) &&
                                   !std::ranges::binary_search(found.pairs, std::pair(i, j));
                    }
                }
                EXPECT_EQ(missing, 0) << "step " << step;
                found = search(device, storage);
                listed_at = step;
            }
            longest = std::max(longest, step - listed_at);
            old = system;
        }
        EXPECT_GE(rebuilds, 3);
        // With equal buffers no list would outlive half the skin.
        EXPECT_GT(longest * kFast, 0.5 * kSkin);
        device.list.pairs().hooks->remove(&device);
    }
}

// A rebuild may keep the order of the atoms. Their clusters then reach across
// the edges of the cell, and the forces must not change.
TEST(PackedTiles, LaunchKeepsForcesWithAnOrderFromBeforeAtomsCrossedTheCell)
{
    for (const auto& [name, cell] : cells())
    {
        SCOPED_TRACE(name);
        System system(cell);
        const auto engine_for = [&](Device& device, auto& engine) {
            engine.build(device.build_context(), {{1, kAlpha, kCut * kCut}, device.backend.frame().atoms.charge}, 0);
        };
        const auto compute = [](Device& device, auto& engine) {
            auto ctx = device.launch_context();
            ctx.energy_requested = true;
            ctx.stress_requested = true;
            engine.list_columns(5, device.stream());
            engine.compute(ctx, kCut * kCut);
            ATV_CUDA_CHECK(cudaStreamSynchronize(device.stream()));
        };
        Device kept(system);
        ATV::cuda::internal::ClusterTileEngine<ATV::cuda::tile::Coulomb> kept_engine;
        engine_for(kept, kept_engine);
        ASSERT_TRUE(kept.launch_list(1));
        const auto order = kept.order();
        for (int i = 0; i < system.size(); ++i)
        {
            auto r = system.position(i);
            r[0] += 5 + 0.4 * std::sin(1.7 * i);
            r[1] += -4 + 0.4 * std::sin(2.9 * i);
            r[2] += 3 + 0.4 * std::sin(4.3 * i);
            system.place(i, r);
        }
        kept.move_to(system);
        // The pair kernels were as fast as after the sort: none is due.
        ASSERT_TRUE(kept.launch_list(1));
        EXPECT_EQ(kept.order(), order);
        compute(kept, kept_engine);

        Device fresh(system);
        ATV::cuda::internal::ClusterTileEngine<ATV::cuda::tile::Coulomb> fresh_engine;
        engine_for(fresh, fresh_engine);
        ASSERT_TRUE(fresh.launch_list(1));
        EXPECT_NE(fresh.order(), order);
        compute(fresh, fresh_engine);

        const Coulomb expected(system);
        expected.expect_equal(system, kept);
        expected.expect_equal(system, fresh);

        // Kernels that lost far more time than a sort takes bring one.
        for (int i = 0; i < system.size(); ++i)
        {
            auto r = system.position(i);
            r[0] += 2;
            system.place(i, r);
        }
        kept.move_to(system);
        ASSERT_TRUE(kept.launch_list(1e6F));
        EXPECT_NE(kept.order(), order);
        kept_engine.destroy();
        fresh_engine.destroy();
    }
}
