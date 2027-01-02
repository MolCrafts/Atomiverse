/// @file tests/cuda/neighbor/test_neighbor_list.cu
/// @brief Unit tests of `cuda::NeighborList` (cuda/neighbor/neighbor_list.cuh,
///        src/cuda/neighbor/neighbor_list.cu), driven through a `cuda::Backend`
///        so the component instance stays addressable:
///        - the cluster-pair CSR + interaction masks `launch()` publishes
///          (completeness inside the search radius, far-pair rejection,
///          skewed cells);
///        - Verlet-skin rebuild gating: `launch()` skips the rebuild pipeline
///          while per-atom displacement stays below `skin/2`, the trigger
///          shrinks with cell strain (LAMMPS `Neighbor::check_distance`
///          corner shrink), and a cell change that consumes the skin rebuilds;
///        - profiled launches add device-decided rebuilds to the site's
///          `neighbor_rebuilds` counter;
///        - an outgrown CSR reserve raises `ForceFault::kCapacity` and leaves
///          an empty list instead of throwing in `launch()`.
///
/// The gate is decided on the device for the current step and selects a
/// conditional rebuild graph; the host never reads it.
/// `cuda::NeighborList::rebuild_count()` reads the device rebuild counter.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/plan.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"

using namespace ATV;

namespace
{

/// Build a frozen LJ-style lattice — uniform spacing, zero velocities.
/// No forces are added (test drives NeighborList in isolation), so
/// positions are pure inputs that don't evolve between launch() calls.
cpu::Frame make_frozen_lattice(int n_side, double spacing)
{
    int n = n_side * n_side * n_side;
    double box_len = static_cast<double>(n_side) * spacing;

    cpu::Frame frame(n);
    int idx = 0;
    for (int ix = 0; ix < n_side; ++ix)
    {
        for (int iy = 0; iy < n_side; ++iy)
        {
            for (int iz = 0; iz < n_side; ++iz)
            {
                frame.span(kAtom_x)[idx] = (static_cast<double>(ix) + 0.5) * spacing;
                frame.span(kAtom_y)[idx] = (static_cast<double>(iy) + 0.5) * spacing;
                frame.span(kAtom_z)[idx] = (static_cast<double>(iz) + 0.5) * spacing;
                frame.span(kAtom_mass)[idx] = 1.0;
                frame.span(kAtom_type)[idx] = 0;
                frame.span(kAtom_vx)[idx] = 0.0;
                frame.span(kAtom_vy)[idx] = 0.0;
                frame.span(kAtom_vz)[idx] = 0.0;
                ++idx;
            }
        }
    }
    frame.box = cpu::Box::cubic(box_len);
    return frame;
}

double min_image_r2(double dx, double dy, double dz, double L)
{
    auto wrap = [L](double d) {
        d -= L * std::nearbyint(d / L);
        return d;
    };
    dx = wrap(dx);
    dy = wrap(dy);
    dz = wrap(dz);
    return dx * dx + dy * dy + dz * dz;
}

/// @brief Cluster-pair CSR, masks and original indices copied to the host.
struct HostPairList
{
    int nc = 0;
    std::vector<int> row_ptr, col, orig;
    std::vector<std::uint64_t> masks;

    explicit HostPairList(const ATV::cuda::PairList& pl) : nc(pl.num_clusters)
    {
        const int CS = ATV::cuda::kNeighborClusterSize;
        const int MW = ATV::cuda::kClusterMaskWords;
        row_ptr.resize(nc + 1);
        cudaMemcpy(row_ptr.data(), pl.cl_row_ptr, (nc + 1) * sizeof(int), cudaMemcpyDeviceToHost);
        col.resize(row_ptr[nc]);
        cudaMemcpy(col.data(), pl.cl_col_idx, col.size() * sizeof(int), cudaMemcpyDeviceToHost);
        orig.resize(static_cast<std::size_t>(nc) * CS);
        cudaMemcpy(orig.data(), pl.cl_orig_index, orig.size() * sizeof(int), cudaMemcpyDeviceToHost);
        masks.resize(col.size() * MW);
        cudaMemcpy(masks.data(), pl.cl_mask, masks.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost);
    }

    /// @return Every (i, j) carried by a set mask bit, i < j.
    [[nodiscard]] std::vector<std::pair<int, int>> pairs() const
    {
        const int CS = ATV::cuda::kNeighborClusterSize;
        std::vector<std::pair<int, int>> out;
        for (int ci = 0; ci < nc; ++ci)
        {
            for (int p = row_ptr[ci]; p < row_ptr[ci + 1]; ++p)
            {
                for (int si = 0; si < CS; ++si)
                {
                    const int ai = orig[ci * CS + si];
                    const std::uint32_t bits = ATV::cuda::cluster_mask_jbits(masks.data(), p, si);
                    for (int sj = 0; sj < CS; ++sj)
                    {
                        const int aj = orig[col[p] * CS + sj];
                        if (ai >= 0 && aj >= 0 && ai != aj && (bits & (1u << sj)))
                            out.emplace_back(std::min(ai, aj), std::max(ai, aj));
                    }
                }
            }
        }
        std::ranges::sort(out);
        const auto repeated = std::ranges::unique(out);
        out.erase(repeated.begin(), repeated.end());
        return out;
    }
};

int rebuilds_after_strain(double edge, double move)
{
    auto frame = make_frozen_lattice(4, 1.5); // box 6.0
    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    cuda::NeighborList nl{3.0, 0.9};
    PlanBuilder<cuda::Component> builder;
    builder.add({0, 0, &nl});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);
    cuda::BuildContext bctx{backend.context(), backend.frame()};
    nl.build(bctx);
    backend.step(0);
    backend.sync();
    EXPECT_EQ(nl.rebuild_count(), 1);
    frame.box = cpu::Box::orthorhombic(edge, edge, edge);
    frame.span(kAtom_x)[5] += move;
    backend.materialize(frame);
    backend.step(1);
    backend.sync();
    const int count = nl.rebuild_count();
    cuda::DestroyContext dctx{backend.context(), backend.frame()};
    nl.destroy(dctx);
    backend.shutdown();
    return count;
}

} // namespace

// ── Published cluster-pair CSR and masks ───────────────────────────────────

// NOLINTNEXTLINE(readability-function-cognitive-complexity): the check visits every pair of every tile.
TEST(NeighborList, LaunchMasksCoverSearchRadiusAndClearFarBits)
{
    // Large spacing → sparse: many cluster-pair slots outside search radius.
    constexpr int n_side = 4;
    constexpr double spacing = 4.0;
    constexpr double cutoff = 5.0;
    constexpr double skin = 0.5;
    const double r_search = cutoff + skin;
    const double r_search_sq = r_search * r_search;

    auto frame = make_frozen_lattice(n_side, spacing);
    const int n = n_side * n_side * n_side;
    const double L = static_cast<double>(n_side) * spacing;

    ATV::cuda::Backend backend;
    backend.init();
    backend.materialize(frame);

    ATV::cuda::NeighborList nl{cutoff, skin};
    PlanBuilder<ATV::cuda::Component> builder;
    builder.add({0, 0, &nl});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);

    ATV::cuda::BuildContext bctx{backend.context(), backend.frame()};
    nl.build(bctx);
    backend.step(0);
    backend.sync();

    const ATV::cuda::PairList* pl = backend.context().md.pair_list;
    ASSERT_NE(pl, nullptr);
    ASSERT_NE(pl->cl_row_ptr, nullptr);
    ASSERT_NE(pl->cl_col_idx, nullptr);
    ASSERT_NE(pl->cl_orig_index, nullptr);
    ASSERT_NE(pl->cl_mask, nullptr);
    ASSERT_GT(pl->num_clusters, 0);

    const int nc = pl->num_clusters;
    const int CS = ATV::cuda::kNeighborClusterSize;
    const int MW = ATV::cuda::kClusterMaskWords;

    std::vector<int> row_ptr(nc + 1);
    cudaMemcpy(row_ptr.data(), pl->cl_row_ptr, (nc + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    const int npairs = row_ptr[nc];
    ASSERT_GT(npairs, 0);

    std::vector<int> col(npairs);
    cudaMemcpy(col.data(), pl->cl_col_idx, npairs * sizeof(int), cudaMemcpyDeviceToHost);

    std::vector<int> orig(static_cast<std::size_t>(nc) * CS);
    cudaMemcpy(orig.data(), pl->cl_orig_index, orig.size() * sizeof(int), cudaMemcpyDeviceToHost);

    std::vector<std::uint64_t> masks(static_cast<std::size_t>(npairs) * MW);
    cudaMemcpy(masks.data(), pl->cl_mask, masks.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost);

    // Host positions
    std::vector<double> x(n);
    std::vector<double> y(n);
    std::vector<double> z(n);
    for (int i = 0; i < n; ++i)
    {
        x[i] = frame.span(kAtom_x)[i];
        y[i] = frame.span(kAtom_y)[i];
        z[i] = frame.span(kAtom_z)[i];
    }

    // Some mask bits must be clear on this sparse lattice (not all-ones).
    bool any_zero_bit = false;
    bool any_set_bit = false;
    for (int p = 0; p < npairs; ++p)
    {
        for (int w = 0; w < MW; ++w)
        {
            std::uint64_t word = masks[static_cast<std::size_t>(p) * MW + w];
            if (word != ~std::uint64_t{0})
                any_zero_bit = true;
            if (word != 0)
                any_set_bit = true;
        }
    }
    EXPECT_TRUE(any_zero_bit) << "masks look all-ones (0xFF memset path)";
    EXPECT_TRUE(any_set_bit) << "masks all zero";

    // Completeness: every atom pair with r < r_search appears as a set mask bit
    // in some cluster-pair expansion (FULL list → may appear twice).
    auto has_pair = [&](int ai, int aj) -> bool {
        for (int ci = 0; ci < nc; ++ci)
        {
            int si = -1;
            for (int s = 0; s < CS; ++s)
            {
                if (orig[ci * CS + s] == ai)
                {
                    si = s;
                    break;
                }
            }
            if (si < 0)
                continue;
            for (int p = row_ptr[ci]; p < row_ptr[ci + 1]; ++p)
            {
                int cj = col[p];
                for (int sj = 0; sj < CS; ++sj)
                {
                    if (orig[cj * CS + sj] != aj)
                        continue;
                    std::uint32_t bits = ATV::cuda::cluster_mask_jbits(masks.data(), p, si);
                    if (bits & (1u << sj))
                        return true;
                }
            }
        }
        return false;
    };

    int missing = 0;
    int checked = 0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            if (i == j)
                continue;
            double r2 = min_image_r2(x[j] - x[i], y[j] - y[i], z[j] - z[i], L);
            if (r2 >= r_search_sq)
                continue;
            ++checked;
            if (!has_pair(i, j))
                ++missing;
        }
    }
    EXPECT_GT(checked, 0);
    EXPECT_EQ(missing, 0) << "missing " << missing << " of " << checked << " pairs under search radius";

    ATV::cuda::DestroyContext dctx{backend.context(), backend.frame()};
    nl.destroy(dctx);
    backend.shutdown();
}

TEST(NeighborList, LaunchKeepsEveryPairOfSkewCellAndRejectsFarClusters)
{
    // Strongly tilted LAMMPS-form cell (upper-triangular H: lattice vectors
    // are the columns a = (L,0,0), b = (xy,0.9L,0), c = (xz,yz,1.1L)),
    // atoms hugging every face, a final
    // partial cluster (509 atoms) and sparse random placement that yields
    // wide clusters. Pairs at the search radius ± 1e-4 A are present.
    // Liquid number density (~0.1 / A^3) so clusters are compact, as in MD.
    constexpr int n = 6337; // not a multiple of 32: partial final cluster
    constexpr double L = 40.0;
    constexpr double cutoff = 6.0;
    constexpr double skin = 1.0;
    const double rs = cutoff + skin;
    Mat3 cell = Mat3::diagonal(L, 0.9 * L, 1.1 * L);
    cell(0, 1) = 0.45 * L;  // xy
    cell(0, 2) = 0.30 * L;  // xz
    cell(1, 2) = -0.40 * L; // yz
    cpu::Frame frame(n);
    frame.box.set_cell(cell);
    std::uint64_t state = 12345;
    auto uniform = [&state] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    };
    std::vector<std::array<double, 3>> frac(n);
    for (int i = 0; i < n; ++i)
    {
        for (int d = 0; d < 3; ++d)
            frac[i][d] = uniform();
        if (i % 7 == 0)
        { // hug one face (alternating sides and axes)
            const int d = (i / 7) % 3;
            frac[i][d] = (i / 21) % 2 ? 1e-6 : 1.0 - 1e-6;
        }
    }
    // Critical pairs: partner placed at exactly rs ∓ 1e-4 A along x.
    for (int k = 0; k < 8; ++k)
    {
        const int a = 3 + 2 * k;
        const int b = a + 1;
        const double offset = rs + (k % 2 ? 1e-4 : -1e-4);
        frac[b] = frac[a];
        frac[b][0] += offset / L;
        frac[b][0] -= std::floor(frac[b][0]);
    }
    std::vector<std::array<double, 3>> pos(n);
    for (int i = 0; i < n; ++i)
    {
        for (int a = 0; a < 3; ++a)
        {
            double r = 0;
            for (int k = 0; k < 3; ++k)
                r += cell(a, k) * frac[i][k];
            pos[i][a] = r;
            const auto& key = a == 0 ? kAtom_x : (a == 1 ? kAtom_y : kAtom_z);
            frame.span(key)[i] = r;
        }
    }
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_mass)[i] = 1.0;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_tag)[i] = i;
    }
    frame.rebuild_tag_index(0, n);

    ATV::cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    ATV::cuda::NeighborList nl{cutoff, skin};
    PlanBuilder<ATV::cuda::Component> builder;
    builder.add({0, 0, &nl});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);
    ATV::cuda::BuildContext bctx{backend.context(), backend.frame()};
    nl.build(bctx);
    backend.step(0);
    backend.sync();
    const ATV::cuda::PairList* pl = backend.context().md.pair_list;
    ASSERT_NE(pl, nullptr);
    const HostPairList host(*pl);
    const auto found = host.pairs();

    const Mat3 inv = frame.box.inv_cell();
    int missing = 0;
    int expected = 0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            double s[3];
            for (int k = 0; k < 3; ++k)
            {
                s[k] = 0;
                for (int a = 0; a < 3; ++a)
                    s[k] += inv(k, a) * (pos[j][a] - pos[i][a]);
            }
            // rs is below half of every plane spacing, so the rounded
            // fractional image is the exact minimum image of any pair that
            // lies inside the search radius.
            double best = 0;
            for (int a = 0; a < 3; ++a)
            {
                double r = 0;
                for (int k = 0; k < 3; ++k)
                    r += cell(a, k) * (s[k] - std::nearbyint(s[k]));
                best += r * r;
            }
            if (best >= rs * rs * (1 - 1e-9))
                continue;
            ++expected;
            if (!std::ranges::binary_search(found, std::make_pair(i, j)))
                ++missing;
        }
    }
    EXPECT_GT(expected, 0);
    EXPECT_EQ(missing, 0) << missing << " of " << expected << " pairs inside the search radius are absent";
    // The bound must actually reject far cluster pairs.
    const long long all = static_cast<long long>(host.nc) * host.nc;
    EXPECT_LT(static_cast<long long>(host.col.size()), all / 2)
        << "candidate tiles " << host.col.size() << " of " << all;
    std::printf("skew cell: %d clusters, %zu candidate tiles of %lld, %d pairs\n", host.nc, host.col.size(), all,
                expected);

    ATV::cuda::DestroyContext dctx{backend.context(), backend.frame()};
    nl.destroy(dctx);
    backend.shutdown();
}

// ── Verlet-skin rebuild gate ───────────────────────────────────────────────

TEST(NeighborList, LaunchSkipsRebuildForFrozenLattice)
{
    // Build a frozen 64-atom cubic lattice. We drive only the
    // NeighborList (no integrator, no forces), so positions never
    // change → per-atom displacement is exactly zero → the skin gate
    // should never fire after the initial build.
    //
    // Geometry choices:
    //   n_side=4 (64 atoms) — smallest cube whose periodic images
    //                         cleanly separate at box_len = 2·cutoff.
    //   spacing=1.5         — box_len = 6.0 = 2·cutoff exactly.
    //   skin = 0.3·cutoff   — the default in `NeighborList(cutoff)`,
    //                         giving half_skin = 0.45.
    auto frame = make_frozen_lattice(4, 1.5); // 64 atoms, box_len=6.0
    const double cutoff = 3.0;
    const double skin = 0.9; // half_skin = 0.45

    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);

    // Construct the NeighborList stand-alone so we keep a stable handle
    // to query `rebuild_count()` after the run. (The categorical
    // `cuda::md::MD::set_neighbor` would move the component into the
    // driver's Plan, hiding it.)
    cuda::NeighborList nl{cutoff, skin};
    PlanBuilder<cuda::Component> builder;
    builder.add({0, 0, &nl});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);

    cuda::BuildContext bctx{backend.context(), backend.frame()};
    nl.build(bctx);

    // Sanity: build() does not count as a launch; rebuild_count starts at 0
    EXPECT_EQ(nl.rebuild_count(), 0);

    const int n_steps = 30;
    for (int step = 0; step < n_steps; ++step)
    {
        backend.step(step);
    }
    backend.sync();

    // The first launch always rebuilds; the current-step gate then sees
    // exactly zero displacement on every later step.
    EXPECT_EQ(nl.rebuild_count(), 1) << "Skin gate should suppress rebuilds for a frozen lattice (got "
                                     << nl.rebuild_count() << " rebuilds over " << n_steps << " steps)";

    cuda::DestroyContext dctx{backend.context(), backend.frame()};
    nl.destroy(dctx);
    backend.shutdown();
}

TEST(NeighborList, LaunchRebuildsWhenDisplacementExceedsHalfSkin)
{
    // Same geometry as `LaunchSkipsRebuildForFrozenLattice`. We perturb
    // atom 0 by 0.5 Å (just above half_skin = 0.45) so the gate must
    // fire on the next-launch-after-lag.
    auto frame = make_frozen_lattice(4, 1.5);
    const double cutoff = 3.0;
    const double skin = 0.9; // half_skin = 0.45

    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);

    cuda::NeighborList nl{cutoff, skin};
    PlanBuilder<cuda::Component> builder;
    builder.add({0, 0, &nl});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);

    cuda::BuildContext bctx{backend.context(), backend.frame()};
    nl.build(bctx);

    // Initial launch — rebuilds.
    backend.step(0);
    backend.sync();
    int initial = nl.rebuild_count();
    EXPECT_EQ(initial, 1);

    // Perturb one atom by 0.5 (> half_skin=0.45) on the device side.
    // The simplest way: re-materialize the frame after editing the
    // host copy.
    frame.span(kAtom_x)[0] += 0.5;
    backend.materialize(frame);

    // The gate decides on the current positions: the very next launch
    // rebuilds, and the one after sees the new reference and skips.
    backend.step(1);
    backend.sync();
    EXPECT_EQ(nl.rebuild_count(), 2) << "Skin gate must rebuild after a "
                                        "displacement of 0.5 > half_skin=0.45 "
                                        "(got "
                                     << nl.rebuild_count() << " rebuilds)";
    backend.step(2);
    backend.sync();
    EXPECT_EQ(nl.rebuild_count(), 2);

    cuda::DestroyContext dctx{backend.context(), backend.frame()};
    nl.destroy(dctx);
    backend.shutdown();
}

TEST(NeighborList, LaunchCountsDeviceRebuildsIntoProfileSite)
{
    // As `LaunchRebuildsWhenDisplacementExceedsHalfSkin`, profiled: the
    // two device-decided rebuilds reach the site's `neighbor_rebuilds`
    // counter at retrieve, the skipped launch adds none.
    auto frame = make_frozen_lattice(4, 1.5);
    cuda::Backend backend;
    backend.enable_profiling(ProfileLevel::components);
    backend.init();
    backend.materialize(frame);
    cuda::NeighborList nl{3.0, 0.9};
    PlanBuilder<cuda::Component> builder;
    builder.add({0, 0, &nl});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);
    cuda::BuildContext bctx{backend.context(), backend.frame()};
    nl.build(bctx);
    backend.step(0);
    backend.sync();
    frame.span(kAtom_x)[0] += 0.5;
    backend.materialize(frame);
    backend.step(1);
    backend.step(2);
    backend.retrieve(frame);
    const Profile& profile = backend.profile();
    std::uint64_t rebuilds = 0;
    std::uint64_t calls = 0;
    for (std::size_t i = 0; i < profile.size(); ++i)
    {
        const auto id = static_cast<SiteId>(i);
        if (profile.key(id).component != "neighbor_list")
            continue;
        calls += profile.stat(id).calls;
        rebuilds += profile.metrics(id)[static_cast<std::size_t>(Metric::neighbor_rebuilds)];
    }
    EXPECT_EQ(calls, 3u);
    EXPECT_EQ(rebuilds, 2u);
    EXPECT_EQ(nl.rebuild_count(), 2);
    cuda::DestroyContext dctx{backend.context(), backend.frame()};
    nl.destroy(dctx);
    backend.shutdown();
}

#ifndef ATV_GPU_HIP
namespace
{
__global__ void widen_cell(cuda::geom_t* cell) { cell[0] = 40; }

class WidenCell final : public cuda::Component
{
  public:
    [[nodiscard]] std::string name() const override { return "widen_cell"; }
    [[nodiscard]] bool changes_box(int) const override { return true; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void launch(const cuda::LaunchContext& ctx) override
    {
        widen_cell<<<1, 1, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(ctx.frame.box);
        ASSERT_EQ(cudaSuccess, cudaGetLastError());
    }
};
} // namespace

TEST(NeighborList, LaunchResizesCapturedMaskGridWhenCellChangesInPlace)
{
    // For 250 clusters and a 4 Angstrom search, the estimated maximum
    // separation exceeds half the short edge at 32 Angstrom but fits at 40.
    auto frame = make_frozen_lattice(20, 1.5);
    frame.box = cpu::Box::orthorhombic(32, 40, 40);
    cuda::NeighborList nl{3.0, 1.0};
    constexpr int clusters = 20 * 20 * 20 / cuda::kNeighborClusterSize;
    nl.set_cluster_pair_capacity(clusters * clusters);
    WidenCell widen;
    cuda::Backend backend;
    backend.init();
    PlanBuilder<cuda::Component> builder;
    builder.add({slot_of(md::Phase::neighbor), 0, &nl});
    builder.add({slot_of(md::Phase::end_of_step), 0, &widen});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    plan.kind = PhaseKind::MD;
    backend.load(plan);
    backend.materialize(frame);
    backend.build_components();

    // A dense reserve makes the grid for masks (one warp per tile)
    // larger than every grid for atoms or clusters in this rebuild.
    unsigned blocks = 0;
    nl.pairs().hooks->add(&blocks, [&](void* stream) {
        cudaStreamCaptureStatus status{};
        cudaGraph_t graph = nullptr;
        ASSERT_EQ(cudaSuccess, cudaStreamGetCaptureInfo(static_cast<cudaStream_t>(stream), &status, nullptr, &graph));
        ASSERT_NE(graph, nullptr);
        std::size_t count = 0;
        ASSERT_EQ(cudaSuccess, cudaGraphGetNodes(graph, nullptr, &count));
        std::vector<cudaGraphNode_t> nodes(count);
        ASSERT_EQ(cudaSuccess, cudaGraphGetNodes(graph, nodes.data(), &count));
        blocks = 0;
        for (auto node : nodes)
        {
            cudaGraphNodeType type{};
            ASSERT_EQ(cudaSuccess, cudaGraphNodeGetType(node, &type));
            if (type != cudaGraphNodeTypeKernel)
                continue;
            cudaKernelNodeParams params{};
            ASSERT_EQ(cudaSuccess, cudaGraphKernelNodeGetParams(node, &params));
            blocks = std::max(blocks, params.gridDim.x);
        }
    });
    auto launch = [&] {
        nl.launch({backend.context(), backend.frame(), 0, 0});
        backend.sync();
        return blocks;
    };
    const auto narrow = launch();
    frame.box = cpu::Box::cubic(40);
    backend.refresh_inputs(frame);
    const auto wide = launch();
    EXPECT_GT(wide, 0u);
    EXPECT_LT(wide, narrow);
    frame.box = cpu::Box::orthorhombic(32, 40, 40);
    backend.refresh_inputs(frame);
    EXPECT_EQ(launch(), narrow);

    // Replay the narrow graph after the device writer has expanded
    // the cell. Retrieval checkpoints the result, so the continuation
    // has no caller edit that would invalidate a stale step graph.
    const auto* resident = backend.context().host_box.resident;
    backend.step(0);
    backend.step(1);
    backend.retrieve(frame);
    EXPECT_EQ(blocks, narrow);
    EXPECT_EQ(backend.context().host_box.resident, resident);
    EXPECT_EQ(backend.context().host_box.length(0), 40);
    backend.load(plan);
    ASSERT_EQ(backend.validate_inputs(frame), InputChange::None);
    backend.refresh_inputs(frame);
    backend.step(2);
    backend.sync();
    EXPECT_EQ(blocks, wide);
    EXPECT_EQ(launch(), wide);
    nl.pairs().hooks->remove(&blocks);
    backend.shutdown();
}
#endif

TEST(NeighborList, LaunchIgnoresSubSkinCellStrain)
{
    // Each edge +0.2: the hi corner moves 0.35 < skin 0.9.
    EXPECT_EQ(rebuilds_after_strain(6.2, 0.0), 1);
}

TEST(NeighborList, LaunchShrinksDisplacementTriggerByCellStrain)
{
    // Trigger 0.5 (0.9 - 0.346) = 0.277: 0.35 (below half skin 0.45)
    // rebuilds, 0.2 does not.
    EXPECT_EQ(rebuilds_after_strain(6.2, 0.35), 2);
    EXPECT_EQ(rebuilds_after_strain(6.2, 0.2), 1);
    // Unchanged cell: 0.35 stays inside the half skin.
    EXPECT_EQ(rebuilds_after_strain(6.0, 0.35), 1);
}

TEST(NeighborList, LaunchRebuildsWhenCellChangeConsumesSkin)
{
    // Each edge +0.6: the hi corner moves 1.04 > skin.
    EXPECT_EQ(rebuilds_after_strain(6.6, 0.0), 2);
}

// ── MD cadence: the constructor shared with `cpu::NeighborList` ────────

namespace
{
/// Steps (0-based) on which a frozen lattice rebuilds in an MD plan.
std::vector<int> rebuild_steps(cuda::NeighborList nl, ATV::PhaseKind kind)
{
    auto frame = make_frozen_lattice(4, 1.5);
    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    PlanBuilder<cuda::Component> builder;
    builder.add({0, 0, &nl});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    plan.kind = kind;
    backend.load(plan);
    nl.build({backend.context(), backend.frame()});
    std::vector<int> steps;
    int seen = 0;
    for (int step = 0; step < 8; ++step)
    {
        backend.step(step);
        backend.sync();
        if (nl.rebuild_count() != seen)
            steps.push_back(step);
        seen = nl.rebuild_count();
    }
    nl.destroy({backend.context(), backend.frame()});
    backend.shutdown();
    return steps;
}
} // namespace

TEST(NeighborList, ConstructorRejectsInvalidCadence)
{
    EXPECT_THROW((cuda::NeighborList{3.0, -1.0}), std::invalid_argument);
    EXPECT_THROW((cuda::NeighborList{3.0, 0.9, 0}), std::invalid_argument);
    EXPECT_THROW((cuda::NeighborList{3.0, 0.9, 1, -1}), std::invalid_argument);
}

TEST(NeighborList, SetClusterPairCapacityRejectsNegativeCount)
{
    cuda::NeighborList nl{3.0};
    EXPECT_THROW(nl.set_cluster_pair_capacity(-1), std::invalid_argument);
}

TEST(NeighborList, LaunchAppliesEveryAndDelayInMdOnly)
{
    using Steps = std::vector<int>;
    using List = cuda::NeighborList;
    const auto md = ATV::PhaseKind::MD;
    // `check = false` rebuilds on each eligible step without any motion.
    EXPECT_EQ(rebuild_steps(List{3.0, 0.9, 3, 0, false}, md), (Steps{0, 3, 6}));
    // The first multiple of 2 not below 3 is 4.
    EXPECT_EQ(rebuild_steps(List{3.0, 0.9, 2, 3, false}, md), (Steps{0, 4}));
    EXPECT_EQ(rebuild_steps(List{3.0, 0.9, 1, 0, true}, md), (Steps{0}));
    EXPECT_EQ(rebuild_steps(List{3.0, 0.9, 3, 0, false}, ATV::PhaseKind::Minimizer), (Steps{0}));
}

// ── Reserve overflow is a device fault, not a host check ───────────────────

TEST(NeighborList, LaunchRaisesCapacityFaultAndEmptiesListOnOutgrownReserve)
{
    // Two clusters whose full directed CSR needs four entries; reserve one.
    auto frame = make_frozen_lattice(4, 1.5);
    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);

    cuda::NeighborList nl{3.0, 0.9};
    nl.set_cluster_pair_capacity(1);
    PlanBuilder<cuda::Component> builder;
    builder.add({0, 0, &nl});
    auto plan = builder.build(ATV::slot_count<md::Phase>());
    backend.load(plan);
    cuda::BuildContext bctx{backend.context(), backend.frame()};
    nl.build(bctx);

    backend.step(0); // launch() itself must not throw or read back
    backend.step(1);
    backend.sync();
    backend.step(2); // folds the completed fault copies in
    backend.sync();
    EXPECT_TRUE(backend.fault_observed());
    EXPECT_EQ(nl.candidate_tiles(), 0) << "an outgrown reserve must leave an empty CSR, never a partial one";

    cuda::ForceFault fault{};
    ASSERT_EQ(cudaSuccess, cudaMemcpy(&fault, backend.frame().force_fault, sizeof(fault), cudaMemcpyDeviceToHost));
    EXPECT_NE(fault.kinds & cuda::ForceFault::kCapacity, 0u);
    EXPECT_GT(fault.required, 1);
    EXPECT_THROW(backend.retrieve(frame), std::runtime_error);

    cuda::DestroyContext dctx{backend.context(), backend.frame()};
    nl.destroy(dctx);
    backend.shutdown();
}

#ifdef ATV_GPU_HIP
#include <gtest/gtest.h>

#include <vector>

#include "../../../src/cuda/neighbor/nlist_impl.cuh"
#include "atomiverse/core/stage.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/backend.cuh"

namespace
{
thread_local int* forbidden_calls = nullptr;

class SyncAudit
{
  public:
    SyncAudit() { forbidden_calls = &calls; }
    ~SyncAudit() { forbidden_calls = nullptr; }
    int calls = 0;
};

void record_sync()
{
    if (forbidden_calls)
        ++*forbidden_calls;
}
} // namespace

extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t);
extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t stream)
{
    record_sync();
    return __real_hipStreamSynchronize(stream);
}

extern "C" hipError_t __real_hipEventSynchronize(hipEvent_t);
extern "C" hipError_t __wrap_hipEventSynchronize(hipEvent_t event)
{
    record_sync();
    return __real_hipEventSynchronize(event);
}

extern "C" hipError_t __real_hipDeviceSynchronize();
extern "C" hipError_t __wrap_hipDeviceSynchronize()
{
    record_sync();
    return __real_hipDeviceSynchronize();
}

extern "C" hipError_t __real_hipMemcpy(void*, const void*, size_t, hipMemcpyKind);
extern "C" hipError_t __wrap_hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind)
{
    record_sync();
    return __real_hipMemcpy(dst, src, bytes, kind);
}

namespace ATV::cuda::md::nlist
{
namespace
{

template <typename T>
std::vector<T> read_device(const T* data, std::size_t count)
{
    std::vector<T> host(count);
    ATV_CUDA_CHECK(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

TEST(NeighborList, LaunchWithClearGatePreservesListAndSetGateRebuildsInSameEvaluation)
{
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(10.0);
    frame.span(kAtom_x)[1] = 3.5;
    Backend backend;
    backend.init();
    backend.materialize(frame);
    NeighborList list{2.8, 1.0};
    list.build({backend.context(), backend.frame()});
    const auto launch = [&](int step) {
        {
            SyncAudit audit;
            list.launch({backend.context(), backend.frame(), 0, step});
            EXPECT_EQ(audit.calls, 0);
        }
        backend.sync();
    };

    launch(0);
    ASSERT_EQ(list.rebuild_count(), 1);
    const auto& pairs = list.pairs();
    const auto rows = read_device(pairs.cl_row_ptr, pairs.num_clusters + 1);
    const auto cols = read_device(pairs.cl_col_idx, rows.back());
    const auto masks = read_device(pairs.cl_mask, rows.back() * kMaskWords);
    const auto ids = read_device(pairs.cl_orig_index, pairs.num_clusters * kClusterSize);
    const auto generation = read_device(pairs.generation, 1);

    frame.span(kAtom_x)[1] += 0.3;
    backend.materialize(frame);
    launch(1);
    EXPECT_EQ(read_device(pairs.rebuilt, 1).front(), 0);
    EXPECT_EQ(list.rebuild_count(), 1);
    EXPECT_EQ(read_device(pairs.cl_row_ptr, rows.size()), rows);
    EXPECT_EQ(read_device(pairs.cl_col_idx, cols.size()), cols);
    EXPECT_EQ(read_device(pairs.cl_mask, masks.size()), masks);
    EXPECT_EQ(read_device(pairs.cl_orig_index, ids.size()), ids);
    EXPECT_EQ(read_device(pairs.generation, 1), generation);

    frame.span(kAtom_x)[1] += 0.3;
    backend.materialize(frame);
    launch(2);
    EXPECT_EQ(read_device(pairs.rebuilt, 1).front(), 1);
    EXPECT_EQ(list.rebuild_count(), 2);
    EXPECT_GT(read_device(pairs.generation, 1).front(), generation.front());
    ASSERT_EQ(read_device(pairs.cl_row_ptr, rows.size()), rows);
    EXPECT_NE(read_device(pairs.cl_mask, masks.size()), masks);
    list.destroy({backend.context(), backend.frame()});
    backend.shutdown();
}

} // namespace
} // namespace ATV::cuda::md::nlist
#endif

TEST(NeighborList, ProfileCategoryIsNeigh)
{
    EXPECT_EQ(ATV::cuda::NeighborList(2.5).profile_category(), ProfileCategory::neigh);
}
