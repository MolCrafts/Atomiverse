/// @file tests/cpu/neighbor/test_cell_list.cpp
/// @brief Unit tests of `cpu::CellList` (cpu/neighbor/cell_list.h): the
///        extended-axis window of `init_extended`, the `grid_stale` geometry
///        query, and the half / full / derived pair enumerators checked
///        against an independent lattice-image oracle.
///
/// Periodic image rows come from the real Comm owner
/// (`periodic_neighbor_fixture.h`); the oracle enumerates lattice images
/// independently of its swap lists. No Runtime, force evaluation or MPI
/// communication is involved in the partition tests: each rank's binning is
/// replayed with a stub `DomainDecomposition`.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/cell_list.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "periodic_neighbor_fixture.h"

using namespace ATV;

namespace
{

using cpu::md::mpi::DomainDecomposition;

// ── Lattice-image oracle ─────────────────────────────────────────────────

using Key = std::tuple<int, int, int, int, int>;

/// `side^3` jittered simple-cubic lattice, spacing 1.9 Å, tags 1..n.
cpu::Frame lattice(int side)
{
    cpu::Frame f(side * side * side);
    f.box = cpu::Box::cubic(side * 1.9);
    int i = 0;
    for (int x = 0; x < side; ++x)
    {
        for (int y = 0; y < side; ++y)
        {
            for (int z = 0; z < side; ++z, ++i)
            {
                const double jitter = 0.07 * std::sin(7.0 * i + 1);
                f.span(kAtom_x)[i] = (x + .5) * 1.9 + jitter;
                f.span(kAtom_y)[i] = (y + .5) * 1.9 - jitter;
                f.span(kAtom_z)[i] = (z + .5) * 1.9 + .5 * jitter;
                f.span(kAtom_tag)[i] = i + 1;
            }
        }
    }
    return f;
}

/// Three atoms in a general (all six off-diagonals set) cell.
cpu::Frame general_cell()
{
    cpu::Frame f(3);
    Mat3 h = Mat3::diagonal(3.2, 3.4, 3.6);
    h(0, 1) = .7;
    h(1, 0) = .2;
    h(0, 2) = .3;
    h(2, 0) = .1;
    h(1, 2) = .4;
    h(2, 1) = .2;
    f.box = cpu::Box(h);
    const Vec3 fractions[] = {{-.1, .2, 1.2}, {.4, .61, .3}, {.9, .87, .77}};
    for (int i = 0; i < 3; ++i)
    {
        const auto p = f.box.to_cartesian(fractions[i]);
        f.span(kAtom_x)[i] = p[0];
        f.span(kAtom_y)[i] = p[1];
        f.span(kAtom_z)[i] = p[2];
        f.span(kAtom_tag)[i] = i + 1;
    }
    return f;
}

Vec3 position(const cpu::Frame& f, int i) { return {f.span(kAtom_x)[i], f.span(kAtom_y)[i], f.span(kAtom_z)[i]}; }
Key reverse(Key k)
{
    auto [i, j, x, y, z] = k;
    return {j, i, -x, -y, -z};
}
Key canonical(Key k) { return std::min(k, reverse(k)); }

/// Every (i, j, image) leg shorter than `reach`, by brute force over images.
std::set<Key> oracle(const cpu::Frame& f, double reach)
{
    std::set<Key> keys;
    int bounds[3];
    for (int d = 0; d < 3; ++d)
        bounds[d] = static_cast<int>(std::ceil(reach / f.box.face_height(d))) + 1;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        for (int j = 0; j < f.nlocal(); ++j)
        {
            for (int x = -bounds[0]; x <= bounds[0]; ++x)
            {
                for (int y = -bounds[1]; y <= bounds[1]; ++y)
                {
                    for (int z = -bounds[2]; z <= bounds[2]; ++z)
                    {
                        if (i == j && x == 0 && y == 0 && z == 0)
                            continue;
                        const Vec3 shift = f.box.to_cartesian(
                            Vec3{static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)});
                        if ((position(f, i) - position(f, j) - shift).norm_squared() < reach * reach)
                            keys.emplace(i, j, x, y, z);
                    }
                }
            }
        }
    }
    return keys;
}

/// The legs a `PairList` holds, as owner indices plus lattice image.
std::multiset<Key> listed(const cpu::Frame& f, const cpu::PairList& pairs, bool half)
{
    std::map<TagInt, int> owners;
    for (int i = 0; i < f.nlocal(); ++i)
        owners.emplace(f.span(kAtom_tag)[i], i);
    std::multiset<Key> result;
    for (int ii = 0; ii < pairs.inum; ++ii)
    {
        const int i = pairs.ilist[ii];
        for (int k = 0; k < pairs.numneigh[i]; ++k)
        {
            const int row = pairs.neighbors[pairs.firstneigh[i] + k];
            const int j = owners.at(f.span(kAtom_tag)[row]);
            const Vec3 shift = f.box.to_fractional(position(f, row) - position(f, j));
            Key key{i, j, static_cast<int>(std::llround(shift[0])), static_cast<int>(std::llround(shift[1])),
                    static_cast<int>(std::llround(shift[2]))};
            result.insert(half ? canonical(key) : key);
        }
    }
    return result;
}

/// Which enumerator of the cell list a check exercises.
enum class Enumerator
{
    RefreshFull,
    RefreshHalf,
    DeriveHalf
};

/// Build one list with `which` and compare it with the oracle's legs.
void expect_matches_oracle(cpu::Frame& f, const cpu::CellList& cells, const std::set<Key>& expected_full,
                           Enumerator which)
{
    cpu::PairList list;
    bool half = true;
    switch (which)
    {
    case Enumerator::RefreshFull:
        cells.refresh_full(f, f.n_total(), list);
        half = false;
        break;
    case Enumerator::RefreshHalf:
        cells.refresh_half(f, f.n_total(), list);
        break;
    case Enumerator::DeriveHalf: {
        cpu::PairList full;
        cells.refresh_full(f, f.n_total(), full);
        cells.derive_half(f, f.n_total(), full, list);
        break;
    }
    }
    std::multiset<Key> expected;
    for (auto key : expected_full)
        expected.insert(half ? canonical(key) : key);
    if (half)
    {
        // A half list holds each unordered leg once.
        std::set<Key> unique(expected.begin(), expected.end());
        expected = std::multiset<Key>(unique.begin(), unique.end());
    }
    EXPECT_EQ(listed(f, list, half), expected);
    EXPECT_EQ(list.inum, f.nlocal());
}

/// Periodic rows by the real Comm owner out to `reach` (= cutoff + skin),
/// then a built cell list over them.
struct ImageScenario
{
    cpu::Frame frame;
    test::PeriodicNeighborFixture fixture;
    cpu::CellList cells;

    ImageScenario(cpu::Frame f, double cutoff, double skin, double reach)
        : frame(std::move(f)), fixture(frame, reach), cells(cutoff, skin)
    {
        cells.init_extended(frame, reach, fixture.context.md.dd, frame.capacity());
        cells.build(frame);
    }
};

/// The three oracle geometries: a 4^3 lattice, a 2^3 lattice whose reach is
/// more than half the box (distinct images of one partner must survive),
/// and a general cell with every tilt set.
void expect_enumerator_matches_oracle(Enumerator which)
{
    {
        SCOPED_TRACE("4^3 lattice");
        ImageScenario s(lattice(4), 2.6, .4, 3.0);
        expect_matches_oracle(s.frame, s.cells, oracle(s.frame, 3.0), which);
    }
    {
        SCOPED_TRACE("2^3 lattice, reach above half the box");
        ImageScenario s(lattice(2), 2.6, .4, 3.0);
        expect_matches_oracle(s.frame, s.cells, oracle(s.frame, 3.0), which);
    }
    {
        SCOPED_TRACE("general cell");
        ImageScenario s(general_cell(), 3.9, .2, 4.1);
        expect_matches_oracle(s.frame, s.cells, oracle(s.frame, 4.1), which);
    }
}

#ifdef _OPENMP
/// The same enumerator on a reused index under team sizes 4, 1, 2, 4, and
/// inside a serialized nested parallel region.
void expect_enumerator_matches_oracle_under_any_team(Enumerator which)
{
    const int saved = omp_get_max_threads();
    const int dynamic = omp_get_dynamic();
    const int levels = omp_get_max_active_levels();
    omp_set_dynamic(0);
    for (int side : {2, 6})
    {
        SCOPED_TRACE(::testing::Message() << "side " << side);
        ImageScenario s(lattice(side), 2.6, .4, 3.0);
        // The brute-force oracle does not depend on the team size; build it
        // once so the four team sizes stay well inside the unit timeout.
        const auto expected_full = oracle(s.frame, 3.0);
        for (int threads : {4, 1, 2, 4})
        {
            SCOPED_TRACE(::testing::Message() << "threads " << threads);
            omp_set_num_threads(threads);
            expect_matches_oracle(s.frame, s.cells, expected_full, which);
        }
    }
    {
        SCOPED_TRACE("serialized nested region");
        omp_set_num_threads(2);
        omp_set_max_active_levels(1);
        ImageScenario s(lattice(2), 2.6, .4, 3.0);
        const auto expected_full = oracle(s.frame, 3.0);
#pragma omp parallel num_threads(2)
        {
#pragma omp single
            // NOLINTNEXTLINE(openmp-exception-escape): an exception here has to end the test program
            expect_matches_oracle(s.frame, s.cells, expected_full, which);
        }
    }
    omp_set_max_active_levels(levels);
    omp_set_num_threads(saved);
    omp_set_dynamic(dynamic);
}
#endif

// ── Uniform grid ─────────────────────────────────────────────────────────

cpu::Frame make_uniform_cubic(int n_per_side, double box_len)
{
    const int n = n_per_side * n_per_side * n_per_side;
    cpu::Frame frame(n);
    const double step = box_len / static_cast<double>(n_per_side);
    int idx = 0;
    for (int ix = 0; ix < n_per_side; ++ix)
    {
        for (int iy = 0; iy < n_per_side; ++iy)
        {
            for (int iz = 0; iz < n_per_side; ++iz)
            {
                frame.span(ATV::kAtom_x)[idx] = (static_cast<double>(ix) + 0.5) * step;
                frame.span(ATV::kAtom_y)[idx] = (static_cast<double>(iy) + 0.5) * step;
                frame.span(ATV::kAtom_z)[idx] = (static_cast<double>(iz) + 0.5) * step;
                frame.span(ATV::kAtom_mass)[idx] = 1.0;
                ++idx;
            }
        }
    }
    frame.box = ATV::cpu::Box::cubic(box_len);
    return frame;
}

/// Eight atoms on a 2 Å cube inside an orthorhombic box.
cpu::Frame make_frame(double lx, double ly, double lz)
{
    cpu::Frame frame(8);
    for (int i = 0; i < 8; ++i)
    {
        frame.span(ATV::kAtom_x)[i] = 0.5 + 2.0 * (i % 2);
        frame.span(ATV::kAtom_y)[i] = 0.5 + 2.0 * ((i / 2) % 2);
        const int layer = i / 4;
        frame.span(ATV::kAtom_z)[i] = 0.5 + 2.0 * layer;
        frame.span(ATV::kAtom_mass)[i] = 1.0;
    }
    frame.box.set_cell(Mat3::diagonal(lx, ly, lz));
    return frame;
}

/// A real near pair across the tilted xy boundary that lies seven x bins
/// apart in an orthorhombic grid; the ±2-bin stencil would never reach it,
/// even with a correct Box metric.
cpu::Frame tilted_boundary_pair()
{
    cpu::Frame frame(2);
    Mat3 cell = Mat3::diagonal(10.0, 10.0, 10.0);
    cell(0, 1) = 4.0;
    frame.box = cpu::Box(cell);
    frame.span(kAtom_x)[0] = 2.08;
    frame.span(kAtom_y)[0] = 0.2;
    frame.span(kAtom_x)[1] = 5.92;
    frame.span(kAtom_y)[1] = 9.8;
    frame.span(kAtom_z)[0] = frame.span(kAtom_z)[1] = 5.0;
    return frame;
}

// ── Extended-axis window (halo pad) ──────────────────────────────────────
// Geometry: L=15.78, reach=2.2, bin edge=L/14, fractional slab [.25,.5].
// Every axis has a halo margin plus one safety bin, including dims==1.

constexpr double kBoxL = 15.78;     // [Angstrom]
constexpr double kCutoff = 2.0;     // [Angstrom]
constexpr double kSkin = 0.2;       // [Angstrom]
constexpr double kCutoffSkin = 2.2; // [Angstrom]
constexpr double kShell = 6.6;      // ghost shell width [Angstrom]
constexpr int kGlobalCells = 14;    // floor(15.78 / 1.1)
constexpr double kSublo = 3.945;    // [Angstrom] = 1 * L / 4
constexpr double kSubhi = 7.89;     // [Angstrom] = 2 * L / 4

/// Global cell edge, identical on every axis and on every rank:
/// `L / floor(L / (0.5 * cutoff_skin))` = 15.78 / 14.
double cell_edge() { return kBoxL / kGlobalCells; }

/// @brief `dims = {4,1,1}` stub over the cubic box, this rank at coords 1.
/// @param shell Ghost shell width [Angstrom] the halo would grow
///        (`CommBrick` writes `max(cutoff, bonded_extension)` here).
DomainDecomposition stub_dd(double shell)
{
    DomainDecomposition dd;
    dd.dims[0] = 4;
    dd.dims[1] = 1;
    dd.dims[2] = 1;
    dd.coords[0] = 1;
    dd.coords[1] = 0;
    dd.coords[2] = 0;

    dd.sublo[0] = kSublo / kBoxL;
    dd.subhi[0] = kSubhi / kBoxL;
    dd.sublo[1] = 0.0;
    dd.subhi[1] = 1.0;
    dd.sublo[2] = 0.0;
    dd.subhi[2] = 1.0;
    dd.face_neighbors = std::array<int, 6>{0, 2, 1, 1, 1, 1};
    dd.ghost_shell_width = shell;
    return dd;
}

/// @brief Frame of probe rows at the given x, all sharing y = z = 7.89 A.
///
/// A shared (y, z) puts every row in the same `(cy, cz)` bin, so two rows'
/// flat cell indices differ by exactly `(cx_a - cx_b) * kXStride` and the
/// x bin is recoverable as `cell_of(row) / kXStride`.
cpu::Frame probe_frame(const std::vector<double>& xs)
{
    const int n = static_cast<int>(xs.size());
    cpu::Frame f(n);
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(xs[static_cast<std::size_t>(i)]);
        f.span(kAtom_y)[i] = static_cast<StorageReal>(kSubhi);
        f.span(kAtom_z)[i] = static_cast<StorageReal>(kSubhi);
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(kBoxL);
    return f;
}

/// Bin the probes and return each row's x cell index.
std::vector<int> x_bins(const cpu::Frame& frame, cpu::CellList& cl, const DomainDecomposition& dd)
{
    const int n = frame.nlocal();
    // All axes carry halo cells plus one safety bin on either side.
    const int transverse_cells = dd.ghost_shell_width > kCutoffSkin ? 28 : 20;
    const int stride = transverse_cells * transverse_cells;
    cl.init_extended(frame, kCutoffSkin, &dd, n);
    cl.build(frame, n);
    std::vector<int> bins(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        const int flat = cl.cell_of(i);
        EXPECT_EQ(flat % stride, cl.cell_of(0) % stride) << "row " << i << " left the shared (cy, cz) bin: the "
                                                         << "all rows share the same transverse coordinates";
        bins[static_cast<std::size_t>(i)] = flat / stride;
    }
    return bins;
}

} // namespace

// ── init_extended ────────────────────────────────────────────────────────

/// The extended-axis window must cover `[sublo - 6.6, subhi + 6.6]`
/// (pad = max(cutoff_skin, ghost_shell_width)), not `[sublo - 2.2, subhi +
/// 2.2]`. Probed through binning: rows one tenth of an Angstrom inside each
/// end of the ghost shell, plus their `+cs` neighbours, land in DISTINCT
/// consecutive cells instead of collapsing into the clamped edge cell.
/// Low/high probes must occupy consecutive bins, including the safety margin.
TEST(CellList, InitExtendedWindowCoversGhostShell)
{
    const double cs = cell_edge();
    const DomainDecomposition dd = stub_dd(kShell);
    const cpu::Frame frame = probe_frame(
        {kSublo - 6.5, kSublo - 6.5 + cs, kSublo - 6.5 + 2.0 * cs, kSublo + 0.1, kSubhi + 6.5 - cs, kSubhi + 6.5});

    cpu::CellList cl(kCutoff, kSkin);
    const std::vector<int> bins = x_bins(frame, cl, dd);
    ASSERT_EQ(bins.size(), 6u);

    const int expect[6] = {1, 2, 3, 7, 15, 16};
    for (int i = 0; i < 6; ++i)
    {
        SCOPED_TRACE("probe row " + std::to_string(i));
        EXPECT_EQ(bins[static_cast<std::size_t>(i)], expect[i]);
    }
}

/// `ghost_shell_width == 0` — `CommBrick` has not built yet, or the run is
/// single-rank — degenerates to the `cutoff_skin` pad: the window is
/// `[sublo - 2.2, subhi + 2.2]`, snapped to the lattice at `[cs, 9 * cs)`.
/// Rows deeper than that fold onto the edge cell, which is precisely the
/// silent failure a real 6.6 A shell must not hit.
TEST(CellList, InitExtendedPadsByCutoffSkinWithoutGhostShell)
{
    const double cs = cell_edge();
    const DomainDecomposition dd = stub_dd(0.0);
    const cpu::Frame frame = probe_frame({kSublo - 6.5, kSublo - 6.5 + cs, kSublo + 0.1});

    cpu::CellList cl(kCutoff, kSkin);
    const std::vector<int> bins = x_bins(frame, cl, dd);
    ASSERT_EQ(bins.size(), 3u);

    // Both deep rows are outside the 2.2 A window and clamp to cell 0.
    EXPECT_EQ(bins[0], 0);
    EXPECT_EQ(bins[1], 0);
    // The safety margin leaves the owner in x bin 3.
    EXPECT_EQ(bins[2], 3);
}

/// The pad must not break lattice alignment: the cell edge stays
/// `L / floor(L / cutoff_skin)` and the window origin stays an integer
/// multiple of it, so cell boundaries coincide across ranks (the
/// home/forward classification of `refresh_half` depends on it). Probed
/// without reading the origin: two rows straddling the GLOBAL lattice plane
/// `2 * cs = 2.2542857 A` by 1e-3 A must fall in different cells, while two
/// rows straddling the mid-cell plane `2.5 * cs = 2.8178571 A` by the same
/// amount must share one.
TEST(CellList, InitExtendedKeepsCellEdgesOnGlobalLattice)
{
    const double cs = cell_edge();
    const double delta = 1.0e-3; // [Angstrom]
    const DomainDecomposition dd = stub_dd(kShell);
    const cpu::Frame frame = probe_frame({2.0 * cs - delta, 2.0 * cs + delta, 2.5 * cs - delta, 2.5 * cs + delta});

    cpu::CellList cl(kCutoff, kSkin);
    const std::vector<int> bins = x_bins(frame, cl, dd);
    ASSERT_EQ(bins.size(), 4u);

    EXPECT_EQ(bins[1], bins[0] + 1) << "no cell boundary at the global lattice plane 2 * cs";
    EXPECT_EQ(bins[3], bins[2]) << "a cell boundary appeared at the mid-cell plane 2.5 * cs";
}

// ── grid_stale ───────────────────────────────────────────────────────────

/// A change to ONLY the y or z edge must stale the grid. Comparing
/// `length(0)` alone would, for an anisotropic volume move,
/// keep a grid sized for the previous box and drop pair candidates.
TEST(CellList, GridStaleDetectsSingleEdgeStretch)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        cpu::Frame frame = make_frame(10.0, 10.0, 10.0);
        cpu::CellList cl(/*cutoff=*/3.0, /*skin=*/0.5);
        cl.init(frame, 3.5);
        cl.build(frame);
        ASSERT_FALSE(cl.grid_stale(frame)) << "axis " << axis;

        Mat3 cell = frame.box.cell();
        cell(axis, axis) *= 1.2; // stretch ONLY this edge
        frame.box.set_cell(cell);
        EXPECT_TRUE(cl.grid_stale(frame)) << "stretching only axis " << axis << " must stale the grid";
    }
}

/// `grid_stale` is true for any off-diagonal change, and `build()` resizes
/// the bins so the grid is fresh again.
TEST(CellList, GridStaleDetectsShearUntilNextBuild)
{
    auto frame = make_frame(10.0, 10.0, 10.0);
    cpu::CellList cells(3.0, 0.5);
    cells.init(frame, 3.5);
    cells.build(frame);
    Mat3 cell = frame.box.cell();
    cell(0, 1) = 0.8;
    frame.box.set_cell(cell);
    EXPECT_TRUE(cells.grid_stale(frame));
    cells.build(frame);
    EXPECT_FALSE(cells.grid_stale(frame));
}

/// `grid_stale()` compares against the CAPTURED ghost shell width, so
/// raising `dd->ghost_shell_width` ALONE (box and slab unchanged, atoms
/// frozen) must stale the grid. Without it a run whose bonded extension or
/// hop count grows mid-flight keeps binning into a too-narrow window.
TEST(CellList, GridStaleTracksCapturedGhostShellWidth)
{
    DomainDecomposition dd = stub_dd(kShell);
    const cpu::Frame frame = probe_frame({kSublo + 0.1, kSublo + 1.0, kSublo + 2.0});
    const int n = frame.nlocal();

    cpu::CellList cl(kCutoff, kSkin);
    cl.init_extended(frame, kCutoffSkin, &dd, n);
    cl.build(frame, n);
    ASSERT_FALSE(cl.grid_stale(frame)) << "nothing moved: the grid must be fresh right after build()";

    dd.ghost_shell_width = 9.0; // deeper shell, same box and same slab
    EXPECT_TRUE(cl.grid_stale(frame)) << "a wider ghost shell needs a wider extended-axis window";

    // The comparison is against the CAPTURED width, not a one-way latch:
    // restoring it makes the grid fresh again (no rebuild ran in between).
    dd.ghost_shell_width = kShell;
    EXPECT_FALSE(cl.grid_stale(frame));
}

// ── build_full / build_half ──────────────────────────────────────────────

TEST(CellList, BuildFullFindsTiltedBoundaryPairInTriclinicCell)
{
    auto frame = tilted_boundary_pair();
    double dx = -3.84;
    double dy = -9.6;
    double dz = 0.0;
    frame.box.min_image(dx, dy, dz);
    ASSERT_LT(dx * dx + dy * dy + dz * dz, 0.8 * 0.8);
    test::PeriodicNeighborFixture fixture(frame, 1.0);
    cpu::CellList cells(0.8, 0.2);
    cells.init(frame, 1.0);
    cells.build(frame);
    EXPECT_EQ(cells.build_full(frame).total_pairs, 2);
}

TEST(CellList, BuildHalfListsTiltedBoundaryPairOnceAtImageDistance)
{
    auto frame = tilted_boundary_pair();
    test::PeriodicNeighborFixture fixture(frame, 1.0);
    cpu::CellList cells(0.8, 0.2);
    cells.init(frame, 1.0);
    cells.build(frame);
    const auto half = cells.build_half(frame);
    ASSERT_EQ(half.total_pairs, 1);
    const int i = half.numneigh[0] ? 0 : 1;
    const int j = half.neighbors[half.firstneigh[i]];
    const double dx = frame.span(kAtom_x)[i] - frame.span(kAtom_x)[j];
    const double dy = frame.span(kAtom_y)[i] - frame.span(kAtom_y)[j];
    const double dz = frame.span(kAtom_z)[i] - frame.span(kAtom_z)[j];
    EXPECT_NEAR(dx * dx + dy * dy + dz * dz, 0.16 * 0.16 + 0.4 * 0.4, 1e-13);
}

/// Raw image rows inside the skin band are kept as distinct neighbours,
/// even when two of them are images of the same atom.
TEST(CellList, BuildFullKeepsSkinBandImagesOfOneAtom)
{
    cpu::Frame f(3);
    f.box = cpu::Box::orthorhombic(7.6, 20, 20);
    f.span(kAtom_x)[0] = .2;
    f.span(kAtom_x)[1] = 3.8;
    f.span(kAtom_x)[2] = -3.8;
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 10;
        f.span(kAtom_tag)[i] = i == 0 ? 1 : 2;
    }
    f.set_nlocal(1);
    f.set_nghost(2);
    cpu::CellList cells(3.77118, .3);
    cells.init(f, 4.07118);
    cells.build(f);
    const auto full = cells.build_full(f);
    ASSERT_EQ(full.numneigh[0], 2);
    int inside = 0;
    for (int k = 0; k < full.numneigh[0]; ++k)
    {
        const int j = full.neighbors[full.firstneigh[0] + k];
        inside += static_cast<int>((position(f, 0) - position(f, j)).norm() < 3.77118);
    }
    EXPECT_EQ(inside, 1);
}

/// Without a cell the grid follows the atoms, also when they move far out.
TEST(CellList, BuildFullListsClusterWithoutCell)
{
    auto frame = lattice(4);
    frame.box = cpu::Box{};
    cpu::CellList cells(2.6, .3);
    cells.init(frame, 2.9);
    for (const double scale : {1.0, -30.0, 0.7})
    {
        for (const auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            for (int i = 0; i < frame.nlocal(); ++i)
                frame.span(key)[i] = scale * frame.span(key)[i] + 100;
        }
        cells.build(frame);
        int within = 0;
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            for (int j = 0; j < i; ++j)
                within += (position(frame, i) - position(frame, j)).norm_squared() < 2.9 * 2.9 ? 1 : 0;
        }
        EXPECT_EQ(cells.build_full(frame).total_pairs, 2 * within);
        EXPECT_EQ(cells.build_half(frame).total_pairs, within);
    }
}

TEST(CellList, BuildFullOfEmptyFrameHasNoPairs)
{
    cpu::Frame f(0);
    f.box = cpu::Box::cubic(10);
    cpu::CellList cells(2, .3);
    cells.init(f, 2.3);
    cells.build(f);
    EXPECT_EQ(cells.build_full(f).total_pairs, 0);
}

TEST(CellList, BuildHalfOfEmptyFrameHasNoPairs)
{
    cpu::Frame f(0);
    f.box = cpu::Box::cubic(10);
    cpu::CellList cells(2, .3);
    cells.init(f, 2.3);
    cells.build(f);
    EXPECT_EQ(cells.build_half(f).total_pairs, 0);
}

// ── refresh_full ─────────────────────────────────────────────────────────

TEST(CellList, RefreshFullMatchesImageOracle) { expect_enumerator_matches_oracle(Enumerator::RefreshFull); }

#ifdef _OPENMP
TEST(CellList, RefreshFullMatchesImageOracleUnderAnyThreadTeam)
{
    expect_enumerator_matches_oracle_under_any_team(Enumerator::RefreshFull);
}
#endif

/// Restricting the centre rows keeps every active atom as a neighbour.
TEST(CellList, RefreshFullRestrictsCentresButKeepsNeighborRows)
{
    ImageScenario s(lattice(2), 2.6, .4, 3.0);
    auto& f = s.frame;
    cpu::PairList full;
    cpu::PairList one;
    s.cells.refresh_full(f, f.n_total(), full);
    s.cells.refresh_full(f, f.n_total(), one, 1);
    EXPECT_EQ(one.inum, 1);
    ASSERT_EQ(one.numneigh[0], full.numneigh[0]);
    EXPECT_TRUE(std::equal(one.neighbors.begin(), one.neighbors.end(), full.neighbors.begin()));
}

TEST(CellList, RefreshFullWithZeroCentresListsNoPairs)
{
    ImageScenario s(lattice(2), 2.6, .4, 3.0);
    cpu::PairList full;
    s.cells.refresh_full(s.frame, s.frame.n_total(), full, 0);
    EXPECT_EQ(full.total_pairs, 0);
}

TEST(CellList, RefreshFullRejectsMoreCentresThanActiveRows)
{
    ImageScenario s(lattice(2), 2.6, .4, 3.0);
    cpu::PairList one;
    EXPECT_THROW(s.cells.refresh_full(s.frame, s.frame.n_total(), one, s.frame.n_total() + 1), std::invalid_argument);
}

// ── refresh_half ─────────────────────────────────────────────────────────

TEST(CellList, RefreshHalfMatchesImageOracle) { expect_enumerator_matches_oracle(Enumerator::RefreshHalf); }

// One forward run spans several batches and ends at the last binned atom.
// Its alternating distances from the origin are √18 and 5, so only
// odd rows pass the strict reach test, in their original order.
TEST(CellList, RefreshHalfCompactsForwardRunsAtTheCutoff)
{
    cpu::Frame frame(40);
    frame.box = cpu::Box(Mat3::diagonal(10., 10., 10.));
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = 3;
        frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = i % 2 ? 3 : 4;
    }
    frame.span(kAtom_x)[0] = 0;
    frame.span(kAtom_z)[0] = 0;
    cpu::CellList cells(5., 0.);
    cells.init(frame, 5.);
    cells.build(frame);
    cpu::PairList pairs;
    cells.refresh_half(frame, frame.nlocal(), pairs);
    ASSERT_EQ(pairs.numneigh[0], 20);
    for (int k = 0; k < 20; ++k)
        EXPECT_EQ(pairs.neighbors[pairs.firstneigh[0] + k], 2 * k + 1);
}

#ifdef _OPENMP
TEST(CellList, RefreshHalfMatchesImageOracleUnderAnyThreadTeam)
{
    expect_enumerator_matches_oracle_under_any_team(Enumerator::RefreshHalf);
}
#endif

TEST(CellList, RefreshHalfWithZeroOwnersListsNoPairs)
{
    ImageScenario s(lattice(2), 2.6, .4, 3.0);
    cpu::PairList half;
    s.cells.refresh_half(s.frame, s.frame.n_total(), half, 0);
    EXPECT_EQ(half.total_pairs, 0);
}

/// After one warmup rebuild, no subsequent call on a stable frame moves the
/// backing storage of any PairList array (the "no allocation in `launch()`"
/// component-lifecycle rule; `NeighborList::launch` relies on it).
TEST(CellList, RefreshHalfReusesBuffersInSteadyState)
{
    // 5^3 = 125 atoms in a 10 Å box (step 2.0 Å). Cutoff 2.6 finds
    // nearest-and-second-nearest neighbors via the cell list.
    auto frame = make_uniform_cubic(5, 10.0);
    const int n = frame.nlocal();

    // cutoff = 2.6 Å, skin = 0.4 Å ⇒ cutoff_skin = 3.0 Å (covers multiple
    // cell layers in the 10 Å box so the cell list is non-trivial).
    cpu::CellList cl{2.6, 0.4};
    cl.init(frame, 3.0);
    cl.build(frame, n);

    cpu::PairList pairs;
    cl.refresh_half(frame, n, pairs); // warmup 1

    // Steady-state reference: pointers + capacity after the first real
    // rebuild. All subsequent rebuilds must reuse these same allocations.
    const void* ilist_ptr = pairs.ilist.data();
    const void* numneigh_ptr = pairs.numneigh.data();
    const void* firstneigh_ptr = pairs.firstneigh.data();
    const void* neighbors_ptr = pairs.neighbors.data();
    const std::size_t neighbors_cap = pairs.neighbors.capacity();
    const int ref_total_pairs = pairs.total_pairs;

    ASSERT_GT(ref_total_pairs, 0) << "expected a nonzero neighbor count on a 125-atom cubic grid";

    // Many more refreshes against the same unchanged frame.
    for (int step = 0; step < 100; ++step)
    {
        cl.refresh_half(frame, n, pairs);

        EXPECT_EQ(pairs.total_pairs, ref_total_pairs)
            << "neighbor count drifted on step " << step << " despite identical frame";

        EXPECT_EQ(pairs.ilist.data(), ilist_ptr) << "ilist backing storage moved on step " << step;
        EXPECT_EQ(pairs.numneigh.data(), numneigh_ptr) << "numneigh backing storage moved on step " << step;
        EXPECT_EQ(pairs.firstneigh.data(), firstneigh_ptr) << "firstneigh backing storage moved on step " << step;
        EXPECT_EQ(pairs.neighbors.data(), neighbors_ptr)
            << "neighbors vector moved on step " << step << " (std::vector reallocated)";
        EXPECT_EQ(pairs.neighbors.capacity(), neighbors_cap)
            << "neighbors vector capacity grew on step " << step << " from " << neighbors_cap << " to "
            << pairs.neighbors.capacity();
    }
}

namespace
{
/// Pairs that the half lists of all ranks hold together, for two atoms at
/// @p pos along @p axis in a cube of side 40 cut into @p ranks slabs.
int pairs_over_ranks(const std::array<double, 2>& pos, int axis, int ranks, bool periodic, bool reverse_tags)
{
    int pairs = 0;
    for (int rank = 0; rank < ranks; ++rank)
    {
        DomainDecomposition dd;
        dd.dims[axis] = ranks;
        dd.coords[axis] = rank;
        for (int d = 0; d < 3; ++d)
        {
            dd.sublo[d] = d == axis ? static_cast<double>(rank) / ranks : 0.0;
            dd.subhi[d] = d == axis ? static_cast<double>(rank + 1) / ranks : 1.0;
        }
        std::vector<int> rows;
        for (int j = 0; j < 2; ++j)
        {
            if (pos[j] >= 40.0 * dd.sublo[axis] && pos[j] < 40.0 * dd.subhi[axis])
                rows.push_back(j);
        }
        const int owned = static_cast<int>(rows.size());
        if (owned == 0)
            continue;
        for (int j = 0; j < 2; ++j)
        {
            if (!(pos[j] >= 40.0 * dd.sublo[axis] && pos[j] < 40.0 * dd.subhi[axis]))
                rows.push_back(j);
        }
        cpu::Frame frame(2);
        frame.box = cpu::Box::cubic(40.0);
        for (int row = 0; row < 2; ++row)
        {
            const int atom = rows[row];
            double q = pos[atom];
            if (periodic && row >= owned)
                q += rank == 0 ? -40.0 : 40.0;
            frame.span(kAtom_x)[row] = axis == 0 ? q : 1.0;
            frame.span(kAtom_y)[row] = axis == 1 ? q : 1.0;
            frame.span(kAtom_z)[row] = axis == 2 ? q : 1.0;
            frame.span(kAtom_tag)[row] = reverse_tags ? 2 - atom : atom + 1;
        }
        cpu::CellList cl(12.0, 0.0);
        cl.init_extended(frame, 12.0, &dd, 2);
        cl.build(frame, 2);
        cpu::PairList list;
        cl.refresh_half(frame, 2, list, owned);
        for (int i = 0; i < owned; ++i)
            pairs += list.numneigh[i];
    }
    return pairs;
}
} // namespace

/// Each rank's binning is replayed with owner/ghost rows for every spatial
/// partition; a pair across the partition plane is owned by exactly one
/// rank, for both tag orders, on and beside the plane.
TEST(CellList, RefreshHalfOwnsPartitionBoundaryPairOnce)
{
#ifdef _OPENMP
    const int saved_threads = omp_get_max_threads();
#endif
    for (int threads : {1, 2})
    {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        for (int axis = 0; axis < 3; ++axis)
        {
            for (int ranks : {2, 3, 4})
            {
                for (bool reverse_tags : {false, true})
                {
                    for (bool periodic : {false, true})
                    {
                        const double plane = periodic ? 0.0 : 40.0 / ranks;
                        for (StorageReal b : {std::nextafter(static_cast<StorageReal>(plane),
                                                             -std::numeric_limits<StorageReal>::infinity()),
                                              static_cast<StorageReal>(plane),
                                              std::nextafter(static_cast<StorageReal>(plane),
                                                             std::numeric_limits<StorageReal>::infinity())})
                        {
                            // Keep periodic probes in the canonical box; the
                            // lower-side neighbor is represented at L-1.
                            const std::array<double, 2> pos = {
                                periodic ? 39.0 : plane - 1.0,
                                b < 0.0 ? std::nextafter(static_cast<StorageReal>(40.0), static_cast<StorageReal>(0.0))
                                        : static_cast<double>(b)};
                            SCOPED_TRACE(::testing::Message()
                                         << "threads=" << threads << " axis=" << axis << " ranks=" << ranks
                                         << " periodic=" << periodic << " reverse_tags=" << reverse_tags << " b=" << b);
                            EXPECT_EQ(pairs_over_ranks(pos, axis, ranks, periodic, reverse_tags), 1);
                        }
                    }
                }
            }
        }
    }
#ifdef _OPENMP
    omp_set_num_threads(saved_threads);
#endif
}

/// An atom one ulp below the periodic upper edge and its partner across the
/// x boundary form exactly one pair over the two ranks.
TEST(CellList, RefreshHalfKeepsPeriodicUpperEdgePairUnderRounding)
{
#ifdef _OPENMP
    const int saved_threads = omp_get_max_threads();
#endif
    for (int threads : {1, 2})
    {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        for (bool reverse_tags : {false, true})
        {
            const double length = 15.78;
            const double upper = std::nextafter(static_cast<StorageReal>(length), static_cast<StorageReal>(0));
            int pairs = 0;
            for (int rank = 0; rank < 2; ++rank)
            {
                DomainDecomposition dd;
                dd.dims[0] = 2;
                dd.coords[0] = rank;
                for (int d = 0; d < 3; ++d)
                {
                    dd.sublo[d] = d == 0 ? static_cast<double>(rank) / 2 : 0;
                    dd.subhi[d] = d == 0 ? static_cast<double>(rank + 1) / 2 : 1.0;
                }
                cpu::Frame frame(2);
                frame.box = cpu::Box::cubic(length);
                for (int row = 0; row < 2; ++row)
                {
                    const int atom = row == 0 ? rank : 1 - rank;
                    double x = atom == 0 ? 0 : upper;
                    if (row == 1)
                        x += rank == 0 ? -length : length;
                    frame.span(kAtom_x)[row] = x;
                    frame.span(kAtom_y)[row] = atom + 1;
                    frame.span(kAtom_z)[row] = 1;
                    frame.span(kAtom_tag)[row] = reverse_tags ? 2 - atom : atom + 1;
                }
                cpu::CellList cl(2.2, 0);
                cl.init_extended(frame, 2.2, &dd, 2);
                cl.build(frame, 2);
                cpu::PairList list;
                cl.refresh_half(frame, 2, list, 1);
                pairs += list.numneigh[0];
            }
            EXPECT_EQ(pairs, 1) << "threads=" << threads << " reverse_tags=" << reverse_tags;
        }
    }
#ifdef _OPENMP
    omp_set_num_threads(saved_threads);
#endif
}

// ── derive_half ──────────────────────────────────────────────────────────

TEST(CellList, DeriveHalfMatchesImageOracle) { expect_enumerator_matches_oracle(Enumerator::DeriveHalf); }

#ifdef _OPENMP
TEST(CellList, DeriveHalfMatchesImageOracleUnderAnyThreadTeam)
{
    expect_enumerator_matches_oracle_under_any_team(Enumerator::DeriveHalf);
}
#endif

TEST(CellList, BuildNamesTheNonfinitePositionWithoutCell)
{
    for (const int row : {0, 2})
    {
        cpu::Frame frame(3);
        frame.span(kAtom_y)[row] = std::numeric_limits<double>::quiet_NaN();
        cpu::CellList cells(3, 0);
        try
        {
            cells.init(frame, 3);
            FAIL() << "accepted a position that is not a number";
        }
        catch (const std::invalid_argument& error)
        {
            EXPECT_NE(std::string(error.what()).find("atoms.y must be finite at row " + std::to_string(row)),
                      std::string::npos)
                << error.what();
        }
    }
}
