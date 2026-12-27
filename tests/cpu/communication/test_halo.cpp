/// @file tests/cpu/communication/test_halo.cpp
/// @brief Unit tests of cpu/communication/halo.h: the `Swap` record
///        (`is_silent`, `pbc_shift`) and the `Halo` swap table — hop
///        derivation (`derive_hops`, `derive_uniform_rounds`), expansion
///        (`setup`, `setup_uniform`) into fractional slab bands, send-list
///        refills, the ghost-slot prefix sum, the stage / round partition
///        and `invalidate`.
///
/// `Halo` is MPI-free by contract, so every query is pinned directly here,
/// serially. Hop derivation is ported from LAMMPS comm_brick.cpp
/// a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b (GPL-2.0-only); the face pairing
/// is LAMMPS `CommBrick::setup`.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/communication/halo.h"
#include "atomiverse/cpu/frame/box.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace {

using DomainDecomposition = cpu::md::mpi::DomainDecomposition;

// ── 20 x 10 x 16 A box split in two along x ─────────────────────────────

cpu::Box test_box() { return cpu::Box::orthorhombic(20.0, 10.0, 16.0); }

DomainDecomposition split_x_dd(int rank) {
    DomainDecomposition dd;
    dd.dims[0] = 2;
    dd.dims[1] = 1;
    dd.dims[2] = 1;
    dd.coords[0] = rank;
    dd.coords[1] = 0;
    dd.coords[2] = 0;
    dd.sublo[0] = 10.0 * rank;
    dd.subhi[0] = 10.0 * rank + 10.0;
    dd.sublo[1] = 0.0;
    dd.subhi[1] = 10.0;
    dd.sublo[2] = 0.0;
    dd.subhi[2] = 16.0;
    const int other = 1 - rank;
    // {-x, +x, -y, +y, -z, +z}; undecomposed axes point at self.
    dd.face_neighbors =
        std::array<int, 6>{other, other, rank, rank, rank, rank};
    dd.compute_sublo_subhi(test_box());
    return dd;
}

DomainDecomposition thin_y_axis_dd(int rank) {
    DomainDecomposition dd;
    dd.dims[0] = 2;
    dd.dims[1] = 1;
    dd.dims[2] = 1;
    dd.coords[0] = rank;
    dd.coords[1] = 0;
    dd.coords[2] = 0;
    dd.sublo[0] = 15.0 * rank;
    dd.subhi[0] = 15.0 * rank + 15.0;
    dd.sublo[1] = 0.0;
    dd.subhi[1] = 8.0;
    dd.sublo[2] = 0.0;
    dd.subhi[2] = 16.0;
    const int other = 1 - rank;
    dd.face_neighbors =
        std::array<int, 6>{other, other, rank, rank, rank, rank};
    dd.compute_sublo_subhi(test_box());
    return dd;
}

cpu::Box thin_y_axis_box() { return cpu::Box::orthorhombic(30.0, 8.0, 16.0); }

DomainDecomposition single_rank_dd() {
    DomainDecomposition dd; // dims {1,1,1}, coords {0,0,0}
    dd.sublo[0] = 0.0;
    dd.subhi[0] = 20.0;
    dd.sublo[1] = 0.0;
    dd.subhi[1] = 10.0;
    dd.sublo[2] = 0.0;
    dd.subhi[2] = 16.0;
    dd.face_neighbors = std::array<int, 6>{0, 0, 0, 0, 0, 0};
    dd.compute_sublo_subhi(test_box());
    return dd;
}

cpu::Frame x_chain_frame() {
    constexpr int kRows = 12;
    const double xs[kRows] = {0.0, 1.0, 2.0, 3.0, 4.0,  5.0,
                              6.0, 7.0, 8.0, 9.0, -0.5, 10.5};
    cpu::Frame f(kRows);
    for (int i = 0; i < kRows; ++i) {
        f.span(kAtom_x)[i] = xs[i];
        f.span(kAtom_y)[i] = 5.0;
        f.span(kAtom_z)[i] = 8.0;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = test_box();
    return f;
}

void expect_pbc(const cpu::comm::Swap& s, int px, int py, int pz) {
    EXPECT_EQ(s.pbc[0], px);
    EXPECT_EQ(s.pbc[1], py);
    EXPECT_EQ(s.pbc[2], pz);
}

constexpr double kHaloCutoff = 3.0; // [Angstrom]

// ── 20 A cube with an x ring of `nx` ranks ──────────────────────────────

DomainDecomposition ring_dd(int nx, int coordinate) {
    DomainDecomposition dd;
    dd.dims[0] = nx;
    dd.coords[0] = coordinate;
    dd.compute_sublo_subhi(cpu::Box::cubic(20));
    dd.face_neighbors = {(coordinate + nx - 1) % nx,
                         (coordinate + 1) % nx,
                         coordinate,
                         coordinate,
                         coordinate,
                         coordinate};
    return dd;
}

// ── Production bench geometry ───────────────────────────────────────────

/// @brief 63.0016 A cube on an 8x8x4 grid with an 11 A shell — the case
/// that gives hops 2,2,1.
constexpr double kBoxEdge = 63.0016; // [Angstrom]
constexpr double kShell = 11.0;      // [Angstrom]

cpu::Box bench_box() {
    return cpu::Box::orthorhombic(kBoxEdge, kBoxEdge, kBoxEdge);
}

/// @brief Uniform brick DD at `coords` on a `dims` grid, fractional bounds.
/// Distinct non-self partners on every axis; the exact ids do not matter,
/// only that they are not this rank.
DomainDecomposition brick_dd(int dx, int dy, int dz, int cx, int cy, int cz) {
    DomainDecomposition dd;
    const int d[3] = {dx, dy, dz};
    const int c[3] = {cx, cy, cz};
    for (int a = 0; a < 3; ++a) {
        dd.dims[a] = d[a];
        dd.coords[a] = c[a];
        const double w = 1.0 / d[a];
        dd.sublo[a] = w * c[a];
        dd.subhi[a] = dd.sublo[a] + w;
    }
    dd.face_neighbors = std::array<int, 6>{1, 2, 3, 4, 5, 6};
    return dd;
}

/// Index of the swap of `axis`, `round`, `face` (0 = low, 1 = high), or -1.
int swap_of(const cpu::comm::Halo& h, int axis, int round, int face) {
    for (int i = 0; i < static_cast<int>(h.size()); ++i) {
        if (h[i].dim == axis && h[i].round == round) {
            const bool is_high = h[i].sign > 0;
            if (is_high == (face == 1))
                return i;
        }
    }
    return -1;
}

/// Uniform DD with Angstrom bounds converted to fractional by the box.
DomainDecomposition uniform_dd(const std::array<int, 3>& dims,
                               const std::array<int, 3>& coords,
                               const cpu::Box& box) {
    DomainDecomposition dd;
    for (int d = 0; d < 3; ++d) {
        dd.dims[d] = dims[d];
        dd.coords[d] = coords[d];
        const double L = box.length(d);
        const double w = L / static_cast<double>(dims[d]);
        dd.sublo[d] = w * static_cast<double>(coords[d]);
        dd.subhi[d] = w * static_cast<double>(coords[d] + 1);
    }
    dd.compute_sublo_subhi(box);
    return dd;
}

/// The serial Allreduce(MAX) equivalent of `derive_uniform_rounds`.
std::array<int, 3> max_hops_over_coords(const DomainDecomposition& dd,
                                        const cpu::Box& box, double shell) {
    std::array<int, 3> rounds{0, 0, 0};
    for (int d = 0; d < 3; ++d) {
        int axis_max = 0;
        for (int c = 0; c < dd.dims[d]; ++c) {
            DomainDecomposition scan = dd;
            scan.coords[d] = c;
            const cpu::comm::Halo::HopNeed hops =
                cpu::comm::Halo::derive_hops(scan, box, shell);
            axis_max =
                std::max(axis_max, std::max(hops.minus[d], hops.plus[d]));
        }
        rounds[static_cast<std::size_t>(d)] = axis_max;
    }
    return rounds;
}

/// Two-row frame at the given fractional x, y = z inside the subdomain.
cpu::Frame x_probe_frame(const DomainDecomposition& dd, double x0, double x1) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(1.0);
    f.span(kAtom_x)[0] = static_cast<StorageReal>(x0);
    f.span(kAtom_x)[1] = static_cast<StorageReal>(x1);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_y)[i] = static_cast<StorageReal>(dd.sublo[1] + 1.0);
        f.span(kAtom_z)[i] = static_cast<StorageReal>(dd.sublo[2] + 1.0);
    }
    return f;
}

/// 20 x 10 x 16 A cell with an xy / yx tilt.
cpu::Box tilted_box(double xy, double yx) {
    Mat3 cell = Mat3::diagonal(20.0, 10.0, 16.0);
    cell(0, 1) = xy;
    cell(1, 0) = yx;
    return cpu::Box(cell);
}

} // namespace

// ═════════════════════════════════════════════════════════════════════════
// Swap
// ═════════════════════════════════════════════════════════════════════════

/// A swap with a real partner moves data, a `sendself` swap is not silent
/// either; only a missing partner is.
TEST(Swap, IsSilentOnlyWithoutPartner) {
    cpu::comm::Swap s;
    s.sendproc = 7;
    s.sendself = false;
    EXPECT_FALSE(s.is_silent());

    cpu::comm::Swap self;
    self.sendproc = 3;
    self.sendself = true;
    EXPECT_FALSE(self.is_silent());

    cpu::comm::Swap orphan;
    orphan.sendproc = cpu::comm::Swap::kNoPartner;
    orphan.sendself = false;
    EXPECT_TRUE(orphan.is_silent());
}

/// An interior swap shifts nothing.
TEST(Swap, PbcShiftIsZeroWithoutImageFlags) {
    cpu::comm::Swap s;
    double out[3] = {9.0, 9.0, 9.0};
    s.pbc_shift(bench_box(), out);
    EXPECT_DOUBLE_EQ(out[0], 0.0);
    EXPECT_DOUBLE_EQ(out[1], 0.0);
    EXPECT_DOUBLE_EQ(out[2], 0.0);
}

/// The displacement is formed against the CURRENT box, so a rescaled cell
/// cannot ship a stale shift. Same flags, two boxes, two answers.
TEST(Swap, PbcShiftTracksCurrentBox) {
    cpu::comm::Swap s;
    s.pbc[0] = +1;
    s.pbc[2] = -1;

    double out[3] = {};
    s.pbc_shift(bench_box(), out);
    EXPECT_DOUBLE_EQ(out[0], kBoxEdge);
    EXPECT_DOUBLE_EQ(out[1], 0.0);
    EXPECT_DOUBLE_EQ(out[2], -kBoxEdge);

    const cpu::Box grown =
        cpu::Box::orthorhombic(2.0 * kBoxEdge, kBoxEdge, 0.5 * kBoxEdge);
    s.pbc_shift(grown, out);
    EXPECT_DOUBLE_EQ(out[0], 2.0 * kBoxEdge);
    EXPECT_DOUBLE_EQ(out[2], -0.5 * kBoxEdge);
}

/// In a tilted cell a periodic image is a whole lattice vector, not just its
/// diagonal component.
TEST(Swap, PbcShiftIsFullLatticeVectorInTriclinicCell) {
    const cpu::Box box = tilted_box(4.0, 3.0);
    auto dd = split_x_dd(0);
    dd.cuts[0] = {0.0, 0.3, 1.0};
    dd.compute_sublo_subhi(box);
    cpu::comm::Halo halo;
    halo.setup_uniform(dd, box, 2.0, 0);
    double shift[3];
    halo[0].pbc_shift(box, shift);
    EXPECT_DOUBLE_EQ(shift[0], 20.0);
    EXPECT_DOUBLE_EQ(shift[1], 3.0);
    EXPECT_DOUBLE_EQ(shift[2], 0.0);
    halo[2].pbc_shift(box, shift);
    EXPECT_DOUBLE_EQ(shift[0], 4.0);
    EXPECT_DOUBLE_EQ(shift[1], 10.0);
}

// ═════════════════════════════════════════════════════════════════════════
// Halo::derive_hops
// ═════════════════════════════════════════════════════════════════════════

TEST(Halo, DeriveHopsOnUniformAxisIncludesExactEdge) {
    const auto box = cpu::Box::cubic(20);
    for (int nx : {1, 2, 4, 8}) {
        auto dd = ring_dd(nx, 0);
        for (double shell : {0., 2., 5., 10., 21., 41.}) {
            auto hops = cpu::comm::Halo::derive_hops(dd, box, shell);
            EXPECT_EQ(hops.minus[0], static_cast<int>(shell * nx / 20) + 1);
            EXPECT_EQ(hops.plus[0], hops.minus[0]);
            EXPECT_EQ(hops.minus[1], static_cast<int>(shell / 20) + 1);
        }
    }
}

TEST(Halo, DeriveHopsOnCutAxisIncludesCompletePeriodicRings) {
    const auto box = cpu::Box::cubic(20);
    const int minus[4] = {1, 1, 2, 3};
    const int plus[4] = {3, 2, 1, 1};
    for (int c = 0; c < 4; ++c) {
        auto dd = ring_dd(4, c);
        dd.cuts[0] = {0., .5, .6, .7, 1.};
        auto near = cpu::comm::Halo::derive_hops(dd, box, 5.);
        EXPECT_EQ(near.minus[0], minus[c]);
        EXPECT_EQ(near.plus[0], plus[c]);
        auto far = cpu::comm::Halo::derive_hops(dd, box, 25.);
        EXPECT_EQ(far.minus[0], minus[c] + 4);
        EXPECT_EQ(far.plus[0], plus[c] + 4);
    }
}

// ═════════════════════════════════════════════════════════════════════════
// Halo::derive_uniform_rounds
// ═════════════════════════════════════════════════════════════════════════

TEST(Halo, DeriveUniformRoundsOfProductionGeometryIsTwoTwoOne) {
    const cpu::Box box = cpu::Box::cubic(kBoxEdge);
    const DomainDecomposition dd =
        uniform_dd(/*dims=*/{8, 8, 4}, /*coords=*/{0, 0, 0}, box);

    const std::array<int, 3> rounds =
        cpu::comm::Halo::derive_uniform_rounds(dd, box, kShell);

    EXPECT_EQ(rounds[0], 2);
    EXPECT_EQ(rounds[1], 2);
    EXPECT_EQ(rounds[2], 1);
}

/// Equal to the serial Allreduce(MAX) of `derive_hops` over every grid
/// coordinate, on a uniform grid and on a grid with explicit cut planes.
TEST(Halo, DeriveUniformRoundsMatchesMaxOfDeriveHops) {
    {
        SCOPED_TRACE("uniform grid");
        const cpu::Box box = cpu::Box::cubic(40.0);
        const DomainDecomposition dd =
            uniform_dd(/*dims=*/{4, 3, 2}, /*coords=*/{1, 1, 0}, box);
        const double shell =
            11.0; // [Angstrom]; inside L - w_self on every axis

        const std::array<int, 3> rounds =
            cpu::comm::Halo::derive_uniform_rounds(dd, box, shell);
        const std::array<int, 3> expect = max_hops_over_coords(dd, box, shell);

        for (int d = 0; d < 3; ++d) {
            SCOPED_TRACE("axis " + std::to_string(d));
            EXPECT_EQ(rounds[static_cast<std::size_t>(d)],
                      expect[static_cast<std::size_t>(d)]);
        }
    }
    {
        SCOPED_TRACE("cuts grid");
        constexpr double L = 20.0; // [Angstrom]
        const cpu::Box box = cpu::Box::cubic(L);
        const double shell = 5.0; // [Angstrom]

        DomainDecomposition dd;
        dd.dims[0] = 4;
        dd.dims[1] = 3;
        dd.dims[2] = 1;
        dd.coords[0] = 0;
        dd.coords[1] = 0;
        dd.coords[2] = 0;
        // x widths {10, 2, 2, 6} A; y widths {4, 6, 10} A.
        dd.cuts[0] = std::vector<double>{0.0, 0.5, 0.6, 0.7, 1.0};
        dd.cuts[1] = std::vector<double>{0.0, 0.2, 0.5, 1.0};
        for (int d = 0; d < 3; ++d) {
            const std::vector<double>& cuts_d =
                dd.cuts[static_cast<std::size_t>(d)];
            if (!cuts_d.empty()) {
                dd.sublo[d] =
                    cuts_d[static_cast<std::size_t>(dd.coords[d])] * L;
                dd.subhi[d] =
                    cuts_d[static_cast<std::size_t>(dd.coords[d] + 1)] * L;
            } else {
                dd.sublo[d] = 0.0;
                dd.subhi[d] = L;
            }
        }

        const std::array<int, 3> rounds =
            cpu::comm::Halo::derive_uniform_rounds(dd, box, shell);
        const std::array<int, 3> expect = max_hops_over_coords(dd, box, shell);

        for (int d = 0; d < 3; ++d) {
            SCOPED_TRACE("axis " + std::to_string(d));
            EXPECT_EQ(rounds[static_cast<std::size_t>(d)],
                      expect[static_cast<std::size_t>(d)]);
        }
    }
}

TEST(Halo, DeriveUniformRoundsGivesUndecomposedAxisPeriodicRings) {
    const cpu::Box box = cpu::Box::orthorhombic(30.0, 8.0, 16.0);
    const DomainDecomposition dd =
        uniform_dd(/*dims=*/{2, 1, 1}, /*coords=*/{0, 0, 0}, box);

    const std::array<int, 3> rounds =
        cpu::comm::Halo::derive_uniform_rounds(dd, box, /*shell=*/12.0);

    EXPECT_EQ(rounds[0], 1); // ceil(12 * 2 / 30)
    EXPECT_EQ(rounds[1], 2);
    EXPECT_EQ(rounds[2], 1);
}

TEST(Halo, DeriveUniformRoundsAddsRoundWhenShellEqualsSlabWidth) {
    const cpu::Box box = cpu::Box::cubic(20.0);
    // coords {1,1,1} makes `subhi - sublo == L/dims` bit-exact (w = 5 A).
    const DomainDecomposition dd =
        uniform_dd(/*dims=*/{4, 4, 4}, /*coords=*/{1, 1, 1}, box);
    const double w = 20.0 / 4.0; // 5 A, one slab

    const std::array<int, 3> rounds =
        cpu::comm::Halo::derive_uniform_rounds(dd, box, w);

    EXPECT_EQ(rounds[0], 2);
    EXPECT_EQ(rounds[1], 2);
    EXPECT_EQ(rounds[2], 2);
}

TEST(Halo, DeriveUniformRoundsKeepsBoundaryRoundForZeroShell) {
    const cpu::Box box = cpu::Box::cubic(kBoxEdge);
    const DomainDecomposition dd =
        uniform_dd(/*dims=*/{8, 8, 4}, /*coords=*/{0, 0, 0}, box);

    const std::array<int, 3> rounds =
        cpu::comm::Halo::derive_uniform_rounds(dd, box, /*shell=*/0.0);

    EXPECT_EQ(rounds[0], 1);
    EXPECT_EQ(rounds[1], 1);
    EXPECT_EQ(rounds[2], 1);
}

TEST(Halo, DeriveUniformRoundsIsRankConsistent) {
    const auto box = cpu::Box::orthorhombic(10., 20., 20.);
    for (int c = 0; c < 2; ++c) {
        auto dd = uniform_dd({2, 1, 1}, {c, 0, 0}, box);
        auto rounds = cpu::comm::Halo::derive_uniform_rounds(dd, box, 9.);
        EXPECT_EQ(rounds, (std::array<int, 3>{2, 1, 1}));
    }
}

// ═════════════════════════════════════════════════════════════════════════
// Halo::setup
// ═════════════════════════════════════════════════════════════════════════

TEST(Halo, SetupOmitsOpenAxisImages) {
    const auto dd = split_x_dd(0);
    cpu::comm::Halo list;
    const cpu::Box slab(test_box().cell(), {true, true, false});
    list.setup(dd, slab, kHaloCutoff, 0);
    EXPECT_EQ(list.maxneed(2), 0);
    EXPECT_EQ(list.size(), 4u);
}

TEST(Halo, SetupExpandsOneFacePairPerAxis) {
    const DomainDecomposition dd = split_x_dd(/*rank=*/0);
    cpu::comm::Halo list;
    list.setup(dd, test_box(), kHaloCutoff, /*my_rank=*/0);

    // need_d = ceil(r_halo * dims_d / L_d): x -> ceil(0.3), y -> ceil(0.3),
    // z -> ceil(0.1875), all 1 => nswap = 2 * (1 + 1 + 1).
    EXPECT_EQ(list.maxneed(0), 1);
    EXPECT_EQ(list.maxneed(1), 1);
    EXPECT_EQ(list.maxneed(2), 1);
    ASSERT_EQ(static_cast<int>(list.size()), 6);

    const int expect_dim[6] = {0, 0, 1, 1, 2, 2};
    const int expect_sign[6] = {-1, +1, -1, +1, -1, +1};
    for (int i = 0; i < 6; ++i) {
        SCOPED_TRACE("swap " + std::to_string(i));
        EXPECT_EQ(list[i].dim, expect_dim[i]);
        EXPECT_EQ(list[i].sign, expect_sign[i]);
    }

    // dims[0] == 2: both x neighbours are rank 1, so this holds under either
    // lo/hi pairing convention. Undecomposed axes point back at this rank.
    EXPECT_EQ(list[0].sendproc, 1);
    EXPECT_EQ(list[0].recvproc, 1);
    EXPECT_EQ(list[1].sendproc, 1);
    EXPECT_EQ(list[1].recvproc, 1);
    for (int i = 2; i < 6; ++i) {
        SCOPED_TRACE("swap " + std::to_string(i));
        EXPECT_EQ(list[i].sendproc, 0);
        EXPECT_EQ(list[i].recvproc, 0);
    }
}

TEST(Halo, SetupSetsImageFlagsAtGlobalBoxEdges) {
    cpu::comm::Halo lo_edge;
    lo_edge.setup(split_x_dd(/*rank=*/0), test_box(), kHaloCutoff,
                  /*my_rank=*/0);
    // coords[0] == 0: the -x partner sits at the far side of the global box.
    expect_pbc(lo_edge[0], +1, 0, 0);
    // coords[0] == 0 != dims[0]-1: the +x partner is an interior neighbour.
    expect_pbc(lo_edge[1], 0, 0, 0);

    cpu::comm::Halo hi_edge;
    hi_edge.setup(split_x_dd(/*rank=*/1), test_box(), kHaloCutoff,
                  /*my_rank=*/1);
    expect_pbc(hi_edge[0], 0, 0, 0);
    // coords[0] == dims[0]-1: the +x partner wraps to the low side.
    expect_pbc(hi_edge[1], -1, 0, 0);

    // Undecomposed axes transmit nothing (`sendself`), so they record no
    // image shift at all — periodicity there is the pair kernel's min-image.
    for (int i = 2; i < 6; ++i) {
        SCOPED_TRACE("swap " + std::to_string(i));
        EXPECT_EQ(lo_edge[i].pbc[i / 2], i % 2 == 0 ? 1 : -1);
        EXPECT_EQ(hi_edge[i].pbc[i / 2], i % 2 == 0 ? 1 : -1);
    }
}

TEST(Halo, SetupMarksUndecomposedAxesSendself) {
    cpu::comm::Halo list;
    list.setup(split_x_dd(/*rank=*/0), test_box(), kHaloCutoff, /*my_rank=*/0);
    ASSERT_EQ(static_cast<int>(list.size()), 6);

    EXPECT_FALSE(list[0].sendself);
    EXPECT_FALSE(list[1].sendself);
    for (int i = 2; i < 6; ++i) { // y and z: dims == 1
        SCOPED_TRACE("swap " + std::to_string(i));
        EXPECT_TRUE(list[i].sendself);
        EXPECT_EQ(list[i].nrecv, 0);
    }
    EXPECT_EQ(list.total_recv(), 0);
}

TEST(Halo, SetupMakesEverySwapSendselfOnSingleRank) {
    cpu::comm::Halo list;
    list.setup(single_rank_dd(), test_box(), kHaloCutoff, /*my_rank=*/0);

    ASSERT_EQ(static_cast<int>(list.size()), 6);
    for (int i = 0; i < 6; ++i) {
        SCOPED_TRACE("swap " + std::to_string(i));
        EXPECT_TRUE(list[i].sendself);
        EXPECT_EQ(list[i].sendproc, 0);
        EXPECT_EQ(list[i].recvproc, 0);
        EXPECT_EQ(list[i].nrecv, 0);
        EXPECT_EQ(list[i].pbc[i / 2], i % 2 == 0 ? 1 : -1);
    }
    EXPECT_EQ(list.total_recv(), 0);
}

TEST(Halo, SetupDerivesMultiHopWhenShellExceedsSubdomain) {
    // 20 A box split 4 ways: sub = 5 A, shell 6 A => ceil(1.2) = 2 hops,
    // and 2 <= dims - 1 = 3, so the minimum-image bound is satisfied.
    DomainDecomposition four_way;
    four_way.dims[0] = 4;
    four_way.dims[1] = 1;
    four_way.dims[2] = 1;
    four_way.coords[0] = 1;
    four_way.sublo[0] = 5.0;
    four_way.subhi[0] = 10.0;
    four_way.sublo[1] = 0.0;
    four_way.subhi[1] = 10.0;
    four_way.sublo[2] = 0.0;
    four_way.subhi[2] = 16.0;
    four_way.face_neighbors = std::array<int, 6>{0, 2, 1, 1, 1, 1};

    four_way.compute_sublo_subhi(test_box());
    cpu::comm::Halo list;
    ASSERT_NO_THROW(list.setup(four_way, test_box(), 6.0, /*my_rank=*/1));
    EXPECT_EQ(list.max_hops(0), 2);

    // Minimum-image bound: 10.5 A > L - w_self = 20 - 10 A. Still refused,
    // and no longer with the "fewer ranks" how-to.
    const DomainDecomposition dd = split_x_dd(/*rank=*/0);
    cpu::comm::Halo over;
    ASSERT_NO_THROW(over.setup(dd, test_box(), 10.5, /*my_rank=*/0));
    EXPECT_EQ(over.max_hops(0), 2);
}

TEST(Halo, SetupAddsHopWhenShellReachesSubdomainWidth) {
    const DomainDecomposition dd = split_x_dd(/*rank=*/0);

    cpu::comm::Halo just_under;
    EXPECT_NO_THROW(
        just_under.setup(dd, test_box(), 10.0 - 1e-9, /*my_rank=*/0));
    EXPECT_EQ(just_under.maxneed(0), 1);
    EXPECT_EQ(static_cast<int>(just_under.size()), 6);

    cpu::comm::Halo exact;
    EXPECT_NO_THROW(exact.setup(dd, test_box(), 10.0, /*my_rank=*/0));
    EXPECT_EQ(exact.maxneed(0), 2);
    EXPECT_EQ(static_cast<int>(exact.size()), 10);
}

TEST(Halo, SetupGivesUndecomposedAxisPeriodicRingHops) {
    const DomainDecomposition dd = thin_y_axis_dd(/*rank=*/0);
    cpu::comm::Halo list;
    // 12 A shell: fits the 15 A x sub-slab, but L_y = 8 A would give a naive
    // ceil(12 * 1 / 8) = 2 on the undecomposed y axis.
    ASSERT_NO_THROW(list.setup(dd, thin_y_axis_box(), 12.0, /*my_rank=*/0));

    EXPECT_EQ(list.maxneed(0), 1); // ceil(12 * 2 / 30) = 1, decomposed
    EXPECT_EQ(list.maxneed(1), 2); // forced by dims[1] == 1, not derived
    EXPECT_EQ(list.maxneed(2), 1);
    ASSERT_EQ(static_cast<int>(list.size()), 8);

    for (int i = 2; i < 4; ++i) { // the thin y axis
        SCOPED_TRACE("swap " + std::to_string(i));
        EXPECT_EQ(list[i].dim, 1);
        EXPECT_TRUE(list[i].sendself);
        EXPECT_EQ(list[i].nrecv, 0);
    }
    EXPECT_FALSE(list[0].sendself); // x is still a real exchange
    EXPECT_FALSE(list[1].sendself);
    EXPECT_EQ(list.total_recv(), 0);
}

TEST(Halo, SetupTracksBoxShrinkAndIsIdempotent) {
    auto dd = ring_dd(4, 1);
    cpu::comm::Halo halo;
    halo.setup(dd, cpu::Box::cubic(20), 6.6, 1);
    EXPECT_EQ(halo.max_hops(0), 2);
    halo.setup(dd, cpu::Box::cubic(10), 6.6, 1);
    EXPECT_EQ(halo.max_hops(0), 3);
    EXPECT_EQ(halo.nswap(0), 6);
    EXPECT_DOUBLE_EQ(halo.shell_width(), 6.6);
    halo.setup(dd, cpu::Box::cubic(10), 6.6, 1);
    EXPECT_EQ(halo.max_hops(0), 3);
    EXPECT_EQ(halo.max_hops(1), 1);
}

/// Round 1 of each axis ships everything within the shell of the face: the
/// far side of the band is an open sentinel, the near side the shell edge.
TEST(Halo, SetupBoundsRoundOneBandOnOneSide) {
    {
        SCOPED_TRACE("split x, setup");
        cpu::comm::Halo list;
        list.setup(split_x_dd(/*rank=*/0), test_box(), kHaloCutoff,
                   /*my_rank=*/0);
        // Finite band edges, in this rank's own coordinate frame; the open
        // side carries a sentinel far outside any physical box.
        EXPECT_DOUBLE_EQ(list[0].slabhi, 3.0 / 20.0); // sublo[0] + cutoff
        EXPECT_LT(list[0].slablo, -1.0e6);            // -BIG
        EXPECT_DOUBLE_EQ(list[1].slablo, 7.0 / 20.0); // subhi[0] - cutoff
        EXPECT_GT(list[1].slabhi, 1.0e6);             // +BIG
    }
    {
        SCOPED_TRACE("bench grid, setup_uniform");
        cpu::comm::Halo h;
        const DomainDecomposition dd = brick_dd(8, 8, 4, 3, 3, 1);
        h.setup_uniform(dd, bench_box(), kShell, /*my_rank=*/0);
        const int lo = swap_of(h, 0, 1, 0);
        const int hi = swap_of(h, 0, 1, 1);
        ASSERT_GE(lo, 0);
        ASSERT_GE(hi, 0);
        EXPECT_LT(h[lo].slablo, -1.0e6);
        EXPECT_DOUBLE_EQ(h[lo].slabhi, dd.sublo[0] + kShell / kBoxEdge);
        EXPECT_DOUBLE_EQ(h[hi].slablo, dd.subhi[0] - kShell / kBoxEdge);
        EXPECT_GT(h[hi].slabhi, 1.0e6);
    }
}

TEST(Halo, SetupClosesForwardingRoundBandAtMidPlane) {
    cpu::comm::Halo h;
    const DomainDecomposition dd = brick_dd(8, 8, 4, 3, 3, 1);
    h.setup_uniform(dd, bench_box(), kShell, /*my_rank=*/0);
    ASSERT_EQ(h.max_hops(0), 2);

    const double mid = 0.5 * (dd.sublo[0] + dd.subhi[0]);
    const int lo = swap_of(h, 0, 2, 0);
    const int hi = swap_of(h, 0, 2, 1);
    ASSERT_GE(lo, 0);
    ASSERT_GE(hi, 0);

    EXPECT_DOUBLE_EQ(h[lo].slablo, mid);
    EXPECT_DOUBLE_EQ(h[lo].slabhi, dd.sublo[0] + kShell / kBoxEdge);
    EXPECT_DOUBLE_EQ(h[hi].slablo, dd.subhi[0] - kShell / kBoxEdge);
    EXPECT_DOUBLE_EQ(h[hi].slabhi, mid);

    // Neither edge is a sentinel: an open band is exactly the defect.
    EXPECT_GT(h[lo].slablo, -1.0e6);
    EXPECT_LT(h[lo].slabhi, 1.0e6);
    EXPECT_GT(h[hi].slablo, -1.0e6);
    EXPECT_LT(h[hi].slabhi, 1.0e6);
}

TEST(Halo, SetupRejectsOversizedImposedRoundsWithoutMutation) {
    Mat3 cell = Mat3::diagonal(20.0, 10.0, 16.0);
    cell(0, 1) = 3.0;
    cpu::Box box(cell);
    auto dd = split_x_dd(0);
    dd.compute_sublo_subhi(box);
    cpu::comm::Halo halo;
    halo.setup_uniform(dd, box, 2.0, 0);
    const auto previous_size = halo.size();
    const int previous_hops = halo.max_hops(0);
    const int excessive[3] = {std::numeric_limits<int>::max(), 1, 1};
    EXPECT_THROW(halo.setup(dd, box, 2.0, 0, excessive), std::length_error);
    EXPECT_EQ(halo.size(), previous_size);
    EXPECT_EQ(halo.max_hops(0), previous_hops);
}

// ═════════════════════════════════════════════════════════════════════════
// Halo::setup_uniform
// ═════════════════════════════════════════════════════════════════════════

/// Triclinic slabs are measured by the reciprocal face height, not the edge.
TEST(Halo, SetupUniformUsesFaceHeightInTriclinicCell) {
    const cpu::Box box = tilted_box(4.0, 3.0);
    auto dd = split_x_dd(0);
    dd.cuts[0] = {0.0, 0.3, 1.0};
    dd.compute_sublo_subhi(box);
    cpu::comm::Halo halo;
    halo.setup_uniform(dd, box, 2.0, 0);
    EXPECT_NEAR(halo[0].slabhi, 2.0 / box.face_height(0), 1e-15);
}

/// The property every tag-0 post rests on: a swap sends across its own face
/// and hears back across the OPPOSITE one, so this rank's swap `s` and its
/// partner's swap `s` are one exchange. LAMMPS `CommBrick::setup`,
/// `sendproc = procneigh[dim][0]` / `recvproc = procneigh[dim][1]`.
///
/// Every swap of every axis, every round: `sendproc` is its own face's
/// neighbour and `recvproc` is the other one, table-wide.
TEST(Halo, SetupUniformPairsSendAndReceiveAcrossOppositeFaces) {
    cpu::comm::Halo h;
    // Multi-hop on x and y so this covers forwarding rounds too, not just
    // round 1.
    auto dd = brick_dd(8, 8, 4, 3, 3, 1);
    h.setup_uniform(dd, bench_box(), kShell, /*my_rank=*/0);
    ASSERT_EQ(static_cast<int>(h.size()), 10);

    for (int s = 0; s < static_cast<int>(h.size()); ++s) {
        const cpu::comm::Swap& swap = h[s];
        SCOPED_TRACE("swap " + std::to_string(s));
        const std::size_t own =
            static_cast<std::size_t>(2 * swap.dim + (swap.sign > 0 ? 1 : 0));
        const std::size_t other =
            static_cast<std::size_t>(2 * swap.dim + (swap.sign > 0 ? 0 : 1));
        EXPECT_EQ(swap.sendproc, dd.face_neighbors[own]);
        EXPECT_EQ(swap.recvproc, dd.face_neighbors[other]);
        EXPECT_NE(swap.sendproc, swap.recvproc);
    }
}

/// At `dims[d] == 2` both faces address the same rank, so the pairing
/// degenerates to `sendproc == recvproc` — the geometry the mirrored
/// convention deadlocked on. It stays legal here only because the two swaps
/// run in order: one message per pair per swap, tag 0.
TEST(Halo, SetupUniformAddressesOnePartnerOnTwoRankAxis) {
    cpu::comm::Halo h;
    auto dd = brick_dd(2, 1, 1, 0, 0, 0);
    // dims[0] == 2: the low and high x partner are the same rank.
    dd.face_neighbors[0] = 1;
    dd.face_neighbors[1] = 1;
    h.setup_uniform(dd, bench_box(), kShell, /*my_rank=*/0);
    ASSERT_GE(static_cast<int>(h.size()), 2);
    for (int s = 0; s < static_cast<int>(h.size()); ++s) {
        if (h[s].dim != 0)
            continue;
        SCOPED_TRACE("swap " + std::to_string(s));
        EXPECT_EQ(h[s].sendproc, 1);
        EXPECT_EQ(h[s].recvproc, 1);
        EXPECT_FALSE(h[s].is_silent());
    }
}

/// Every rank on an axis must expand the same number of rounds, or a partner
/// posts a receive nobody answers. `setup_uniform` sweeps all coordinates, so
/// a corner rank and an interior rank agree.
TEST(Halo, SetupUniformGivesEveryRankTheSameTable) {
    cpu::comm::Halo corner;
    cpu::comm::Halo interior;
    corner.setup_uniform(brick_dd(8, 8, 4, 0, 0, 0), bench_box(), kShell, 0);
    interior.setup_uniform(brick_dd(8, 8, 4, 4, 5, 2), bench_box(), kShell, 0);

    EXPECT_EQ(corner.size(), interior.size());
    for (int d = 0; d < 3; ++d) {
        SCOPED_TRACE("axis " + std::to_string(d));
        EXPECT_EQ(corner.maxneed(d), interior.maxneed(d));
        EXPECT_EQ(corner.max_hops(d), interior.max_hops(d));
    }
}

TEST(Halo, SetupUniformChainsThreeHopsToShellEdge) {
    cpu::comm::Halo h;
    const DomainDecomposition dd = brick_dd(16, 4, 4, 5, 1, 1);
    h.setup_uniform(dd, bench_box(), kShell, /*my_rank=*/0);
    ASSERT_EQ(h.max_hops(0), 3);

    const double w = dd.subhi[0] - dd.sublo[0];
    // Round 1 delivers the neighbour's whole slab; each later round adds at
    // most one more slab, clipped at sublo + shell. Reach after r rounds is
    // min(r * w, shell) beyond the face.
    double reach = 0.0;
    for (int r = 1; r <= h.max_hops(0); ++r) {
        const int lo = swap_of(h, 0, r, 0);
        ASSERT_GE(lo, 0) << "missing low-face swap at round " << r;
        reach = std::min(static_cast<double>(r) * w, kShell / kBoxEdge);
    }
    // Three hops of 3.938 A cover 11.81 A >= the 11 A shell.
    EXPECT_GE(3.0 * w, kShell / kBoxEdge);
    EXPECT_NEAR(reach, kShell / kBoxEdge, 1e-9);

    // And the deepest round is still clipped at the receiver's shell edge,
    // not left open.
    const int deepest = swap_of(h, 0, 3, 0);
    EXPECT_DOUBLE_EQ(h[deepest].slabhi, dd.sublo[0] + kShell / kBoxEdge);
    EXPECT_LT(h[deepest].slabhi, 1.0e6);
}

TEST(Halo, SetupUniformKeepsForwardingRoundsInsideReceiverShell) {
    for (const auto& g :
         {std::array<int, 3>{8, 8, 4}, std::array<int, 3>{16, 4, 4}}) {
        cpu::comm::Halo h;
        const DomainDecomposition dd = brick_dd(g[0], g[1], g[2], 1, 1, 1);
        h.setup_uniform(dd, bench_box(), kShell, /*my_rank=*/0);
        for (int i = 0; i < static_cast<int>(h.size()); ++i) {
            if (h[i].round <= 1 || h[i].sendself)
                continue;
            SCOPED_TRACE("dims " + std::to_string(g[0]) + " swap "
                         + std::to_string(i));
            const int d = h[i].dim;
            if (h[i].sign < 0)
                EXPECT_LE(h[i].slabhi, dd.sublo[d] + kShell / kBoxEdge + 1e-9);
            else
                EXPECT_GE(h[i].slablo, dd.subhi[d] - kShell / kBoxEdge - 1e-9);
        }
    }
}

// ═════════════════════════════════════════════════════════════════════════
// Halo::rebuild_sendlist
// ═════════════════════════════════════════════════════════════════════════

/// Rows exactly on a round-1 band edge ship.
TEST(Halo, RebuildSendlistIncludesRowsOnBandEdges) {
    const cpu::Frame frame = x_chain_frame();
    cpu::comm::Halo list;
    list.setup(split_x_dd(/*rank=*/0), test_box(), kHaloCutoff, /*my_rank=*/0);

    list.rebuild_sendlist(/*iswap=*/0, frame, /*sources_end=*/10);
    list.rebuild_sendlist(/*iswap=*/1, frame, /*sources_end=*/10);

    // q <= 3.0  -> x = 0, 1, 2, 3   (row 3 sits ON the edge and ships)
    EXPECT_EQ(list[0].sendlist, (std::vector<int>{0, 1, 2, 3}));
    // q >= 7.0  -> x = 7, 8, 9      (row 7 sits ON the edge and ships)
    EXPECT_EQ(list[1].sendlist, (std::vector<int>{7, 8, 9}));
}

TEST(Halo, RebuildSendlistScansOnlyUpToSourcesEnd) {
    const cpu::Frame frame = x_chain_frame();
    cpu::comm::Halo list;
    list.setup(split_x_dd(/*rank=*/0), test_box(), kHaloCutoff, /*my_rank=*/0);

    list.rebuild_sendlist(/*iswap=*/0, frame, /*sources_end=*/12);
    list.rebuild_sendlist(/*iswap=*/1, frame, /*sources_end=*/12);

    // row 10 (x = -0.5) enters the lo band; row 11 (x = 10.5) the hi band.
    EXPECT_EQ(list[0].sendlist, (std::vector<int>{0, 1, 2, 3, 10}));
    EXPECT_EQ(list[1].sendlist, (std::vector<int>{7, 8, 9, 11}));

    // Shrinking the scan back drops them again (refill, not append).
    list.rebuild_sendlist(/*iswap=*/0, frame, /*sources_end=*/10);
    EXPECT_EQ(list[0].sendlist, (std::vector<int>{0, 1, 2, 3}));
}

/// The band test uses fractional coordinates in a tilted cell.
TEST(Halo, RebuildSendlistSelectsByFractionalCoordinateInTriclinicCell) {
    const cpu::Box box = tilted_box(4.0, 3.0);
    auto dd = split_x_dd(0);
    dd.cuts[0] = {0.0, 0.3, 1.0};
    dd.compute_sublo_subhi(box);
    cpu::comm::Halo halo;
    halo.setup_uniform(dd, box, 2.0, 0);

    cpu::Frame frame(2);
    frame.box = box;
    for (int i = 0; i < 2; ++i) {
        const Vec3 point = box.to_cartesian({i == 0 ? 0.05 : 0.2, 0.95, 0.5});
        frame.span(kAtom_x)[i] = point[0];
        frame.span(kAtom_y)[i] = point[1];
        frame.span(kAtom_z)[i] = point[2];
    }
    halo.rebuild_sendlist(0, frame, 2);
    ASSERT_EQ(halo[0].sendlist.size(), 1u);
    EXPECT_EQ(halo[0].sendlist[0], 0);
}

TEST(Halo, RebuildSendlistWindowShipsOnlyRowsInsideForwardingBand) {
    cpu::comm::Halo h;
    const DomainDecomposition dd = brick_dd(8, 8, 4, 3, 3, 1);
    h.setup_uniform(dd, bench_box(), kShell, /*my_rank=*/0);
    const int lo = swap_of(h, 0, 2, 0);
    ASSERT_GE(lo, 0);

    const double band_lo = h[lo].slablo;
    const double band_hi = h[lo].slabhi;

    // Six rows: two below the band, two inside, two above.
    const double xs[6] = {band_lo - 0.01,  band_lo - 0.005, band_lo + 0.001,
                          band_hi - 0.001, band_hi + 0.005, band_hi + 0.01};
    cpu::Frame f(6);
    f.box = cpu::Box::cubic(1.0);
    for (int i = 0; i < 6; ++i) {
        f.span(kAtom_x)[i] = static_cast<StorageReal>(xs[i]);
        f.span(kAtom_y)[i] = static_cast<StorageReal>(dd.sublo[1] + 1.0);
        f.span(kAtom_z)[i] = static_cast<StorageReal>(dd.sublo[2] + 1.0);
    }

    h.rebuild_sendlist(lo, f, /*first=*/0, /*last=*/6);
    EXPECT_EQ(h[lo].sendlist, (std::vector<int>{2, 3}));
}

TEST(Halo, RebuildSendlistWindowIncludesForwardingBandEdges) {
    cpu::comm::Halo h;
    const DomainDecomposition dd = brick_dd(8, 8, 4, 3, 3, 1);
    h.setup_uniform(dd, bench_box(), kShell, /*my_rank=*/0);
    const int lo = swap_of(h, 0, 2, 0);

    const cpu::Frame f = x_probe_frame(dd, h[lo].slablo, h[lo].slabhi);

    h.rebuild_sendlist(lo, f, /*first=*/0, /*last=*/2);
    EXPECT_EQ(h[lo].sendlist, (std::vector<int>{0, 1}));
}

TEST(Halo, RebuildSendlistWindowSortsSharedWindowAtMidPlane) {
    cpu::comm::Halo h;
    const DomainDecomposition dd = brick_dd(8, 8, 4, 3, 3, 1);
    h.setup_uniform(dd, bench_box(), kShell, /*my_rank=*/0);
    const int lo = swap_of(h, 0, 2, 0);
    const int hi = swap_of(h, 0, 2, 1);
    ASSERT_GE(lo, 0);
    ASSERT_GE(hi, 0);

    // Row 0: a ghost delivered across the LOW face at round 1 — it lives
    // just below this subdomain. Row 1: one delivered across the HIGH
    // face, just above. Both are within the forwardable depth
    // (`shell - w` = 3.125 A here), so only the mid-plane edge tells them
    // apart.
    const double depth =
        0.5 * (kShell / kBoxEdge - (dd.subhi[0] - dd.sublo[0]));
    const cpu::Frame f =
        x_probe_frame(dd, dd.sublo[0] - depth, dd.subhi[0] + depth);

    h.rebuild_sendlist(lo, f, /*first=*/0, /*last=*/2);
    EXPECT_EQ(h[lo].sendlist, (std::vector<int>{1}));
    h.rebuild_sendlist(hi, f, /*first=*/0, /*last=*/2);
    EXPECT_EQ(h[hi].sendlist, (std::vector<int>{0}));
}

// ═════════════════════════════════════════════════════════════════════════
// Halo::commit_recv / total_recv / invalidate
// ═════════════════════════════════════════════════════════════════════════

TEST(Halo, CommitRecvAssignsPrefixSumSlots) {
    cpu::comm::Halo list;
    list.setup(split_x_dd(/*rank=*/0), test_box(), kHaloCutoff, /*my_rank=*/0);
    ASSERT_EQ(static_cast<int>(list.size()), 6);

    const int nrecv[6] = {3, 2, 0, 0, 0, 0};
    constexpr int n_local = 10;
    int next_slot = n_local;
    for (int i = 0; i < 6; ++i)
        next_slot = list.commit_recv(i, nrecv[i], next_slot);

    const int expect_first[6] = {10, 13, 15, 15, 15, 15};
    for (int i = 0; i < 6; ++i) {
        SCOPED_TRACE("swap " + std::to_string(i));
        EXPECT_EQ(list[i].nrecv, nrecv[i]);
        EXPECT_EQ(list[i].firstrecv, expect_first[i]);
    }
    EXPECT_EQ(next_slot, 15);
    EXPECT_EQ(list.total_recv(), 5);
}

TEST(Halo, CommitRecvRejectsSlotOverflowBeforeMutation) {
    auto dd = split_x_dd(0);
    cpu::comm::Halo halo;
    halo.setup(dd, test_box(), 2.0, 0);
    const int maximum = std::numeric_limits<int>::max();
    EXPECT_THROW(halo.commit_recv(0, 1, maximum), std::overflow_error);
    EXPECT_EQ(halo[0].nrecv, 0);
    EXPECT_EQ(halo[0].firstrecv, 0);
    EXPECT_EQ(halo.commit_recv(0, maximum, 0), maximum);
}

/// Independent records still cannot overflow the total count query.
TEST(Halo, TotalRecvRejectsCountOverflow) {
    auto dd = split_x_dd(0);
    cpu::comm::Halo halo;
    halo.setup(dd, test_box(), 2.0, 0);
    const int maximum = std::numeric_limits<int>::max();
    EXPECT_EQ(halo.commit_recv(0, maximum, 0), maximum);
    EXPECT_EQ(halo.total_recv(), maximum);
    EXPECT_EQ(halo.commit_recv(1, 1, 0), 1);
    EXPECT_THROW((void)halo.total_recv(), std::overflow_error);
}

TEST(Halo, InvalidateClearsIndicesKeepsGeometry) {
    const cpu::Frame frame = x_chain_frame();
    cpu::comm::Halo list;
    list.setup(split_x_dd(/*rank=*/0), test_box(), kHaloCutoff, /*my_rank=*/0);
    list.rebuild_sendlist(/*iswap=*/0, frame, /*sources_end=*/10);
    list.rebuild_sendlist(/*iswap=*/1, frame, /*sources_end=*/10);
    int next_slot = 10;
    next_slot = list.commit_recv(0, 3, next_slot);
    next_slot = list.commit_recv(1, 2, next_slot);
    ASSERT_FALSE(list[0].sendlist.empty());
    ASSERT_EQ(list.total_recv(), 5);

    // Snapshot the geometry as plain scalars: `operator[]` is the only
    // element accessor the spec declares.
    int was_dim[6], was_sign[6], was_sendproc[6], was_recvproc[6];
    bool was_sendself[6];
    int was_pbc[6][3];
    double was_slablo[6], was_slabhi[6];
    for (int i = 0; i < 6; ++i) {
        was_dim[i] = list[i].dim;
        was_sign[i] = list[i].sign;
        was_sendproc[i] = list[i].sendproc;
        was_recvproc[i] = list[i].recvproc;
        was_sendself[i] = list[i].sendself;
        for (int d = 0; d < 3; ++d)
            was_pbc[i][d] = list[i].pbc[d];
        was_slablo[i] = list[i].slablo;
        was_slabhi[i] = list[i].slabhi;
    }

    list.invalidate();

    ASSERT_EQ(static_cast<int>(list.size()), 6);
    for (int i = 0; i < 6; ++i) {
        SCOPED_TRACE("swap " + std::to_string(i));
        // indices dropped
        EXPECT_TRUE(list[i].sendlist.empty());
        EXPECT_EQ(list[i].nrecv, 0);
        // geometry kept
        EXPECT_EQ(list[i].dim, was_dim[i]);
        EXPECT_EQ(list[i].sign, was_sign[i]);
        EXPECT_EQ(list[i].sendproc, was_sendproc[i]);
        EXPECT_EQ(list[i].recvproc, was_recvproc[i]);
        EXPECT_EQ(list[i].sendself, was_sendself[i]);
        expect_pbc(list[i], was_pbc[i][0], was_pbc[i][1], was_pbc[i][2]);
        EXPECT_DOUBLE_EQ(list[i].slablo, was_slablo[i]);
        EXPECT_DOUBLE_EQ(list[i].slabhi, was_slabhi[i]);
    }
    EXPECT_EQ(list.total_recv(), 0);
}

// ═════════════════════════════════════════════════════════════════════════
// Halo::stage_end / round_end
// ═════════════════════════════════════════════════════════════════════════

/// An axis stage spans all its rounds: three stages of two swaps at one hop
/// per axis; on the bench grid (hops 2,2,1) axis 0 owns [0, 4), axis 1
/// [4, 8), axis 2 [8, 10).
TEST(Halo, StageEndSpansAllRoundsOfOneAxis) {
    cpu::comm::Halo single;
    // 21 A subdomains against an 11 A shell => one hop per axis.
    single.setup_uniform(brick_dd(3, 3, 3, 1, 1, 1), bench_box(), kShell,
                         /*my_rank=*/0);
    ASSERT_EQ(static_cast<int>(single.size()), 6);
    for (int begin = 0; begin < 6; begin += 2) {
        SCOPED_TRACE("stage at " + std::to_string(begin));
        EXPECT_EQ(single.stage_end(begin), begin + 2);
    }

    cpu::comm::Halo h;
    h.setup_uniform(brick_dd(8, 8, 4, 3, 3, 1), bench_box(), kShell,
                    /*my_rank=*/0);
    // hops 2,2,1 => 2*(2+2+1) = 10 swaps.
    ASSERT_EQ(static_cast<int>(h.size()), 10);
    ASSERT_EQ(h.max_hops(0), 2);
    ASSERT_EQ(h.max_hops(1), 2);
    ASSERT_EQ(h.max_hops(2), 1);
    EXPECT_EQ(h.stage_end(0), 4);
    EXPECT_EQ(h.stage_end(4), 8);
    EXPECT_EQ(h.stage_end(8), 10);
}

/// A forwarding round is always just the (lo, hi) pair, also when its axis
/// stage spans several rounds — the distinction that makes both queries.
TEST(Halo, RoundEndIsTheFacePairOfOneHop) {
    cpu::comm::Halo single;
    single.setup_uniform(brick_dd(3, 3, 3, 1, 1, 1), bench_box(), kShell,
                         /*my_rank=*/0);
    ASSERT_EQ(static_cast<int>(single.size()), 6);
    for (int begin = 0; begin < 6; begin += 2) {
        SCOPED_TRACE("round at " + std::to_string(begin));
        EXPECT_EQ(single.round_end(begin), begin + 2);
    }

    cpu::comm::Halo h;
    h.setup_uniform(brick_dd(8, 8, 4, 3, 3, 1), bench_box(), kShell,
                    /*my_rank=*/0);
    ASSERT_EQ(static_cast<int>(h.size()), 10);
    EXPECT_EQ(h.round_end(0), 2);
    EXPECT_EQ(h.round_end(2), 4);
    EXPECT_EQ(h.round_end(8), 10);
}
