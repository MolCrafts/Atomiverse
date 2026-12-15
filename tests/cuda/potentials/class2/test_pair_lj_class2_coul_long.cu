/// @file tests/cuda/potentials/class2/test_pair_lj_class2_coul_long.cu
/// @brief Unit: `cuda::PairLJClass2CoulLong` against the same-arguments
///        `cpu::PairLJClass2CoulLong` (energy, every force component, six
///        virial components), with ring exceptions and the tail.
#include <array>
#include <cmath>
#include <map>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "cpu/neighbor/periodic_neighbor_fixture.h"
#include "cuda/precision_helpers.h"

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/class2/pair_lj_class2_coul_long.h"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/class2/pair_lj_class2_coul_long.cuh"

using namespace ATV;

namespace {

// The inverse powers amplify pair-coordinate errors in the 64-site lattice sum.
constexpr double kParity =
    atv_test::tolerance<ATV::cuda::force_t>(1e-9, 12 * 64);
constexpr double kBox = 12.0, kCut = 5.0, kSkin = 0.5, kAlpha = 0.32;
constexpr std::array<double, 3> kPcff{0.0, 0.0, 1.0};

// Three types; (0, 2) has an explicit row that must win over sixthpower.
std::vector<LJTypeCoeff> rows() {
    return {{0, 0, 0.054, 3.9},
            {1, 1, 0.020, 3.2},
            {2, 2, 0.13, 2.4},
            {0, 2, 0.07, 3.3, 4.5}};
}

/// A jittered 4×4×4 lattice of alternating charges; atoms 0-1-2-3-4 form a
/// five-membered ring (1-2 and 1-3 partners only, so its 1-4 pairs are
/// also 1-3 and stay excluded), atoms 20-21-22-23 a chain with one 1-4 pair.
cpu::Frame lattice(double box) {
    constexpr int side = 4, n = side * side * side;
    const double a = box / side;
    cpu::Frame f(n);
    int i = 0;
    for (int x = 0; x < side; ++x)
        for (int y = 0; y < side; ++y)
            for (int z = 0; z < side; ++z, ++i) {
                const double j = 0.18 * std::sin(1.7 * i + 0.3);
                f.span(kAtom_x)[i] = 0.4 + a * x + j;
                f.span(kAtom_y)[i] = 0.7 + a * y - 0.8 * j;
                f.span(kAtom_z)[i] = 1.1 + a * z + 0.5 * j;
                f.span(kAtom_charge)[i] = ((x + y + z) % 2) ? -0.4 : 0.4;
                f.span(kAtom_type)[i] = (x + 2 * z) % 3;
                f.span(kAtom_mass)[i] = 10.0;
                f.span(kAtom_tag)[i] = 1000 - 7 * i; // noncontiguous tags
            }
    f.box = cpu::Box::cubic(box);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    const auto tag = [&](int row) { return f.span(kAtom_tag)[row]; };
    for (int k = 0; k < 5; ++k)
        f.add_bond(tag(k), tag((k + 1) % 5), 1);
    for (int k = 20; k < 23; ++k)
        f.add_bond(tag(k), tag(k + 1), 1);
    f.build_special_list();
    return f;
}

cpu::Frame run_cpu(cpu::Frame f, bool tail) {
    cpu::md::NeighborList<> list{kCut, kSkin, 1, 0, true};
    cpu::PairLJClass2CoulLong pair(rows(), kAlpha, kCut, kPcff, kPcff, tail);
    test::PeriodicNeighborFixture fixture(f, kCut + kSkin,
                                          pair.declare_ghosts());
    auto& runtime = fixture.context;
    list.build({runtime, f});
    list.launch({runtime, f, 0, 0});
    pair.build({runtime, f});
    pair.launch({runtime, f, 0, 0, true, true});
    runtime.md.comm->reverse_comm({runtime, f, 0, 0});
    pair.destroy({runtime, f});
    list.destroy({runtime, f});
    return f;
}

cpu::Frame run_cuda(cpu::Frame f, bool tail) {
    cuda::Backend backend;
    backend.init();
    backend.materialize(f);
    auto& runtime = backend.context();
    auto& frame = backend.frame();
    cuda::NeighborList list{kCut, kSkin};
    cuda::PairLJClass2CoulLong pair(rows(), kAlpha, kCut, kPcff, kPcff, tail);
    list.build({runtime, frame});
    pair.build({runtime, frame});
    list.launch({runtime, frame, 0, 0});
    pair.launch({runtime, frame, 0, 0});
    backend.retrieve(f);
    pair.destroy({runtime, frame});
    list.destroy({runtime, frame});
    backend.shutdown();
    return f;
}

void expect_parity(const cpu::Frame& g, const cpu::Frame& c) {
    const double e = c.meta.get(kEnergy);
    ASSERT_GT(std::abs(c.meta.get(kEnergyPair)), 1e-3);
    EXPECT_NEAR(g.meta.get(kEnergy), e, kParity * (1 + std::abs(e)));
    EXPECT_NEAR(g.meta.get(kEnergyPair), c.meta.get(kEnergyPair),
                kParity * (1 + std::abs(e)));
    // Either backend may reorder rows (spatial sort): match atoms by tag.
    std::map<long long, int> row_of;
    for (int i = 0; i < g.nlocal(); ++i)
        row_of[static_cast<long long>(g.span(kAtom_tag)[i])] = i;
    ASSERT_EQ(row_of.size(), static_cast<std::size_t>(c.nlocal()));
    double fmax = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < c.nlocal(); ++i)
            fmax = std::max(fmax, std::abs(c.span(key)[i]));
    ASSERT_GT(fmax, 1e-3);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < c.nlocal(); ++i)
            EXPECT_NEAR(g.span(key)[row_of.at(
                            static_cast<long long>(c.span(kAtom_tag)[i]))],
                        c.span(key)[i], kParity * (1 + fmax))
                << "tag " << c.span(kAtom_tag)[i];
    const auto& wc = c.meta.get(kStress);
    const auto& wg = g.meta.get(kStress);
    double wmax = 0;
    for (int k = 0; k < 6; ++k)
        wmax = std::max(wmax, std::abs(wc[k]));
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(wg[k], wc[k], kParity * (1 + wmax)) << "virial " << k;
}

} // namespace

// Typed table with sixthpower mixing and an explicit IJ row, real-space
// Ewald, and ring/chain exceptions (1-2 and 1-3 at weight 0, 1-4 in the
// tiles) all agree with the CPU style.
TEST(PairLJClass2CoulLong, LaunchTypedPairAndRingMask) {
    expect_parity(run_cuda(lattice(kBox), false),
                  run_cpu(lattice(kBox), false));
}

// The tail is read from the live cell: two volumes, each matching the CPU.
TEST(PairLJClass2CoulLong, LaunchResidentVolume) {
    for (double box : {kBox, 1.15 * kBox}) {
        const cpu::Frame c = run_cpu(lattice(box), true);
        const cpu::Frame g = run_cuda(lattice(box), true);
        expect_parity(g, c);
        const cpu::Frame c0 = run_cpu(lattice(box), false);
        EXPECT_LT(c.meta.get(kEnergyPair) - c0.meta.get(kEnergyPair), 0)
            << "vacuous: the tail must lower the energy at box " << box;
    }
}

// A frame type without a diagonal row is refused, as on the CPU.
TEST(PairLJClass2CoulLong, BuildRejectsMissingDiagonalRow) {
    cpu::Frame f = lattice(kBox);
    f.span(kAtom_type)[7] = 3;
    EXPECT_THROW(run_cuda(std::move(f), false), std::invalid_argument);
}
