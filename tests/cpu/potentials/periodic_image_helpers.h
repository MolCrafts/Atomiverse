/// @file tests/cpu/potentials/periodic_image_helpers.h
/// @brief Explicit-image geometries shared by the image-handling tests of
///        `cpu::PairLJCut` (test_pair_lj_cut.cpp) and `cpu::EAM`
///        (test_eam.cpp).
///
/// Two set-ups:
///
/// - **Resolved skin images.** One centre and nine partners in a pair list
///   whose x images are already resolved; only the first partner is within
///   the cutoff. Nine partners exercise SIMD batches and the scalar tail on
///   NEON/AVX. Every far row would fold from 4.0 to 3.6 if a kernel ignored
///   the source list's already-resolved x images.
/// - **Triclinic two-atom cell.** Every periodic image of a two-atom triclinic
///   cell within the cutoff, enumerated explicitly; the style must match the
///   explicit sum of energy, force and virial on a half list built directly
///   and on one derived from the full list.
#pragma once

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/cell_list.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"

namespace atv_test::potentials
{

// ── Resolved skin images ──────────────────────────────────────────────────

inline constexpr int kSkinCount = 10;
inline constexpr double kSkinR = 3.6, kSkinCutoff = 3.77118;

/// @brief Centre at x = 0.2, one partner at 3.8 (r = 3.6), eight at -3.8
///        (r = 4.0, beyond the cutoff unless folded into 3.6).
inline ATV::cpu::Frame skin_image_frame()
{
    using namespace ATV;
    cpu::Frame frame(kSkinCount);
    frame.box = cpu::Box::orthorhombic(7.6, 20.0, 20.0);
    frame.span(kAtom_x)[0] = 0.2;
    frame.span(kAtom_x)[1] = 3.8;
    for (int i = 2; i < kSkinCount; ++i)
        frame.span(kAtom_x)[i] = -3.8;
    return frame;
}

/// @brief Row 0 lists every other row once; the rows are already resolved.
inline ATV::cpu::md::PairList skin_image_pairs()
{
    ATV::cpu::md::PairList pairs;
    pairs.inum = 1;
    pairs.n_rows = kSkinCount;
    pairs.ilist = {0};
    pairs.numneigh.assign(kSkinCount, 0);
    pairs.numneigh[0] = kSkinCount - 1;
    pairs.firstneigh.assign(kSkinCount, kSkinCount - 1);
    pairs.firstneigh[0] = 0;
    for (int i = 1; i < kSkinCount; ++i)
        pairs.neighbors.push_back(i);
    pairs.total_pairs = kSkinCount - 1;
    return pairs;
}

// ── Triclinic two-atom cell ───────────────────────────────────────────────

/// @brief Two atoms in a sheared triclinic cell, tags 1 and 2.
inline ATV::cpu::Frame triclinic_pair_cell()
{
    using namespace ATV;
    cpu::Frame source(2);
    Mat3 cell = Mat3::diagonal(3.2, 3.4, 3.6);
    cell(0, 1) = 0.7;
    cell(1, 2) = 0.4;
    cell(2, 0) = 0.1;
    source.box = cpu::Box(cell);
    const Vec3 fractions[] = {{0.11, 0.23, 0.3}, {0.5, 0.61, 0.67}};
    for (int i = 0; i < 2; ++i)
    {
        const Vec3 position = source.box.to_cartesian(fractions[i]);
        source.span(kAtom_x)[i] = position[0];
        source.span(kAtom_y)[i] = position[1];
        source.span(kAtom_z)[i] = position[2];
        source.span(kAtom_tag)[i] = i + 1;
    }
    return source;
}

struct PeriodicImage
{
    int i, j;
    ATV::Vec3 delta;
    double r;
};

/// @brief Every (i, j, image) separation of `source` shorter than `cutoff`,
///        both orders, self-images included, the zero self-separation not.
inline std::vector<PeriodicImage> periodic_images(const ATV::cpu::Frame& source, double cutoff)
{
    using namespace ATV;
    Vec3 positions[2];
    for (int i = 0; i < 2; ++i)
        positions[i] = Vec3{source.span(kAtom_x)[i], source.span(kAtom_y)[i], source.span(kAtom_z)[i]};
    std::vector<PeriodicImage> images;
    for (int i = 0; i < 2; ++i)
    {
        for (int j = 0; j < 2; ++j)
        {
            for (int nx = -2; nx <= 2; ++nx)
            {
                for (int ny = -2; ny <= 2; ++ny)
                {
                    for (int nz = -2; nz <= 2; ++nz)
                    {
                        if (i == j && nx == 0 && ny == 0 && nz == 0)
                            continue;
                        const Vec3 delta =
                            positions[i] - positions[j] -
                            source.box.to_cartesian(
                                Vec3{static_cast<double>(nx), static_cast<double>(ny), static_cast<double>(nz)});
                        const double r = delta.norm();
                        if (r >= cutoff)
                            continue;
                        images.push_back({i, j, delta, r});
                    }
                }
            }
        }
    }
    return images;
}

struct ExpectedEnergyForceVirial
{
    double energy = 0.0;
    ATV::Vec3 force[2];
    double stress[6]{};
};

/// @brief Add one image's pair energy and force scalar (−U'/r) to the
///        explicit sum; every image appears in both orders, so each adds
///        half.
inline void add_image(ExpectedEnergyForceVirial& expected, const PeriodicImage& image, double energy, double scalar)
{
    const ATV::Vec3 force = image.delta * scalar;
    expected.energy += 0.5 * energy;
    expected.force[image.i] = expected.force[image.i] + force;
    const double dx = image.delta[0];
    const double dy = image.delta[1];
    const double dz = image.delta[2];
    const double tensor[] = {dx * force[0], dy * force[1], dz * force[2], dx * force[1], dx * force[2], dy * force[2]};
    for (int k = 0; k < 6; ++k)
        expected.stress[k] += 0.5 * tensor[k];
}

/// @brief The style `make()` builds, run on a cell-list half list of
///        `source` (built directly, and derived from the full list), matches
///        `expected` in energy, forces and virial.
template <class Make>
void expect_cell_list_half_matches_explicit_images(const ATV::cpu::Frame& source, double cutoff, Make make,
                                                   const ExpectedEnergyForceVirial& expected)
{
    using namespace ATV;
    for (bool derive : {false, true})
    {
        SCOPED_TRACE(derive ? "derived half" : "direct half");
        auto frame = source;
        ATV::test::PeriodicNeighborFixture fixture(frame, cutoff + 0.2);
        auto& context = fixture.context;
        cpu::md::CellList cells(cutoff, 0.2);
        cells.init_extended(frame, cutoff + 0.2, context.md.dd, frame.capacity());
        cells.build(frame);
        cpu::md::PairList half;
        if (derive)
        {
            const auto full = cells.build_full(frame);
            cells.derive_half(frame, frame.n_total(), full, half, frame.nlocal());
        }
        else
        {
            half = cells.build_half(frame);
        }
        context.md.pair_list = &half;
        auto potential = make();
        potential.build({context, frame});
        potential.launch({context, frame, 0, 0, true, true});
        context.md.comm->reverse_comm({context, frame, 0, 0});
        potential.destroy({context, frame});
        EXPECT_NEAR(frame.meta.get(kEnergy), expected.energy, 1e-10);
        for (int i = 0; i < 2; ++i)
        {
            EXPECT_NEAR(frame.span(kAtom_fx)[i], expected.force[i][0], 1e-10);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], expected.force[i][1], 1e-10);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], expected.force[i][2], 1e-10);
        }
        for (int k = 0; k < 6; ++k)
            EXPECT_NEAR(frame.meta.get(kStress)[k], expected.stress[k], 1e-10);
    }
}

} // namespace atv_test::potentials
