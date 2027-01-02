/// @file tests/cuda/potentials/test_pair_lj_cut.cu
/// @brief Unit tests of `cuda::PairLJCut` (cuda/potentials/pair_lj_cut.cuh):
///        the single-type and typed (LAMMPS init_one per-pair cutoff) energy,
///        force and virial of a dimer against closed forms, the r⁻⁴
///        attraction, `set_special_bonds` exclusions and weights (LAMMPS
///        1-2 / 1-3 / 1-4 CSR from the bond graph), `set_type_coeff`, the tail
///        correction, and the pair energy term against the same-settings CPU
///        style. The analytic references live in `core/typed_lj_cases.h`.
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "core/typed_lj_cases.h"
#include "cuda/potentials/pair_energy_term_helpers.h"
#include "cuda/potentials/typed_lj_helpers.h"

using namespace ATV;
using namespace typed_lj_cases;
using namespace atv_test::potentials;

namespace
{

/// Build a 4-atom collinear chain frame, sigma-spaced (so LJ generates
/// well-defined non-zero energy when exclusions are off). Bonds: 0-1,
/// 1-2, 2-3; angles: 0-1-2, 1-2-3; dihedral: 0-1-2-3.
cpu::Frame make_chain4()
{
    cpu::Frame frame(4);
    {
        auto x = frame.span(kAtom_x);
        auto y = frame.span(kAtom_y);
        auto z = frame.span(kAtom_z);
        auto vx = frame.span(kAtom_vx);
        auto vy = frame.span(kAtom_vy);
        auto vz = frame.span(kAtom_vz);
        auto fx = frame.span(kAtom_fx);
        auto fy = frame.span(kAtom_fy);
        auto fz = frame.span(kAtom_fz);
        auto mass = frame.span(kAtom_mass);
        auto type = frame.span(kAtom_type);
        auto tag = frame.span(kAtom_tag);
        for (int i = 0; i < 4; ++i)
        {
            x[i] = static_cast<double>(i) * 1.0;
            y[i] = 0.0;
            z[i] = 0.0;
            vx[i] = vy[i] = vz[i] = 0.0;
            fx[i] = fy[i] = fz[i] = 0.0;
            mass[i] = 1.0;
            type[i] = 0;
            tag[i] = i;
        }
    }
    frame.box = cpu::Box::cubic(20.0);
    // Per-atom topology + 1-2/1-3/1-4 special-neighbor exclusion list.
    // build_special_list() does the BFS over the per-atom bond graph that
    // populates nspecial/special — the source of the LJ exclusion CSR.
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    frame.add_bond(0, 1, 0); // bonds 0-1, 1-2, 2-3
    frame.add_bond(1, 2, 0);
    frame.add_bond(2, 3, 0);
    frame.add_angle(0, 1, 2, 0); // angles 0-1-2, 1-2-3
    frame.add_angle(1, 2, 3, 0);
    frame.add_dihedral(0, 1, 2, 3, 0); // dihedral 0-1-2-3
    frame.build_special_list();
    return frame;
}

/// Square 4-bead chain with no dihedral. Bonds 0-1, 1-2, 2-3 are each
/// length 1. Atom 0 and atom 3 are also 1 apart, but that contact is a
/// bond-graph 1-4 (path 0-1-2-3), not a bond, angle endpoint, or dihedral.
cpu::Frame make_folded_chain4()
{
    cpu::Frame frame(4);
    {
        auto x = frame.span(kAtom_x);
        auto y = frame.span(kAtom_y);
        auto z = frame.span(kAtom_z);
        auto vx = frame.span(kAtom_vx);
        auto vy = frame.span(kAtom_vy);
        auto vz = frame.span(kAtom_vz);
        auto fx = frame.span(kAtom_fx);
        auto fy = frame.span(kAtom_fy);
        auto fz = frame.span(kAtom_fz);
        auto mass = frame.span(kAtom_mass);
        auto type = frame.span(kAtom_type);
        auto tag = frame.span(kAtom_tag);
        const double xy[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int i = 0; i < 4; ++i)
        {
            x[i] = xy[i][0];
            y[i] = xy[i][1];
            z[i] = 0.0;
            vx[i] = vy[i] = vz[i] = 0.0;
            fx[i] = fy[i] = fz[i] = 0.0;
            mass[i] = 1.0;
            type[i] = 0;
            tag[i] = i;
        }
    }
    frame.box = cpu::Box::cubic(20.0);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    frame.add_bond(0, 1, 0);
    frame.add_bond(1, 2, 0);
    frame.add_bond(2, 3, 0);
    frame.add_angle(0, 1, 2, 0);
    frame.add_angle(1, 2, 3, 0);
    frame.build_special_list();
    return frame;
}

/// Two Ar-like LJ atoms: r = 2^(1/6) σ ⇒ attractive well minimum for unshifted LJ.
/// With epsilon=1, sigma=1: E_pair = -1 at r_min (before shift).
/// PairLJCut applies energy shift so U(rc)=0; with rc large enough shift ≈ 0.
double lj_pair_shifted(double r, double eps, double sig, double rc)
{
    auto ulj = [&](double rr) {
        double sr = sig / rr;
        double sr6 = sr * sr * sr * sr * sr * sr;
        double sr12 = sr6 * sr6;
        return 4.0 * eps * (sr12 - sr6);
    };
    return ulj(r) - ulj(rc);
}

} // namespace

// ── Construction, cutoffs and the pair energy ──────────────────────────────

TEST(PairLJCut, PairCutoffReportsLargestPairCutoff)
{
    cuda::PairLJCut pair{diagonal_rows(), kCutoff};
    EXPECT_NEAR(pair.pair_cutoff(), kCut1, kTypedTol);
    pair.set_r4_attraction({{0, 1, kS, kSigR4, 12.0}});
    EXPECT_NEAR(pair.pair_cutoff(), 12.0, kTypedTol);
}

// A per-type table needs the force-field type column; a Frame that left it
// out (species only) is refused with the how-to, never read as zeros. The
// device frame then has no type array at all.
TEST(PairLJCut, BuildRejectsTypedTableWithoutTypeColumn)
{
    cpu::Frame f = dimer(0, 1, 7.0);
    f.block("atoms").erase(kAtom_type.key);
    try
    {
        (void)lj_cut(f, {diagonal_rows(), kCutoff});
        FAIL() << "cuda::PairLJCut ran a per-type table without types";
    }
    catch (const std::exception& e)
    {
        EXPECT_NE(std::string(e.what()).find("type_id"), std::string::npos) << e.what();
    }
}

TEST(PairLJCut, LaunchMatchesShiftedLJAtWellMinimum)
{
    const double eps = 1.0;
    const double sig = 1.0;
    const double rc = 3.0;
    // r_min for LJ 12-6
    const double r = std::pow(2.0, 1.0 / 6.0);
    const double e_ref = lj_pair_shifted(r, eps, sig, rc);

    cpu::Frame frame(2);
    frame.span(kAtom_x)[0] = 0.0;
    frame.span(kAtom_y)[0] = 0.0;
    frame.span(kAtom_z)[0] = 0.0;
    frame.span(kAtom_x)[1] = r;
    frame.span(kAtom_y)[1] = 0.0;
    frame.span(kAtom_z)[1] = 0.0;
    frame.span(kAtom_mass)[0] = 1.0;
    frame.span(kAtom_mass)[1] = 1.0;
    frame.span(kAtom_type)[0] = 0;
    frame.span(kAtom_type)[1] = 0;
    frame.box = cpu::Box::cubic(20.0);

    cuda::md::MD sim;
    // dt = 0: one frozen step is a force/energy pass. `MD` requires an
    // Integrator, so the pass declares the one that does nothing rather
    // than leaving the slot empty.
    sim.set_integrator(cuda::md::VelocityVerlet{0.0});
    sim.set_neighbor(cuda::NeighborList{rc, 0.5});
    sim.set_evaluator(cuda::PairLJCut{eps, sig, rc});
    sim.build();
    sim.run(frame, 1);

    auto e = static_cast<double>(frame.meta.get(kEnergy));
    ASSERT_TRUE(std::isfinite(e));
    // float work path + FULL 0.5 energy; tol loose for single+double mix
    EXPECT_NEAR(e, e_ref, 1e-3) << "e=" << e << " e_ref=" << e_ref;
}

TEST(PairLJCut, LaunchSkipsZeroDepthBeforeInversePowersOverflow)
{
    constexpr double r = 1e-7;
    auto f = dimer(0, 0, r);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_x)[1] = r;
    expect_pair(lj_cut(f, {0, 1, kCutoff}), 0, 0, r);
    expect_pair(lj_cut(f, {{{0, 0, 0, 1}}, kCutoff}), 0, 0, r);
}

TEST(PairLJCut, LaunchMatchesMixedPairInsideMixedCutoff)
{
    const double r = 7.0;
    expect_pair(lj_cut(dimer(0, 1, r), {diagonal_rows(), kCutoff}), lj_shifted(kEps01, kSig01, kCut01, r),
                lj_force(kEps01, kSig01, kCut01, r), r);
}

TEST(PairLJCut, LaunchDropsMixedPairBeyondMixedCutoff)
{
    expect_pair(lj_cut(dimer(0, 1, 8.5), {diagonal_rows(), kCutoff}), 0.0, 0.0, 8.5);
}

TEST(PairLJCut, LaunchUsesDiagonalCutoffBeyondGlobalCutoff)
{
    const double r = 9.5;
    expect_pair(lj_cut(dimer(1, 1, r), {diagonal_rows(), kCutoff}), lj_shifted(kEps1, kSig1, kCut1, r),
                lj_force(kEps1, kSig1, kCut1, r), r);
}

TEST(PairLJCut, ConstructorCrossRowOverridesMixedPair)
{
    auto rows = diagonal_rows();
    rows.push_back({0, 1, 0.3, 3.2, 7.5});
    const double r = 7.2;
    expect_pair(lj_cut(dimer(0, 1, r), {rows, kCutoff}), lj_shifted(0.3, 3.2, 7.5, r), lj_force(0.3, 3.2, 7.5, r), r);
}

TEST(PairLJCut, SetEnergyShiftOffMatchesCpuForTilesAndExceptions)
{
    for (bool typed : {false, true})
    {
        SCOPED_TRACE(typed);
        auto unshifted = [typed]<class Pair> {
            auto pair = typed ? Pair{lj_rows(), kCut} : Pair{0.012, 2.9, kCut};
            auto scaled = std::move(pair);
            scaled.set_energy_shift(false);
            scaled.set_special_bonds(0.5, 1, 1);
            return scaled;
        };
        auto frame = lattice_frame();
        frame.add_bond(0, 1, 0);
        frame.build_special_list();
        const auto ref = run_cpu(frame, unshifted.operator()<cpu::PairLJCut>());
        const auto got = run_cuda(frame, unshifted.operator()<cuda::PairLJCut>());
        expect_only_term(got, ref, kEnergyPair, kParity);
    }
}

TEST(PairLJCut, LaunchReportsEnergyInPairTermLikeCpu)
{
    const cpu::Frame c = run_cpu(lattice_frame(), cpu::PairLJCut(0.012, 2.9, kCut));
    const cpu::Frame g = run_cuda(lattice_frame(), cuda::PairLJCut(0.012, 2.9, kCut));
    expect_only_term(g, c, kEnergyPair, kParity);
}

// ── set_r4_attraction ──────────────────────────────────────────────────────

TEST(PairLJCut, SetR4AttractionAddsToLJ)
{
    const double r = 5.0;
    auto with_r4 = cuda::PairLJCut{diagonal_rows(), kCutoff};
    with_r4.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
    expect_pair(lj_cut(dimer(0, 1, r), std::move(with_r4)),
                lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r),
                lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r), r);
}

TEST(PairLJCut, SetR4AttractionKeepsBuiltRangeAcrossRuns)
{
    constexpr double r = 10, rc = 12;
    auto frame = dimer(0, 0, r);
    cuda::PairLJCut pair{{{0, 0, 0, 1}}, kCutoff};
    pair.set_r4_attraction({{0, 0, 1, 6, rc}});
    cuda::md::MD sim;
    sim.set_neighbor(cuda::NeighborList{rc});
    sim.set_integrator(cuda::md::VelocityVerlet{0.0});
    sim.set_evaluator_ref(pair);
    sim.build();
    sim.run(frame, 0);

    pair.set_r4_attraction({});
    EXPECT_DOUBLE_EQ(pair.pair_cutoff(), kCutoff);
    sim.run(frame, 1);
    const double energy = r4(1, 6, rc, r);
    const double force = r4_force(1, 6, rc, r);
    EXPECT_NEAR(frame.meta.get(kEnergy), energy, pair_tolerance(energy));
    EXPECT_NEAR(frame.span(kAtom_fx)[1], force, pair_tolerance(force));
}

TEST(PairLJCut, SetR4AttractionIsContinuousAtR4Cutoff)
{
    auto make = [] {
        auto with_r4 = cuda::PairLJCut{{{0, 0, 0.0, 1.0}, {1, 1, 0.0, 1.0}}, kCutoff};
        with_r4.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
        return with_r4;
    };
    const double r = 4.0;
    expect_pair(lj_cut(dimer(0, 1, r), make()), r4(kS, kSigR4, kCutR4, r), r4_force(kS, kSigR4, kCutR4, r), r);
    const TypedResult in = lj_cut(dimer(0, 1, kCutR4 - 1e-4), make());
    EXPECT_LT(std::fabs(in.energy), 1e-9);
    EXPECT_LT(std::fabs(in.fx1), 1e-6);
    expect_pair(lj_cut(dimer(0, 1, kCutR4 + 1e-3), make()), 0.0, 0.0, kCutR4 + 1e-3);
}

TEST(PairLJCut, SetR4AttractionRejectsSingleTypeStyle)
{
    EXPECT_THROW(cuda::PairLJCut(1.0, 1.0, 3.0).set_r4_attraction({}), std::logic_error);
}

// ── set_special_bonds ──────────────────────────────────────────────────────

TEST(PairLJCut, SetSpecialBondsAcceptsBinaryAndFractionalScales)
{
    EXPECT_NO_THROW(cuda::PairLJCut(1.0, 1.0, 3.0).set_special_bonds(1.0, 1.0, 1.0));
    EXPECT_NO_THROW(cuda::PairLJCut(1.0, 1.0, 3.0).set_special_bonds(0.0, 0.0, 0.0));
    EXPECT_NO_THROW(cuda::PairLJCut(1.0, 1.0, 3.0).set_special_bonds(1.0, 0.0, 0.0));
    EXPECT_NO_THROW(cuda::PairLJCut(1.0, 1.0, 3.0).set_special_bonds(0.0, 1.0, 0.0));
    EXPECT_NO_THROW(cuda::PairLJCut(1.0, 1.0, 3.0).set_special_bonds(0.5, 0.5, 0.5));
    EXPECT_NO_THROW(cuda::PairLJCut(1.0, 1.0, 3.0).set_special_bonds(0.0, 0.0, 0.5));
}

TEST(PairLJCut, SetSpecialBondsRejectsNonFiniteScale)
{
    EXPECT_THROW(cuda::PairLJCut(1.0, 1.0, 3.0).set_special_bonds(0.0, 0.0, NAN), std::invalid_argument);
}

// Re-enabled after the LJ kernel got an `(i >= 0 && j >= 0)` ghost-pair
// guard. The cluster-based neighbor list export pads each cluster to
// kClusterSize atoms, and the padded slots leak into the flat PairList
// with j = -1 and garbage `dx/dy/dz` that can coincidentally give a
// finite pdist (here r = 1.0 for atom 1's padding slot). Those ghost
// pairs bypass the exclusion CSR mask (-1 is in no partner list) and
// erroneously contributed ~-0.40 eV to the total LJ energy. The new
// guard rejects pairs with negative atom indices outright; valid pairs
// still flow through the tile test `0 < r^2 < cutoff^2`.
//
// Straight chain: every pair (0-1, 0-2, 0-3, 1-2, 1-3, 2-3) is either 1-2
// (bonds), 1-3 (angle endpoints) or 1-4 (dihedral endpoints). Folded chain
// without a dihedral: the 0-3 contact is a 1-4 of the bond graph only.
// With (0,0,0) the LJ kernel must skip every pair → energy_pair == 0.
TEST(PairLJCut, SetSpecialBondsZeroScalesExcludeEveryChainPair)
{
    for (const bool folded : {false, true})
    {
        auto frame = folded ? make_folded_chain4() : make_chain4();
        const double cutoff = 3.0;
        // Use cuda::md::MD instead of cuda::Evaluate so we run through the
        // canonical force-phase wiring the MSU PE benchmark uses.
        cuda::md::MD sim;
        sim.set_neighbor(cuda::NeighborList{cutoff});
        auto scaled = cuda::PairLJCut{1.0, 1.0, cutoff};
        scaled.set_special_bonds(0.0, 0.0, 0.0);
        sim.set_evaluator(std::move(scaled));
        sim.set_integrator(cuda::md::VelocityVerlet{0.001});
        sim.build();
        sim.run(frame, 1);
        EXPECT_NEAR(static_cast<double>(frame.meta.get(kEnergy)), 0.0, 1e-9)
            << (folded ? "folded chain" : "straight chain");
    }
}

TEST(PairLJCut, SetSpecialBondsKeepsOnlyBondPairsAtOneZeroZero)
{
    auto frame = make_chain4();
    const double cutoff = 3.0;
    cuda::md::MD sim;
    sim.set_neighbor(cuda::NeighborList{cutoff});
    auto scaled = cuda::PairLJCut{1.0, 1.0, cutoff};
    scaled.set_special_bonds(1.0, 0.0, 0.0);
    sim.set_evaluator(std::move(scaled));
    sim.set_integrator(cuda::md::VelocityVerlet{0.001});
    sim.build();
    // Zero steps: the initial force pass reports the energy of this
    // geometry. One step would move the strained bonds (|F| = 24 eV/A) and
    // shift the energy by ~6e-6 eV.
    sim.run(frame, 0);
    // Three bonds at r = 1. 1-3 (r = 2) and 1-4 (r = 3) are scale 0.
    auto lj = [](double r) {
        const double sr6 = std::pow(1.0 / r, 6.0);
        return 4.0 * (sr6 * sr6 - sr6);
    };
    const double expected = 3.0 * (lj(1.0) - lj(cutoff));
    EXPECT_NEAR(static_cast<double>(frame.meta.get(kEnergy)), expected, 1e-8);
}

// PEGM: bonds + angles, no dihedrals. The 0–3 contact is inside the cutoff
// and is a 1-4 only because build_special_list walked the bond graph.
// Baking exclusions from dihedral endpoints leaves this pair at full LJ.
TEST(PairLJCut, SetSpecialBondsDropsBondGraphOneFourWithoutDihedral)
{
    auto frame = make_folded_chain4();
    const double cutoff = 3.0;
    cuda::md::MD sim;
    sim.set_neighbor(cuda::NeighborList{cutoff});
    auto scaled = cuda::PairLJCut{1.0, 1.0, cutoff};
    scaled.set_special_bonds(1.0, 0.0, 0.0);
    sim.set_evaluator(std::move(scaled));
    sim.set_integrator(cuda::md::VelocityVerlet{0.001});
    sim.build();
    sim.run(frame, 0); // energy of this geometry, as above
    // Three bonds at r = 1. The 1-4 (atom 0, atom 3) is also at r = 1 and
    // must not contribute. 1-3 pairs sit at r = sqrt(2) and are scale 0.
    auto lj = [](double r) {
        const double sr6 = std::pow(1.0 / r, 6.0);
        return 4.0 * (sr6 * sr6 - sr6);
    };
    const double expected = 3.0 * (lj(1.0) - lj(cutoff));
    EXPECT_NEAR(static_cast<double>(frame.meta.get(kEnergy)), expected, 1e-8);
}

// Amber (0, 0, 0.5) on the folded chain: bonds and 1-3 pairs drop, the
// bond-graph 1-4 contact (atoms 0 and 3, r = 1) counts at half weight
// through the exception pass.
TEST(PairLJCut, SetSpecialBondsWeightsBondGraphOneFourByFractionalScale)
{
    auto frame = make_folded_chain4();
    const double cutoff = 3.0;
    cuda::md::MD sim;
    sim.set_neighbor(cuda::NeighborList{cutoff});
    auto scaled = cuda::PairLJCut{1.0, 1.0, cutoff};
    scaled.set_special_bonds(0.0, 0.0, 0.5);
    sim.set_evaluator(std::move(scaled));
    sim.set_integrator(cuda::md::VelocityVerlet{0.001});
    sim.build();
    sim.run(frame, 0); // energy of this geometry
    auto lj = [](double r) {
        const double sr6 = std::pow(1.0 / r, 6.0);
        return 4.0 * (sr6 * sr6 - sr6);
    };
    const double expected = 0.5 * (lj(1.0) - lj(cutoff));
    EXPECT_NEAR(static_cast<double>(frame.meta.get(kEnergy)), expected, 1e-8);
}

TEST(PairLJCut, SetSpecialBondsScalesLJAndR4ByBinaryWeight)
{
    const double r = 5.0;
    auto make = [] {
        auto with_r4 = cuda::PairLJCut{diagonal_rows(), kCutoff};
        with_r4.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
        return with_r4;
    };
    auto scaled = make();
    scaled.set_special_bonds(1.0, 1.0, 1.0);
    expect_pair(lj_cut(dimer(0, 1, r, true), std::move(scaled)),
                lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r),
                lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r), r);
    auto scaled2 = make();
    scaled2.set_special_bonds(0.0, 1.0, 1.0);
    expect_pair(lj_cut(dimer(0, 1, r, true), std::move(scaled2)), 0.0, 0.0, r);
}

TEST(PairLJCut, SetSpecialBondsScalesLJAndR4ByFractionalWeight)
{
    const double r = 5.0;
    auto scaled = cuda::PairLJCut{diagonal_rows(), kCutoff};
    scaled.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
    scaled.set_special_bonds(0.5, 1.0, 1.0);
    expect_pair(lj_cut(dimer(0, 1, r, true), std::move(scaled)),
                0.5 * (lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r)),
                0.5 * (lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r)), r);
}

TEST(PairLJCut, SetSpecialBondsFractionalPairBeyondCutoffIsZero)
{
    auto scaled = cuda::PairLJCut{diagonal_rows(), kCutoff};
    scaled.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
    scaled.set_special_bonds(0.5, 1.0, 1.0);
    expect_pair(lj_cut(dimer(0, 1, 8.5, true), std::move(scaled)), 0.0, 0.0, 8.5);
}

TEST(PairLJCut, SetSpecialBondsWeightsOneThreePairOnChain)
{
    // 0-1-2 bonded: 1-2 pairs dropped, the 1-3 pair (r = 9) at weight 0.5.
    const double r = 9.0;
    auto scaled = cuda::PairLJCut{diagonal_rows(), kCutoff};
    scaled.set_special_bonds(0.0, 0.5, 1.0);
    const TypedFull got = evaluate_full(line({1, 1, 1}, {10.0, 14.5, 19.0}, true), std::move(scaled));
    const double f = 0.5 * lj_force(kEps1, kSig1, kCut1, r);
    const double energy = 0.5 * lj_shifted(kEps1, kSig1, kCut1, r);
    EXPECT_NEAR(got.energy, energy, pair_tolerance(energy));
    EXPECT_NEAR(got.fx[0], -f, pair_tolerance(f));
    EXPECT_NEAR(got.fx[1], 0.0, kTypedTol);
    EXPECT_NEAR(got.fx[2], f, pair_tolerance(f));
    EXPECT_NEAR(got.w[0], r * f, pair_tolerance(r * f));
}

TEST(PairLJCut, SetSpecialBondsScalesSingleTypeByFractionalWeight)
{
    const double r = 4.0;
    auto scaled = cuda::PairLJCut{kEps0, kSig0, kCut0};
    scaled.set_special_bonds(0.5, 1.0, 1.0);
    expect_pair(lj_cut(dimer(0, 0, r, true), std::move(scaled)), 0.5 * lj_shifted(kEps0, kSig0, kCut0, r),
                0.5 * lj_force(kEps0, kSig0, kCut0, r), r);
}

// ── set_type_coeff ─────────────────────────────────────────────────────────

TEST(PairLJCut, SetTypeCoeffOverridesRowAndExtendsCutoff)
{
    const double r = 7.2;
    cuda::PairLJCut pair{diagonal_rows(), kCutoff};
    pair.set_type_coeff({0, 1, 0.3, 3.2, 7.5});
    expect_pair(lj_cut(dimer(0, 1, r), std::move(pair)), lj_shifted(0.3, 3.2, 7.5, r), lj_force(0.3, 3.2, 7.5, r), r);
    cuda::PairLJCut wide{diagonal_rows(), kCutoff};
    wide.set_type_coeff({2, 2, 0.01, 3.0, 12.0});
    EXPECT_NEAR(wide.pair_cutoff(), 12.0, kTypedTol);
}

TEST(PairLJCut, SetTypeCoeffRejectsSingleTypeStyle)
{
    EXPECT_THROW(cuda::PairLJCut(1.0, 1.0, 3.0).set_type_coeff({0, 0, 1, 1}), std::logic_error);
}

// ── set_tail_correction ────────────────────────────────────────────────────

TEST(PairLJCut, SetTailCorrectionAddsTypedTailBeyondEachPairCutoff)
{
    const double v = 40.0 * 40.0 * 40.0;
    auto with_tail = cuda::PairLJCut{diagonal_rows(), kCutoff};
    with_tail.set_tail_correction(true);
    expect_tail(evaluate_full(far_triplet(), std::move(with_tail)), triplet_tail_energy() / v,
                triplet_tail_virial() / v);
    // Off by default: nothing acts.
    expect_tail(evaluate_full(far_triplet(), cuda::PairLJCut{diagonal_rows(), kCutoff}), 0.0, 0.0);
}

TEST(PairLJCut, SetTailCorrectionCountsEveryAtomForSingleType)
{
    const double edge = 45.0;
    const double v = edge * edge * edge;
    auto with_tail = cuda::PairLJCut{kEps0, kSig0, kCut0};
    with_tail.set_tail_correction(true);
    expect_tail(evaluate_full(far_triplet(edge), std::move(with_tail)), lj_tail_energy(kEps0, kSig0, kCut0, 3, 3) / v,
                lj_tail_virial(kEps0, kSig0, kCut0, 3, 3) / v);
}

// Typed table + LAMMPS tail correction: the tail is pair energy.
TEST(PairLJCut, SetTailCorrectionReportsTailInPairTermLikeCpu)
{
    auto with_tail = cpu::PairLJCut(lj_rows(), kCut);
    with_tail.set_tail_correction(true);
    const cpu::Frame c = run_cpu(lattice_frame(), std::move(with_tail));
    auto with_tail2 = cuda::PairLJCut(lj_rows(), kCut);
    with_tail2.set_tail_correction(true);
    const cpu::Frame g = run_cuda(lattice_frame(), std::move(with_tail2));
    expect_only_term(g, c, kEnergyPair, kParity);
}
