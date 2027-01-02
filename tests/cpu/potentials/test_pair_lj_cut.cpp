/// @file tests/cpu/potentials/test_pair_lj_cut.cpp
/// @brief Unit tests of `cpu::PairLJCut` (cpu/potentials/pair_lj_cut.h).
///
/// Per-type coefficients (Lorentz-Berthelot mixing): until they landed,
/// PairLJCut carried ONE epsilon/sigma for every atom in the system. That is
/// fine for argon and useless for anything with two elements — in TIP3P the LJ
/// site sits on oxygen only, so a single-sigma run forces the hydrogens to wear
/// the oxygen's sigma and a liquid-density water box self-destructs.
///
/// Typed per-pair cutoffs, the r⁻⁴ attraction and the tail correction share
/// their checks with `cpu::PairLJCutCoulLong` (`typed_lj_helpers.h`). The
/// virial, request, special-bonds, determinism and explicit-image checks are
/// shared with the other styles through the helpers of this directory.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#include "core/typed_lj_cases.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/neighbor/periodic_neighbor_fixture.h"
#include "cpu/potentials/alkane_chain_helpers.h"
#include "cpu/potentials/force_determinism_helpers.h"
#include "cpu/potentials/pair_virial_helpers.h"
#include "cpu/potentials/periodic_image_helpers.h"
#include "cpu/potentials/special_bonds_helpers.h"
#include "cpu/potentials/typed_lj_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

namespace
{

constexpr double kEnergyTolerance = 1.0e-12;

/// Two atoms of the given types at separation r, no tags, no topology.
cpu::Frame plain_dimer(int ta, int tb, double r)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 10.0;
    f.span(kAtom_y)[0] = 10.0;
    f.span(kAtom_z)[0] = 10.0;
    f.span(kAtom_x)[1] = 10.0 + r;
    f.span(kAtom_y)[1] = 10.0;
    f.span(kAtom_z)[1] = 10.0;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_type)[0] = ta;
    f.span(kAtom_type)[1] = tb;
    f.box = cpu::Box::cubic(40.0);
    return f;
}

/// Energy of one Evaluate pass with a neighbor list of the given cutoff.
double energy_of(cpu::Frame& f, cpu::PairLJCut pair, double cutoff)
{
    cpu::Evaluate eval;
    eval.set_neighbor(cpu::NeighborList<>{cutoff, 0.3, 1, 0, true});
    eval.set_evaluator(std::move(pair));
    eval.enable_profiling(ATV::ProfileLevel::off);
    eval.build();
    eval.run(f);
    return f.meta.get(kEnergy);
}

/// Shifted LJ, computed by hand.
double lj_ref(double eps, double sigma, double r, double rc)
{
    if (r >= rc)
        return 0.0;
    const double s6 = std::pow(sigma / r, 6.0);
    const double s6c = std::pow(sigma / rc, 6.0);
    return 4.0 * eps * (s6 * s6 - s6) - 4.0 * eps * (s6c * s6c - s6c);
}

/// The typed style of `typed_lj_helpers.h` at the global cutoff.
cpu::PairLJCut typed_lj(std::vector<LJTypeCoeff> rows)
{
    return cpu::PairLJCut{std::move(rows), typed_lj_cases::kCutoff};
}

/// LJ-only energy of `frame` with the given special weights, through a
/// periodic neighbor list and the reverse communication.
double evaluate_lj_only(cpu::Frame& frame, double eps, double sig, double cutoff, double s12, double s13, double s14)
{
    test::PeriodicNeighborFixture fixture(frame, 1.3 * cutoff);
    auto& ctx = fixture.context;
    cpu::BuildContext bctx{ctx, frame};
    cpu::LaunchContext lctx{ctx, frame, 0, 0};

    cpu::NeighborList<> nlist(cutoff);
    nlist.build(bctx);
    nlist.launch(lctx);

    cpu::PairLJCut lj(eps, sig, cutoff);
    lj.set_special_bonds(s12, s13, s14);
    lj.build(bctx);

    const int n = frame.n_total();
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_fx)[i] = 0;
        frame.span(kAtom_fy)[i] = 0;
        frame.span(kAtom_fz)[i] = 0;
    }
    frame.meta.get(kEnergy) = 0;
    lj.launch(lctx);
    ctx.md.comm->reverse_comm(lctx);
    lj.destroy({ctx, frame});
    return frame.meta.get(kEnergy);
}

constexpr double kVirialEps = 0.0104; // [eV]
constexpr double kVirialSig = 3.4;    // [Å]

struct LJInteraction
{
    int i, j;
    double epsilon, sigma, weight = 1;
};

// Differentiate each power g(s) = A s^p in Cartesian coordinates, s = |x_i-x_j|^2.
// The diagonal Hessian block is 2g'I + 4g''xx^T. Both endpoints contribute
// to the trace whose derivative is taken for the last three components.
void expect_lj_curvature(cpu::PairLJCut lj, const std::vector<LJInteraction>& interactions, bool oversized = false,
                         double last_y = 1.25)
{
    auto f = pot_test::four_atom_chain();
    const double xyz[3][4] = {{0, 1.125, 0.375, 1.5}, {0, 0.25, 1, last_y}, {0, -0.125, 0.25, 0}};
    constexpr double u[3][4] = {{0.1, 0.8, -0.6, 0.3}, {-0.3, 0.9, 0.5, -0.8}, {0.7, -0.2, 0.5, -0.6}};
    for (int i = 0; i < 4; ++i)
    {
        f.span(kAtom_x)[i] = xyz[0][i];
        f.span(kAtom_y)[i] = xyz[1][i];
        f.span(kAtom_z)[i] = xyz[2][i];
        f.span(kAtom_type)[i] = (i == 1 || i == 2) ? 1 : 0;
    }
    auto pairs = atv_test::all_pairs_half(4);
    if (oversized)
        pairs.neighbors.resize(f.capacity() * cpu::md::kPairChunk + 1); // Force direct special lookup.
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    lj.build({ctx, f});
    lj.launch({ctx, f, 0, 0});
    double actual[7][4]{};
    cpu::CurvatureRows rows{4,         u[0],      u[1],      u[2],      actual[0], actual[1],
                            actual[2], actual[3], actual[4], actual[5], actual[6]};
    const auto before = lj.memory_bytes();
    lj.add_curvature({ctx, f, 0, 0}, rows);
    // Four touched rows, a padded accumulator row and a nonempty row partition.
    EXPECT_GT(lj.memory_bytes(), before + 5 * 8 * sizeof(double));
    lj.destroy({ctx, f});

    double expected[7][4]{};
    double force[3][4]{};
    for (const auto& [i, j, epsilon, sigma, weight] : interactions)
    {
        double x[3];
        double du[3];
        double s = 0;
        double dot = 0;
        for (int d = 0; d < 3; ++d)
        {
            x[d] = xyz[d][i] - xyz[d][j];
            du[d] = u[d][i] - u[d][j];
            s += x[d] * x[d];
            dot += x[d] * du[d];
        }
        for (int p : {-6, -3})
        {
            const double a = (p == -6 ? 4 : -4) * weight * epsilon * std::pow(sigma, -2 * p);
            const double first = a * p * std::pow(s, p - 1);
            const double second = a * p * (p - 1) * std::pow(s, p - 2);
            const double third = a * p * (p - 1) * (p - 2) * std::pow(s, p - 3);
            const double trace = 6 * first + 4 * s * second;
            expected[3][i] += trace;
            expected[3][j] += trace;
            for (int d = 0; d < 3; ++d)
            {
                const double h = 2 * first * du[d] + 4 * second * x[d] * dot;
                const double grad = 4 * (10 * second + 4 * s * third) * x[d];
                expected[d][i] += h;
                expected[d][j] -= h;
                expected[4 + d][i] += grad;
                expected[4 + d][j] -= grad;
                force[d][i] -= 2 * first * x[d];
                force[d][j] += 2 * first * x[d];
            }
        }
    }
    const auto close = [](double value, double reference) {
        EXPECT_NEAR(value, reference, std::max(1e-10, 1e-9 * std::abs(reference)));
    };
    for (int i = 0; i < 4; ++i)
    {
        SCOPED_TRACE(i);
        close(f.span(kAtom_fx)[i], force[0][i]);
        close(f.span(kAtom_fy)[i], force[1][i]);
        close(f.span(kAtom_fz)[i], force[2][i]);
        for (int k = 0; k < 7; ++k)
        {
            SCOPED_TRACE(k);
            close(actual[k][i], expected[k][i]);
        }
    }
}

} // namespace

TEST(PairLJCut, AddCurvatureUsesScalarCutoffWithEitherShift)
{
    for (bool shift : {false, true})
    {
        cpu::PairLJCut lj{0.8, 0.95, 1.5}; // Only 0-3 lies outside.
        lj.set_energy_shift(shift);
        lj.set_tail_correction(shift);
        expect_lj_curvature(
            std::move(lj),
            {{0, 1, 0.8, 0.95}, {0, 2, 0.8, 0.95}, {1, 2, 0.8, 0.95}, {1, 3, 0.8, 0.95}, {2, 3, 0.8, 0.95}});
    }
}

TEST(PairLJCut, AddCurvatureUsesMixedCoefficientsAndSpecialSlots)
{
    for (bool oversized : {false, true})
    {
        cpu::PairLJCut lj{{{0, 0, 0.5, 0.8, 2.2}, {1, 1, 2.0, 1.2, 1.2}}, 2.5};
        lj.set_special_bonds(0, 0.4, 0.7);
        expect_lj_curvature(std::move(lj), {{0, 2, 1, 1, 0.4}, {1, 3, 1, 1, 0.4}, {0, 3, 0.5, 0.8, 0.7}}, oversized);
    }
}

TEST(PairLJCut, AddCurvatureUsesGeometricMixAndWeightsWithoutExclusions)
{
    cpu::PairLJCut lj{{{0, 0, 0.5, 0.8, 2.2}, {1, 1, 2.0, 1.2, 1.2}}, 2.5, LJCutMix::geometric};
    lj.set_special_bonds(1, 0.5, 1);
    const double mixed = std::sqrt(0.8 * 1.2);
    expect_lj_curvature(std::move(lj), {{0, 1, 1, mixed},
                                        {0, 2, 1, mixed, 0.5},
                                        {0, 3, 0.5, 0.8},
                                        {1, 2, 2, 1.2},
                                        {1, 3, 1, mixed, 0.5},
                                        {2, 3, 1, mixed}});
}

TEST(PairLJCut, AddCurvatureUsesExplicitCrossCutoffAndMissingSites)
{
    // No diagonal for type 1. The cross cutoff removes 0-1 and 2-3.
    cpu::PairLJCut lj{{{0, 0, 0.5, 0.8, 2.2}, {0, 1, 0.7, 0.9, 1.125}}, 2.5};
    lj.set_energy_shift(false);
    expect_lj_curvature(std::move(lj), {{0, 2, 0.7, 0.9}, {1, 3, 0.7, 0.9}, {0, 3, 0.5, 0.8}});
}

TEST(PairLJCut, AddCurvatureOmitsPairExactlyAtCutoff)
{
    // The 0-3 displacement (1.5, 2, 0) has length exactly 2.5.
    expect_lj_curvature(cpu::PairLJCut{1, 1, 2.5},
                        {{0, 1, 1, 1}, {0, 2, 1, 1}, {1, 2, 1, 1}, {1, 3, 1, 1}, {2, 3, 1, 1}}, false, 2);
}

TEST(PairLJCut, AsCurvatureSourceRejectsR4Attraction)
{
    cpu::PairLJCut lj{{{1, 1, 1.0, 1.0}}, 2.5};
    ASSERT_NE(lj.as_curvature_source(), nullptr);
    lj.set_r4_attraction({{1, 1, 0.5, 1.0, 2.5}});
    EXPECT_THROW(lj.as_curvature_source(), std::runtime_error);
}

// ── Name and cutoff ─────────────────────────────────────────────────────

TEST(PairLJCut, NameIsLj)
{
    cpu::PairLJCut lj{0.1, 3.0, 8.0};
    EXPECT_EQ(lj.name(), "lj");
}

TEST(PairLJCut, PairCutoffReportsLargestPairCutoff)
{
    using namespace typed_lj_cases;
    cpu::PairLJCut single{0.1, 3.0, 8.0};
    EXPECT_DOUBLE_EQ(single.pair_cutoff(), 8.0);
    cpu::PairLJCut pair{diagonal_rows(), kCutoff};
    EXPECT_NEAR(static_cast<double>(pair.pair_cutoff()), kCut1, pot_test::kTypedTol);
    pair.set_r4_attraction({{0, 1, kS, kSigR4, 12.0}});
    EXPECT_NEAR(static_cast<double>(pair.pair_cutoff()), 12.0, pot_test::kTypedTol);
}

TEST(PairLJCut, AsNeighborConsumerReportsConstructorCutoff)
{
    // PairLJCut inherits cpu::PairPotential, which implements
    // NeighborConsumer by forwarding pair_cutoff() — the consumer view
    // must report exactly the cutoff passed at construction [Å].
    cpu::PairLJCut lj(0.0104, 3.4, /*cutoff=*/6.0);
    const cpu::NeighborConsumer* nc = lj.as_neighbor_consumer();
    ASSERT_NE(nc, nullptr) << "every cutoff-pair evaluator must opt into NeighborConsumer";
    EXPECT_EQ(nc->neighbor_cutoff(), AccReal(6.0));
}

// ── Per-type table: construction, mixing, missing sites ─────────────────

/// The per-type constructor refuses an empty table: a PairLJCut cannot EXIST in
/// a state where it has no coefficients. That is why the table is a constructor
/// argument and not something you attach afterwards.
TEST(PairLJCut, ConstructorRejectsEmptyTypeTable)
{
    EXPECT_THROW(cpu::PairLJCut(std::vector<LJTypeCoeff>{}, 8.0), std::invalid_argument);
}

/// A single-type table must reproduce the single-epsilon path exactly. This is
/// the equivalence check: the two code paths (hoisted SIMD, per-type scalar)
/// must agree.
TEST(PairLJCut, LaunchTypedSingleRowMatchesSingleTypeForm)
{
    const double eps = 0.0104;
    const double sigma = 3.4;
    const double rc = 8.5;
    const double r = 4.0;

    cpu::Frame f1 = plain_dimer(0, 0, r);
    const double e_plain = energy_of(f1, cpu::PairLJCut{eps, sigma, rc}, rc);

    cpu::Frame f2 = plain_dimer(0, 0, r);
    const double e_table = energy_of(f2, cpu::PairLJCut{{{0, 0, eps, sigma}}, rc}, rc);

    EXPECT_NEAR(e_plain, lj_ref(eps, sigma, r, rc), kEnergyTolerance);
    EXPECT_NEAR(e_table, e_plain, 1e-12) << "the per-type path disagrees with the single-epsilon path";
}

/// Unlike pairs get Lorentz-Berthelot mixing from the diagonal.
TEST(PairLJCut, LaunchMixesUnlikePairsByLorentzBerthelot)
{
    const double e1 = 0.1;
    const double s1 = 3.0;
    const double e2 = 0.4;
    const double s2 = 4.0;
    const double rc = 9.0;
    const double r = 4.2;

    // Both like-pairs given at construction; the (0,1) entry must be mixed.
    auto make = [&] { return cpu::PairLJCut{{{0, 0, e1, s1}, {1, 1, e2, s2}}, rc}; };

    cpu::Frame f = plain_dimer(0, 1, r);
    const double e_mixed = energy_of(f, make(), rc);

    const double eps_ij = std::sqrt(e1 * e2); // geometric mean
    const double sig_ij = 0.5 * (s1 + s2);    // arithmetic mean
    EXPECT_NEAR(e_mixed, lj_ref(eps_ij, sig_ij, r, rc), kEnergyTolerance);

    // ... and the like pairs still use their own coefficients.
    cpu::Frame f00 = plain_dimer(0, 0, r);
    EXPECT_NEAR(energy_of(f00, make(), rc), lj_ref(e1, s1, r, rc), kEnergyTolerance);
    cpu::Frame f11 = plain_dimer(1, 1, r);
    EXPECT_NEAR(energy_of(f11, make(), rc), lj_ref(e2, s2, r, rc), kEnergyTolerance);
}

/// A type with no LJ site (TIP3P hydrogen) must not interact.
///
/// An unset pair with no diagonal to mix from gets eps = 0, NOT a silent
/// fallback to the single-sigma value (hydrogens wearing the oxygen's sigma).
TEST(PairLJCut, LaunchSkipsTypeWithoutLJSite)
{
    const double rc = 9.0;
    // Type 8 = O carries the LJ site; type 1 = H has none.
    // Per-type mode: there IS no system-wide sigma to leak into the hydrogens.
    auto pair = cpu::PairLJCut{{{8, 8, 0.1521 * 0.04336, 3.1507}}, rc};

    // H-H at 0.96 A — an intramolecular distance. With the oxygen's sigma = 3.15 A
    // on the hydrogens this pair would be a catastrophic overlap.
    cpu::Frame hh = plain_dimer(1, 1, 0.96);
    EXPECT_NEAR(energy_of(hh, pair, rc), 0.0, 1e-14) << "hydrogens are interacting — they have no LJ site";

    // O-H likewise: no diagonal for H, so nothing to mix.
    cpu::Frame oh = plain_dimer(8, 1, 0.96);
    EXPECT_NEAR(energy_of(oh, pair, rc), 0.0, 1e-14);

    // O-O does interact, with its own coefficients.
    cpu::Frame oo = plain_dimer(8, 8, 3.5);
    EXPECT_NEAR(energy_of(oo, pair, rc), lj_ref(0.1521 * 0.04336, 3.1507, 3.5, rc), kEnergyTolerance);
    EXPECT_LT(energy_of(oo, pair, rc), 0.0) << "O-O should be bound at 3.5 A";
}

/// A type above every coefficient line is an unset pair too: build() sizes the
/// table to the Frame's types instead of the kernel indexing past it.
TEST(PairLJCut, LaunchSkipsTypeAboveTable)
{
    const double rc = 9.0;
    const auto pair = cpu::PairLJCut{{{0, 0, 0.1, 3.0}}, rc};
    cpu::Frame oh = plain_dimer(0, 3, 0.96);
    EXPECT_NEAR(energy_of(oh, pair, rc), 0.0, 1e-14);
    cpu::Frame hh = plain_dimer(3, 3, 0.96);
    EXPECT_NEAR(energy_of(hh, pair, rc), 0.0, 1e-14);
}

/// A type that appears after build() (an MC insertion) is refused at the
/// neighbor rebuild that brings it in, not read past the table.
TEST(PairLJCut, LaunchThrowsWhenRebuildIntroducesUnknownType)
{
    cpu::Frame f = plain_dimer(0, 0, 4.0);
    cpu::PairList pairs;
    pairs.inum = 2;
    pairs.ilist = {0, 1};
    pairs.firstneigh = {0, 1};
    pairs.numneigh = {1, 0};
    pairs.neighbors = {1};
    pairs.total_pairs = 1;
    cpu::Context context;
    context.md.pair_list = &pairs;
    auto pair = cpu::PairLJCut{{{0, 0, 0.1, 3.0}}, 9.0};
    pair.build({context, f});
    EXPECT_NO_THROW(pair.launch({context, f, 0, 0, true, true}));
    f.span(kAtom_type)[1] = 5;
    pairs.version = 1;
    EXPECT_THROW(pair.launch({context, f, 0, 1, true, true}), std::runtime_error);
    pair.destroy({context, f});
}

TEST(PairLJCut, SetEnergyShiftSelectsUnshiftedEnergyOnTemporary)
{
    using namespace typed_lj_cases;
    constexpr double r = 4.5;
    auto shifted = typed_lj(diagonal_rows());
    shifted.set_energy_shift(false);
    auto got = pot_test::evaluate_typed(pot_test::typed_dimer(0, 1, r), std::move(shifted));
    pot_test::expect_pair(got, lj(kEps01, kSig01, r), lj_force(kEps01, kSig01, kCut01, r), r);
}

TEST(PairLJCut, BuildRecomputesEnergyShiftAfterToggle)
{
    using namespace typed_lj_cases;
    constexpr double r = 4.5;
    auto check = [&](cpu::PairLJCut pair) {
        for (bool shift : {true, false, true})
        {
            auto f = pot_test::typed_dimer(0, 1, r);
            pair.set_energy_shift(shift);
            cpu::Evaluate eval;
            eval.set_neighbor(cpu::NeighborList<>{kNeighbor, 0.5});
            eval.set_evaluator_ref(pair);
            eval.enable_profiling(ProfileLevel::off);
            eval.build();
            eval.run(f);
            const double expected = shift ? lj_shifted(kEps01, kSig01, kCut01, r) : lj(kEps01, kSig01, r);
            EXPECT_NEAR(f.meta.get(kEnergy), expected, kEnergyTolerance);
        }
    };
    check(cpu::PairLJCut{kEps01, kSig01, kCut01});
    check(typed_lj(diagonal_rows()));
}

/// set_type_coeff edits ONE cell of an existing table — a mutator, not a
/// builder step.
TEST(PairLJCut, SetTypeCoeffOverwritesEntry)
{
    const double rc = 9.0;
    const double r = 4.2;
    auto pair = cpu::PairLJCut{{{0, 0, 0.1, 3.0}}, rc};
    pair.set_type_coeff({0, 0, 0.7, 3.6}); // overwrite it

    cpu::Frame f = plain_dimer(0, 0, r);
    EXPECT_NEAR(energy_of(f, pair, rc), lj_ref(0.7, 3.6, r, rc), kEnergyTolerance);
}

/// A single-type PairLJCut has no table, and says so rather than growing one
/// silently.
TEST(PairLJCut, SetTypeCoeffRejectsSingleTypePair)
{
    cpu::PairLJCut pair{0.0104, 3.4, 8.5};
    EXPECT_THROW(pair.set_type_coeff({0, 0, 0.1, 3.0}), std::logic_error);
}

/// The per-type table needs the force-field type column. A Frame without one
/// (a QM geometry from molpy carries `atomic_number` only) is refused at build
/// with the how-to — never read as all-zero types, never keyed on the species
/// instead. The single-pair form reads no type and runs on the same Frame.
TEST(PairLJCut, BuildRejectsTypedTableOnFrameWithoutTypes)
{
    const double eps = 0.0104;
    const double sigma = 3.4;
    const double rc = 8.5;
    const double r = 4.0;
    cpu::Frame f = plain_dimer(1, 1, r);
    f.block("atoms").erase(kAtom_type.key);
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    try
    {
        (void)energy_of(f, cpu::PairLJCut{{{1, 1, eps, sigma}}, rc}, rc);
        FAIL() << "a per-type LJ table ran on a Frame without types";
    }
    catch (const std::exception& e)
    {
        EXPECT_NE(std::string(e.what()).find("type_id"), std::string::npos) << e.what();
    }
    cpu::Frame g = plain_dimer(1, 1, r);
    g.block("atoms").erase(kAtom_type.key);
    EXPECT_NEAR(energy_of(g, cpu::PairLJCut{eps, sigma, rc}, rc), lj_ref(eps, sigma, r, rc), kEnergyTolerance);
}

// ── Typed per-pair cutoffs (shared with PairLJCutCoulLong) ──────────────

TEST(PairLJCut, LaunchInteractsInsideMixedCutoff)
{
    pot_test::expect_mixed_pair_inside_mixed_cutoff(typed_lj, pot_test::NoExtra{});
}

TEST(PairLJCut, LaunchSkipsMixedPairBeyondMixedCutoff)
{
    pot_test::expect_mixed_pair_outside_mixed_cutoff(typed_lj, pot_test::NoExtra{});
}

TEST(PairLJCut, LaunchExtendsDiagonalBeyondGlobalCutoff)
{
    pot_test::expect_diagonal_cutoff_beyond_global(typed_lj, pot_test::NoExtra{});
}

TEST(PairLJCut, LaunchUsesExplicitCrossRowOverMix)
{
    pot_test::expect_explicit_cross_row_overrides_mix(typed_lj, pot_test::NoExtra{});
}

TEST(PairLJCut, LaunchKeepsCrossOnlyTypesWithFractionalWeight)
{
    using namespace typed_lj_cases;
    const double r = 4.0;
    auto scaled = cpu::PairLJCut{{{0, 1, kEps01, kSig01}}, kCut01};
    scaled.set_special_bonds(0.5, 1.0, 1.0);
    pot_test::expect_pair(pot_test::evaluate_typed(pot_test::typed_dimer(0, 1, r, true), std::move(scaled)),
                          0.5 * lj_shifted(kEps01, kSig01, kCut01, r), 0.5 * lj_force(kEps01, kSig01, kCut01, r), r);
}

TEST(PairLJCut, SetR4AttractionAddsToLJ) { pot_test::expect_r4_attraction_adds_to_lj(typed_lj, pot_test::NoExtra{}); }

TEST(PairLJCut, SetR4AttractionAloneIsContinuousAtItsCutoff)
{
    pot_test::expect_r4_alone_continuous_at_cutoff(typed_lj, pot_test::NoExtra{});
}

// ── Special bonds ────────────────────────────────────────────────────────

TEST(PairLJCut, SetSpecialBondsScalesLJAndR4)
{
    using namespace typed_lj_cases;
    const double r = 5.0;
    auto make = [] {
        auto with_r4 = cpu::PairLJCut{diagonal_rows(), kCutoff};
        with_r4.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
        return with_r4;
    };
    auto run = [&](double s12) {
        auto scaled = make();
        scaled.set_special_bonds(s12, 1.0, 1.0);
        return pot_test::evaluate_typed(pot_test::typed_dimer(0, 1, r, true), std::move(scaled));
    };
    pot_test::expect_pair(run(1.0), lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r),
                          lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r), r);
    pot_test::expect_pair(run(0.0), 0.0, 0.0, r);
    pot_test::expect_pair(run(0.5), 0.5 * (lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r)),
                          0.5 * (lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r)), r);
}

TEST(PairLJCut, SetSpecialBondsWeightBeyondPairCutoffIsZero)
{
    using namespace typed_lj_cases;
    auto scaled = cpu::PairLJCut{diagonal_rows(), kCutoff};
    scaled.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
    scaled.set_special_bonds(0.5, 1.0, 1.0);
    pot_test::expect_pair(pot_test::evaluate_typed(pot_test::typed_dimer(0, 1, 8.5, true), std::move(scaled)), 0.0, 0.0,
                          8.5);
}

TEST(PairLJCut, SetSpecialBondsScalesOneThreePairOnChain)
{
    using namespace typed_lj_cases;
    // 0-1-2 bonded: 1-2 pairs dropped, the 1-3 pair (r = 9) at weight 0.5.
    const double r = 9.0;
    auto scaled = cpu::PairLJCut{diagonal_rows(), kCutoff};
    scaled.set_special_bonds(0.0, 0.5, 1.0);
    const pot_test::TypedResult got =
        pot_test::evaluate_typed(pot_test::typed_line({1, 1, 1}, {10.0, 14.5, 19.0}, true), std::move(scaled));
    const double f = 0.5 * lj_force(kEps1, kSig1, kCut1, r);
    EXPECT_NEAR(got.energy, 0.5 * lj_shifted(kEps1, kSig1, kCut1, r), pot_test::kTypedTol);
    EXPECT_NEAR(got.fx[0], -f, pot_test::kTypedTol);
    EXPECT_NEAR(got.fx[1], 0.0, pot_test::kTypedTol);
    EXPECT_NEAR(got.fx[2], f, pot_test::kTypedTol);
    EXPECT_NEAR(got.w[0], r * f, pot_test::kTypedTol);
}

TEST(PairLJCut, SetSpecialBondsScalesSingleTypePair)
{
    using namespace typed_lj_cases;
    const double r = 4.0;
    auto scaled = cpu::PairLJCut{kEps0, kSig0, kCut0};
    scaled.set_special_bonds(0.5, 1.0, 1.0);
    pot_test::expect_pair(pot_test::evaluate_typed(pot_test::typed_dimer(0, 0, r, true), std::move(scaled)),
                          0.5 * lj_shifted(kEps0, kSig0, kCut0, r), 0.5 * lj_force(kEps0, kSig0, kCut0, r), r);
}

TEST(PairLJCut, MemoryBytesOmitsUnitWeightsAfterFiltering)
{
    auto frame = pot_test::four_atom_chain();
    auto pairs = pot_test::only_14();
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::PairLJCut pair(1, 1, 6);
    pair.set_special_bonds(1, 0, 0.5);
    pair.build({ctx, frame});
    pair.launch({ctx, frame, 0, 0});
    const auto weighted = pair.memory_bytes();
    // Keep the topology and row length fixed, but replace the half-weight
    // 1–4 with a unit-weight 1–2. Only the scale entry disappears.
    pairs.neighbors[0] = 1;
    ++pairs.version;
    pair.launch({ctx, frame, 0, 0});
    EXPECT_EQ(weighted, pair.memory_bytes() + sizeof(double));
    pair.destroy({ctx, frame});
}

TEST(PairLJCut, LaunchRefreshesFilteredRowsOnSourceChange)
{
    pot_test::expect_filtered_source_change(cpu::PairLJCut{1, 1, 4});
}

TEST(PairLJCut, SetSpecialBondsHalvesOneFourPair)
{
    const double eps = 0.01;
    const double sig = 3.0;
    const double cut = 20.0;
    pot_test::expect_half_one_four_weight_halves_energy_and_force([&] { return cpu::PairLJCut(eps, sig, cut); });
}

/// In the all-trans alkane geometry every 1-2 (bond) distance is 1.529 Å,
/// every 1-3 (across an angle) distance is roughly 2.55 Å and every 1-4
/// (across a dihedral) is roughly 3.85 Å. With OPLS-AA UA σ = 4.01 Å the
/// 1-2 and 1-3 separations sit deep on the repulsive wall of LJ — without
/// exclusions the energy and the per-atom forces blow up. With LAMMPS-style
/// `special_bonds 0 0 0` the bonded pairs are skipped and the remaining LJ
/// contribution comes only from chain-internal 1-5+ neighbours.
TEST(PairLJCut, SetSpecialBondsZeroExcludesBondedPairsOfChain)
{
    auto frame_a = pot_test::make_all_trans_alkane(20, 50.0);
    auto frame_b = pot_test::make_all_trans_alkane(20, 50.0);

    // OPLS-AA UA CH2: σ = 4.01 Å, ε = 0.118 kcal/mol = 0.00512 eV.
    const double eps = 0.00512;
    const double sig = 4.01;
    const double cutoff = 10.5;

    const double E_with_excl = evaluate_lj_only(frame_a, eps, sig, cutoff, 0.0, 0.0, 0.0);
    const double E_no_excl = evaluate_lj_only(frame_b, eps, sig, cutoff, 1.0, 1.0, 1.0);

    // Sanity: bonded-pair LJ at r = 1.529 Å with σ = 4.01 → r/σ ≈ 0.38 →
    // (σ/r)^12 ≈ 1.7e8 → V per pair ~ +2 keV. With 19 such bonds, the
    // un-excluded LJ energy is in the +1e4 eV range. The excluded version
    // sees only 1-5+ pairs and stays modest.
    EXPECT_GT(E_no_excl, 1e3) << "without exclusions, 1-2 LJ should be enormous";
    EXPECT_LT(std::abs(E_with_excl), 1.0) << "with full bonded exclusions, only 1-5+ LJ contributes";
    EXPECT_LT(E_with_excl, E_no_excl);
}

TEST(PairLJCut, LaunchRefreshesShortPartnersBesideFullRowsOnRebuild)
{
    cpu::Frame frame(11);
    frame.box = cpu::Box::cubic(40);
    for (int i = 0; i < 11; ++i)
    {
        frame.span(kAtom_x)[i] = 1.25 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    cpu::PairList pairs;
    pairs.inum = 2;
    pairs.n_rows = 11;
    pairs.ilist = {10, 0};
    pairs.numneigh.assign(11, 0);
    pairs.numneigh[10] = 1;
    pairs.numneigh[0] = 9;
    pairs.firstneigh.assign(11, 0);
    pairs.firstneigh[10] = 9;
    pairs.neighbors = {1, 2, 3, 4, 5, 6, 7, 8, 9, 9};
    pairs.total_pairs = 10;
    cpu::Context context;
    context.md.pair_list = &pairs;
    cpu::PairLJCut lj(1, 1, 12);
    lj.build({context, frame});
    double full = 0;
    for (int j = 1; j <= 9; ++j)
        full += lj_ref(1, 1, 1.25 * j, 12);
    for (int partner : {9, 8})
    {
        pairs.neighbors.back() = partner;
        ++pairs.version;
        frame.meta.get(kEnergy) = 0;
        frame.span(kAtom_fx)[10] = 0;
        lj.launch({context, frame, 0, 0, true, false});
        const double r = 1.25 * (10 - partner);
        const double r6 = std::pow(1 / r, 6);
        EXPECT_NEAR(frame.meta.get(kEnergy), full + lj_ref(1, 1, r, 12), 1e-12);
        EXPECT_NEAR(frame.span(kAtom_fx)[10], 24 * (2 * r6 * r6 - r6) / r, 1e-12);
    }
    lj.destroy({context, frame});
}

TEST(PairLJCut, LaunchKeepsExplicitCentreRowsOfFilteredSubset)
{
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(20.0);
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_x)[i] = 1.5 * i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0.0;
        frame.span(kAtom_tag)[i] = i + 1;
    }
    cpu::PairList pairs;
    pairs.inum = 1;
    pairs.n_rows = 3;
    pairs.ilist = {2};
    pairs.firstneigh = {0, 0, 0};
    pairs.numneigh = {0, 0, 1};
    pairs.neighbors = {0};
    pairs.total_pairs = 1;
    cpu::Context context;
    context.md.pair_list = &pairs;
    cpu::PairLJCut potential(0.2, 1.0, 4.0);
    potential.set_special_bonds(0.0, 0.0, 0.0); // activate filtering, no bonds
    potential.build({context, frame});
    potential.launch({context, frame, 0, 0, true, true});
    const double r6 = std::pow(1.0 / 3.0, 6);
    const double cut6 = std::pow(1.0 / 4.0, 6);
    const double expected_energy = 0.8 * (r6 * r6 - r6 - cut6 * cut6 + cut6);
    const double expected_fx = 4.8 * (2 * r6 * r6 - r6) / 3.0;
    EXPECT_NEAR(frame.meta.get(kEnergy), expected_energy, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_fx)[2], expected_fx, 1e-14);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], -expected_fx, 1e-14);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[1], 0.0);
    potential.destroy({context, frame});
}

// ── Tail correction ──────────────────────────────────────────────────────

TEST(PairLJCut, SetTailCorrectionAddsTypedTailIntegral)
{
    pot_test::expect_typed_tail_is_integral_beyond_each_pair_cutoff(typed_lj, pot_test::NoExtra{});
    // Off by default: nothing acts.
    pot_test::expect_tail(pot_test::evaluate_typed(pot_test::far_triplet(), typed_lj(typed_lj_cases::diagonal_rows())),
                          0.0, 0.0);
}

TEST(PairLJCut, SetTailCorrectionCountsEveryAtomForSingleType)
{
    using namespace typed_lj_cases;
    const double edge = 45.0;
    const double v = edge * edge * edge;
    auto with_tail = cpu::PairLJCut{kEps0, kSig0, kCut0};
    with_tail.set_tail_correction(true);
    pot_test::expect_tail(pot_test::evaluate_typed(pot_test::far_triplet(edge), std::move(with_tail)),
                          lj_tail_energy(kEps0, kSig0, kCut0, 3, 3) / v, lj_tail_virial(kEps0, kSig0, kCut0, 3, 3) / v);
}

// ── Virial and requests ──────────────────────────────────────────────────

TEST(PairLJCut, LaunchVirialMatchesPairSumInSimdKetLoop)
{
    for (double first_weight : {1.0, 1.5})
    {
        auto f = pot_test::cluster(1.0);
        // Pair (0, 1) occupies the first SIMD lane.
        f.rebuild_tag_index(0, f.nlocal());
        f.add_bond(1, 2, 0);
        f.build_special_list();
        cpu::PairLJCut lj{kVirialEps, kVirialSig, pot_test::kVirialCutoff};
        lj.set_special_bonds(first_weight, 1, 1);
        const double sig6 = std::pow(kVirialSig, 6.0);
        pot_test::expect_virial_matches_pair_sum(
            lj, f, pot_test::kVirialCutoff,
            [&](int i, int j, double r2) {
                const double weight = i == 0 && j == 1 ? first_weight : 1;
                const double r6inv = sig6 / (r2 * r2 * r2);
                return weight * 24.0 * kVirialEps / r2 * (2.0 * r6inv * r6inv - r6inv);
            },
            1.0);
    }
}

TEST(PairLJCut, LaunchBroadcastsIdenticalTypedCoefficientsWithSpecialWeights)
{
    auto f = pot_test::charged_cluster(1.0);
    f.rebuild_tag_index(0, f.nlocal());
    f.add_bond(1, 2, 0);
    f.build_special_list();
    cpu::PairLJCut lj{{{0, 0, kVirialEps, kVirialSig}, {0, 1, kVirialEps, kVirialSig}, {1, 1, kVirialEps, kVirialSig}},
                      pot_test::kVirialCutoff};
    lj.set_special_bonds(0.5, 1, 1);
    pot_test::expect_virial_matches_pair_sum(
        lj, f, pot_test::kVirialCutoff,
        [](int i, int j, double r2) {
            const double weight = i == 0 && j == 1 ? 0.5 : 1;
            const double r = std::sqrt(r2);
            return weight * typed_lj_cases::lj_force(kVirialEps, kVirialSig, pot_test::kVirialCutoff, r) / r;
        },
        1.0);
}

TEST(PairLJCut, LaunchAppliesForceAndStressRequestsIndependently)
{
    constexpr int kN = pot_test::kVirialN;
    auto pairs = atv_test::all_pairs_half(kN);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    auto reference = pot_test::cluster(1.0);
    cpu::PairLJCut baseline{kVirialEps, kVirialSig, pot_test::kVirialCutoff};
    baseline.build({ctx, reference});
    baseline.launch({ctx, reference, 0, 0, true, true});
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            SCOPED_TRACE(force);
            SCOPED_TRACE(stress);
            auto frame = pot_test::cluster(1.0);
            cpu::PairLJCut lj{kVirialEps, kVirialSig, pot_test::kVirialCutoff};
            lj.build({ctx, frame});
            for (int i = 0; i < kN; ++i)
            {
                frame.span(kAtom_fx)[i] = 7.0;
                frame.span(kAtom_fy)[i] = 7.0;
                frame.span(kAtom_fz)[i] = 7.0;
            }
            frame.meta.get(kStress).fill(7.0);
            lj.launch({ctx, frame, 0, 0, force, stress});
            for (int i = 0; i < kN; ++i)
            {
                EXPECT_NEAR(frame.span(kAtom_fx)[i], 7.0 + (force ? reference.span(kAtom_fx)[i] : 0.0), 1e-10);
                EXPECT_NEAR(frame.span(kAtom_fy)[i], 7.0 + (force ? reference.span(kAtom_fy)[i] : 0.0), 1e-10);
                EXPECT_NEAR(frame.span(kAtom_fz)[i], 7.0 + (force ? reference.span(kAtom_fz)[i] : 0.0), 1e-10);
            }
            for (int k = 0; k < 6; ++k)
                EXPECT_NEAR(frame.meta.get(kStress)[k], 7.0 + (stress ? reference.meta.get(kStress)[k] : 0.0), 1e-10);
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), reference.meta.get(kEnergy));
        }
    }
}

// ── Threading ────────────────────────────────────────────────────────────

TEST(PairLJCut, LaunchIsBitReproduciblePerThreadCount)
{
    // PairLJCut walks its rows with the xsimd ket loop (PairLoop::walk).
    constexpr int kAtoms = 900;
    cpu::Frame f = pot_test::jittered_chain(kAtoms, 1.1, 500.0);
    const auto pairs = atv_test::all_pairs_half(kAtoms);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    pot_test::expect_launch_bit_reproducible([] { return cpu::PairLJCut(0.01, 1.0, 60.0); }, f, ctx);
}

#ifdef _OPENMP
TEST(PairLJCut, LaunchWithTypedTableAndSpecialsOnFourThreadsMatchesOneThread)
{
    const int n = pot_test::kThreadedAtoms;
    const int ghosts = pot_test::kThreadedGhosts;
    const auto pairs = atv_test::all_pairs_half(n);
    auto make = [] {
        auto scaled = cpu::PairLJCut({{0, 0, 0.004, 3.4}, {1, 1, 0.007, 3.0}}, 60.0);
        scaled.set_special_bonds(0.0, 0.0, 0.5);
        return scaled;
    };
    const auto one = pot_test::run_threaded(make, 1, pot_test::threaded_molecule(n, ghosts), pairs);
    const auto many = pot_test::run_threaded(make, 4, pot_test::threaded_molecule(n, ghosts), pairs);
    pot_test::expect_threaded_close(many, one);
    // And the threaded run is reproducible bit for bit.
    const auto again = pot_test::run_threaded(make, 4, pot_test::threaded_molecule(n, ghosts), pairs);
    EXPECT_EQ(again.energy, many.energy);
    EXPECT_EQ(again.fx, many.fx);
}

TEST(PairLJCut, LaunchUsesOnlyActiveTeamWithinBuiltCapacity)
{
    const int saved_threads = omp_get_max_threads();
    const int saved_dynamic = omp_get_dynamic();
    const int saved_levels = omp_get_max_active_levels();
    omp_set_dynamic(0);
    omp_set_num_threads(2);
    omp_set_max_active_levels(1);

    // Two isolated dimers place nonzero work in both thread buffers. A later
    // serialized nested launch must not add the previous second buffer.
    cpu::Frame f(4);
    f.box = cpu::Box::cubic(40.0);
    for (int i = 0; i < 4; ++i)
    {
        const int molecule = i / 2;
        f.span(kAtom_x)[i] = 5.0 + 12.0 * molecule + 1.2 * (i % 2);
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 5.0;
        f.span(kAtom_type)[i] = 0;
    }
    cpu::PairList pairs;
    pairs.inum = pairs.n_rows = 4;
    pairs.ilist = {0, 1, 2, 3};
    pairs.numneigh = {1, 0, 1, 0};
    pairs.firstneigh = {0, 1, 1, 2};
    pairs.neighbors = {1, 3};
    pairs.total_pairs = 2;
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    cpu::PairLJCut pair{1.0, 1.0, 2.5};
    pair.build({ctx, f});
    const double s6 = std::pow(1.0 / 1.2, 6);
    const double force = -24.0 / 1.2 * s6 * (2.0 * s6 - 1.0);

    for (int mode = 0; mode < 4; ++mode)
    {
        // Defaults of 1 and 4 do not resize the object's two-thread capacity.
        omp_set_num_threads(mode == 1 ? 1 : 4);
        for (int i = 0; i < 4; ++i)
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        f.meta.get(kEnergy) = f.meta.get(kEnergyPair) = 0;
        if (mode == 3)
        {
            // Unlike OMP_DYNAMIC, max_active_levels deterministically forces
            // the component's nested parallel region down to one thread.
#pragma omp parallel num_threads(2)
            {
#pragma omp single
                pair.launch({ctx, f, 0, 0, true, false});
            }
        }
        else
        {
            pair.launch({ctx, f, 0, 0, true, false});
        }
        EXPECT_NEAR(f.meta.get(kEnergy), 2 * lj_ref(1, 1, 1.2, 2.5), 1e-12);
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_NEAR(f.span(kAtom_fx)[i], i % 2 ? -force : force, 1e-12);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fy)[i], 0);
            EXPECT_DOUBLE_EQ(f.span(kAtom_fz)[i], 0);
        }
    }
    pair.destroy({ctx, f});
    omp_set_max_active_levels(saved_levels);
    omp_set_num_threads(saved_threads);
    omp_set_dynamic(saved_dynamic);
}
#endif

// ── Explicit image rows ──────────────────────────────────────────────────

TEST(PairLJCut, LaunchUsesExplicitTriclinicImageRowsInBatchAndTail)
{
    cpu::Frame frame(10);
    Mat3 cell = Mat3::diagonal(8.0, 9.0, 10.0);
    cell(0, 1) = 1.2;
    frame.box = cpu::Box(cell);
    cpu::PairList pairs;
    pairs.inum = 1;
    pairs.ilist = {0};
    pairs.numneigh.assign(10, 0);
    pairs.numneigh[0] = 9;
    pairs.firstneigh.assign(10, 9);
    pairs.firstneigh[0] = 0;
    constexpr double cutoff = 4.5;
    const double c6 = std::pow(2.0 / cutoff, 6);
    double energy = 0.0;
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    for (int j = 1; j < 10; ++j)
    {
        pairs.neighbors.push_back(j);
        frame.span(kAtom_x)[j] = 7.0 + 0.01 * j;
        frame.span(kAtom_y)[j] = 6.0;
        frame.span(kAtom_z)[j] = 1.0;
        double dx = -frame.span(kAtom_x)[j];
        double dy = -6.0;
        double dz = -1.0;
        frame.box.min_image(dx, dy, dz);
        frame.span(kAtom_x)[j] = -dx;
        frame.span(kAtom_y)[j] = -dy;
        frame.span(kAtom_z)[j] = -dz;
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double s6 = std::pow(4.0 / r2, 3);
        energy += 0.4 * (s6 * s6 - s6 - c6 * c6 + c6);
        const double force = 2.4 * (2 * s6 * s6 - s6) / r2;
        fx += force * dx;
        fy += force * dy;
        fz += force * dz;
    }
    pairs.total_pairs = 9;
    cpu::Context context;
    context.md.pair_list = &pairs;
    cpu::PairLJCut lj{0.1, 2.0, cutoff};
    lj.build({context, frame});
    lj.launch({context, frame, 0, 0});
    EXPECT_NEAR(frame.meta.get(kEnergy), energy, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fx)[0], fx, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fy)[0], fy, 1e-12);
    EXPECT_NEAR(frame.span(kAtom_fz)[0], fz, 1e-12);
    lj.destroy({context, frame});
}

TEST(PairLJCut, LaunchRestoresPrunedGhostWithoutNeighborRebuild)
{
    auto frame = pot_test::skin_image_frame();
    auto pairs = pot_test::skin_image_pairs();
    frame.set_nlocal(2);
    frame.set_nghost(pot_test::kSkinCount - 2);
    frame.span(kAtom_x)[0] = 0;
    for (int i = 2; i < pot_test::kSkinCount; ++i)
        frame.span(kAtom_x)[i] = -4.0;
    cpu::Context context;
    context.md.pair_list = &pairs;
    cpu::PairLJCut lj(1, 1, pot_test::kSkinCutoff);
    lj.build({context, frame});
    // Reuse the same outer row long enough to prune the eight distant ghosts.
    for (int step = 0; step < 3; ++step)
    {
        lj.launch({context, frame, 0, 0, true, false});
        EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[2], 0);
    }
    // Move only a ghost to r = 2. The owner remains stationary.
    frame.span(kAtom_x)[2] = -2;
    lj.launch({context, frame, 0, 0, true, false});
    constexpr double r6 = 1.0 / 64;
    EXPECT_NEAR(frame.span(kAtom_fx)[2], 12 * r6 * (1 - 2 * r6), 1e-12);
    lj.destroy({context, frame});
}

TEST(PairLJCut, LaunchKeepsResolvedSkinImagesOutsideCutoff)
{
    // Only the first partner is within rc; the far rows must not fold into
    // range (periodic_image_helpers.h), on the plain and the filtered path.
    constexpr double r = pot_test::kSkinR;
    constexpr double cutoff = pot_test::kSkinCutoff;
    constexpr int count = pot_test::kSkinCount;
    const double s6 = std::pow(2.0 / r, 6);
    const double c6 = std::pow(2.0 / cutoff, 6);
    const double lj_energy = 0.4 * (s6 * s6 - s6 - c6 * c6 + c6);
    const double lj_derivative = -2.4 * (2 * s6 * s6 - s6) / r;
#ifdef _OPENMP
    const int previous_threads = omp_get_max_threads();
#endif
    for (int threads : {1, 2})
    {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        for (bool filtered : {false, true})
        {
            SCOPED_TRACE(::testing::Message() << "threads=" << threads << " filtered=" << filtered);
            cpu::Frame frame = pot_test::skin_image_frame();
            cpu::PairList pairs = pot_test::skin_image_pairs();
            cpu::Context context;
            context.md.pair_list = &pairs;
            cpu::PairLJCut lj{0.1, 2.0, cutoff};
            if (filtered)
                lj.set_special_bonds(0.0, 0.0, 0.5);
            lj.build({context, frame});
            lj.launch({context, frame, 0, 0, true, true});
            EXPECT_NEAR(frame.meta.get(kEnergy), lj_energy, 1e-12);
            EXPECT_NEAR(frame.span(kAtom_fx)[0], lj_derivative, 1e-12);
            EXPECT_NEAR(frame.meta.get(kStress)[0], -r * lj_derivative, 1e-12);
            for (int i = 2; i < count; ++i)
                EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[i], 0.0);
            lj.destroy({context, frame});
        }
    }
#ifdef _OPENMP
    omp_set_num_threads(previous_threads);
#endif
}

TEST(PairLJCut, LaunchMatchesExplicitTriclinicImageEnergyForceVirial)
{
    constexpr double cutoff = 3.9;
    constexpr double epsilon = 0.2;
    const cpu::Frame source = pot_test::triclinic_pair_cell();
    pot_test::ExpectedEnergyForceVirial expected;
    for (const auto& image : pot_test::periodic_images(source, cutoff))
    {
        const double r = image.r;
        const double invr6 = std::pow(1.0 / r, 6);
        const double cut6 = std::pow(1.0 / cutoff, 6);
        const double energy = 4 * epsilon * (invr6 * invr6 - invr6 - cut6 * cut6 + cut6);
        const double scalar = 24 * epsilon * (2 * invr6 * invr6 - invr6) / (r * r);
        pot_test::add_image(expected, image, energy, scalar);
    }
    pot_test::expect_cell_list_half_matches_explicit_images(
        source, cutoff, [&] { return cpu::PairLJCut(epsilon, 1.0, cutoff); }, expected);
}
