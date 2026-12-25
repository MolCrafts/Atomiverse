/// @file tests/cpu/potentials/typed_lj_helpers.h
/// @brief Typed LJ with LAMMPS init_one per-pair cutoffs and the r⁻⁴
///        attraction: harness and the checks shared by `cpu::PairLJCut`
///        (test_pair_lj_cut.cpp) and `cpu::PairLJCutCoulLong`
///        (test_pair_lj_cut_coul_long.cpp).
///
/// Mirrors `tests/cuda/potentials/test_pair_lj_cut_typed_cutoff.cu` assertion
/// for assertion; the analytic references live in `core/typed_lj_cases.h`.
///
/// Each check takes `make(rows)`, which builds the style under test from a
/// typed coefficient table, and `extra(eval)`, which mounts any further
/// evaluator the style needs (the k-space partner of a long-range style).
#pragma once

#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "core/typed_lj_cases.h"

namespace atv_test {
namespace potentials {

inline constexpr double kTypedTol = 1e-11;

/// @brief Energy, per-atom x forces and the six-component virial of one run.
struct TypedResult {
    double energy;
    std::vector<double> fx;
    std::array<double, 6> w;
};

/// @brief Mounts nothing beyond the pair style.
struct NoExtra {
    void operator()(ATV::cpu::Evaluate&) const {}
};

/// @brief Two atoms of types (ta, tb) a distance r apart along x, optionally
///        bonded, with charges qa and qb.
inline ATV::cpu::Frame typed_dimer(int ta, int tb, double r,
                                   bool bonded = false, double qa = 0.0,
                                   double qb = 0.0) {
    using namespace ATV;
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_x)[i] = 10.0 + (i ? r : 0.0);
        f.span(kAtom_y)[i] = 10.0;
        f.span(kAtom_z)[i] = 10.0;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = i;
    }
    f.span(kAtom_type)[0] = ta;
    f.span(kAtom_type)[1] = tb;
    f.span(kAtom_charge)[0] = qa;
    f.span(kAtom_charge)[1] = qb;
    f.box = cpu::Box::cubic(40.0);
    f.clear_tag_index();
    f.rebuild_tag_index(0, 2);
    if (bonded)
        f.add_bond(0, 1, 0);
    f.build_special_list();
    return f;
}

/// @brief Atoms of `types` on a line at x = `x` (y = z = 10), optionally
///        bonded in sequence, in a cubic box of edge `edge`.
inline ATV::cpu::Frame typed_line(const std::vector<int>& types,
                                  const std::vector<double>& x, bool bonded,
                                  double edge = 40.0) {
    using namespace ATV;
    const int n = static_cast<int>(types.size());
    cpu::Frame f(n);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = 10.0;
        f.span(kAtom_z)[i] = 10.0;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = types[i];
        f.span(kAtom_charge)[i] = 0.0;
    }
    f.box = cpu::Box::cubic(edge);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    if (bonded)
        for (int i = 0; i + 1 < n; ++i)
            f.add_bond(i, i + 1, 0);
    f.build_special_list();
    return f;
}

/// @brief One Evaluate pass of `pair` (plus whatever `extra` mounts).
template <class Pair, class Extra = NoExtra>
TypedResult evaluate_typed(ATV::cpu::Frame f, Pair pair, Extra extra = {}) {
    using namespace ATV;
    cpu::Evaluate eval;
    eval.set_neighbor(
        cpu::md::NeighborList<>{typed_lj_cases::kNeighbor, 0.5, 1, 0, true});
    eval.set_evaluator(std::move(pair));
    extra(eval);
    eval.enable_profiling(ATV::ProfileLevel::off);
    eval.build();
    eval.run(f);
    TypedResult out{f.meta.get(kEnergy), {}, {}};
    for (int i = 0; i < f.nlocal(); ++i)
        out.fx.push_back(f.span(kAtom_fx)[i]);
    for (int d = 0; d < 6; ++d)
        out.w[d] = f.meta.get(kStress)[d];
    return out;
}

/// @brief Energy, Newton pair force along x and the pair virial r F of a
///        dimer run.
inline void expect_pair(const TypedResult& got, double energy, double force,
                        double r) {
    EXPECT_NEAR(got.energy, energy, kTypedTol);
    EXPECT_NEAR(got.fx[1], force, kTypedTol);
    EXPECT_NEAR(got.fx[0], -force, kTypedTol);
    EXPECT_NEAR(got.w[0], r * force, kTypedTol);
}

/// @brief Types {0, 0, 1} 12 and 16 Å apart: beyond every pair cutoff, so
///        only the tail acts.
inline ATV::cpu::Frame far_triplet(double edge = 40.0) {
    return typed_line({0, 0, 1}, {5.0, 17.0, 29.0}, false, edge);
}

/// @brief Tail of `diagonal_rows()` over the counts {2, 1}, times V.
inline double triplet_tail_energy() {
    using namespace typed_lj_cases;
    return lj_tail_energy(kEps0, kSig0, kCut0, 2, 2)
           + 2.0 * lj_tail_energy(kEps01, kSig01, kCut01, 2, 1)
           + lj_tail_energy(kEps1, kSig1, kCut1, 1, 1);
}
inline double triplet_tail_virial() {
    using namespace typed_lj_cases;
    return lj_tail_virial(kEps0, kSig0, kCut0, 2, 2)
           + 2.0 * lj_tail_virial(kEps01, kSig01, kCut01, 2, 1)
           + lj_tail_virial(kEps1, kSig1, kCut1, 1, 1);
}

inline void expect_tail(const TypedResult& got, double energy, double virial) {
    const auto near = [](double a, double b) {
        EXPECT_NEAR(a, b, 1e-12 * std::fabs(b) + 1e-16);
    };
    near(got.energy, energy);
    for (int d = 0; d < 3; ++d)
        near(got.w[d], virial);
    for (int d = 3; d < 6; ++d)
        EXPECT_EQ(got.w[d], 0.0);
}

// ── Checks shared by PairLJCut and PairLJCutCoulLong ──────────────────────

/// @brief A mixed (0, 1) pair inside its mixed cutoff gets the mixed ε, σ and
///        cutoff.
template <class Make, class Extra>
void expect_mixed_pair_inside_mixed_cutoff(Make make, Extra extra) {
    using namespace typed_lj_cases;
    const double r = 7.0;
    expect_pair(
        evaluate_typed(typed_dimer(0, 1, r), make(diagonal_rows()), extra),
        lj_shifted(kEps01, kSig01, kCut01, r),
        lj_force(kEps01, kSig01, kCut01, r), r);
}

/// @brief A mixed (0, 1) pair beyond its mixed cutoff does not interact.
template <class Make, class Extra>
void expect_mixed_pair_outside_mixed_cutoff(Make make, Extra extra) {
    using namespace typed_lj_cases;
    expect_pair(
        evaluate_typed(typed_dimer(0, 1, 8.5), make(diagonal_rows()), extra),
        0.0, 0.0, 8.5);
}

/// @brief A diagonal row whose own cutoff lies beyond the global one
///        interacts out to its own cutoff.
template <class Make, class Extra>
void expect_diagonal_cutoff_beyond_global(Make make, Extra extra) {
    using namespace typed_lj_cases;
    const double r = 9.5;
    expect_pair(
        evaluate_typed(typed_dimer(1, 1, r), make(diagonal_rows()), extra),
        lj_shifted(kEps1, kSig1, kCut1, r), lj_force(kEps1, kSig1, kCut1, r),
        r);
}

/// @brief An explicit (0, 1) row overrides the mixed coefficients and cutoff.
template <class Make, class Extra>
void expect_explicit_cross_row_overrides_mix(Make make, Extra extra) {
    using namespace typed_lj_cases;
    auto rows = diagonal_rows();
    rows.push_back({0, 1, 0.3, 3.2, 7.5});
    const double r = 7.2;
    expect_pair(evaluate_typed(typed_dimer(0, 1, r), make(rows), extra),
                lj_shifted(0.3, 3.2, 7.5, r), lj_force(0.3, 3.2, 7.5, r), r);
}

/// @brief `set_r4_attraction` adds the r⁻⁴ term on top of the shifted LJ.
template <class Make, class Extra>
void expect_r4_attraction_adds_to_lj(Make make, Extra extra) {
    using namespace typed_lj_cases;
    const double r = 5.0;
    auto pair = make(diagonal_rows());
    pair.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
    expect_pair(
        evaluate_typed(typed_dimer(0, 1, r), std::move(pair), extra),
        lj_shifted(kEps01, kSig01, kCut01, r) + r4(kS, kSigR4, kCutR4, r),
        lj_force(kEps01, kSig01, kCut01, r) + r4_force(kS, kSigR4, kCutR4, r),
        r);
}

/// @brief With ε = 0 rows only the r⁻⁴ term acts, and it is continuous at
///        its own cutoff.
template <class Make, class Extra>
void expect_r4_alone_continuous_at_cutoff(Make make, Extra extra) {
    using namespace typed_lj_cases;
    auto build = [&make] {
        auto pair = make(
            std::vector<ATV::LJTypeCoeff>{{0, 0, 0.0, 1.0}, {1, 1, 0.0, 1.0}});
        pair.set_r4_attraction({{0, 1, kS, kSigR4, kCutR4}});
        return pair;
    };
    const double r = 4.0;
    expect_pair(evaluate_typed(typed_dimer(0, 1, r), build(), extra),
                r4(kS, kSigR4, kCutR4, r), r4_force(kS, kSigR4, kCutR4, r), r);
    const TypedResult in =
        evaluate_typed(typed_dimer(0, 1, kCutR4 - 1e-4), build(), extra);
    EXPECT_LT(std::fabs(in.energy), 1e-9);
    EXPECT_LT(std::fabs(in.fx[1]), 1e-6);
    expect_pair(
        evaluate_typed(typed_dimer(0, 1, kCutR4 + 1e-3), build(), extra), 0.0,
        0.0, kCutR4 + 1e-3);
}

/// @brief `set_tail_correction(true)` adds the integral of every typed pair
///        beyond its own cutoff, divided by the volume.
template <class Make, class Extra>
void expect_typed_tail_is_integral_beyond_each_pair_cutoff(Make make,
                                                           Extra extra) {
    using namespace typed_lj_cases;
    const double v = 40.0 * 40.0 * 40.0;
    auto pair = make(diagonal_rows());
    pair.set_tail_correction(true);
    expect_tail(evaluate_typed(far_triplet(), std::move(pair), extra),
                triplet_tail_energy() / v, triplet_tail_virial() / v);
}

} // namespace potentials
} // namespace atv_test
