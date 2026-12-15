/// @file tests/cuda/potentials/typed_lj_helpers.h
/// @brief Shared drivers for the typed-LJ tests of `cuda::PairLJCut` and
///        `cuda::PairLJCutCoulLong` (LAMMPS init_one per-pair cutoffs, the
///        r⁻⁴ attraction, special-bond weights, tail correction): a dimer or
///        a line of atoms evaluated once through `cuda::Evaluate`.
///
/// Mirrors `tests/cpu/potentials/typed_lj_helpers.h`; the analytic
/// references live in `core/typed_lj_cases.h`.
#pragma once

#include <array>
#include <cmath>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/ewald.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
#include "core/typed_lj_cases.h"
#include "cuda/precision_helpers.h"

namespace atv_test::potentials {

inline constexpr double kTypedTol = 1e-11;
/// Position subtraction at x = 10 + r and the LJ r^-12 term amplify relative
/// coordinate error by 12 (10 + r) / r, which is at most 64 for r >= 2.3 Å.
/// @param magnitude The reference value.
/// @return The FP64 bound, or 64 eps_f32 |magnitude| when larger.
inline double pair_tolerance(double magnitude) {
    return atv_test::tolerance<ATV::cuda::force_t>(kTypedTol,
                                                   64 * std::abs(magnitude));
}
/// Ewald splitting of every PairLJCutCoulLong typed case.
inline constexpr double kTypedAlpha = 0.3;

struct TypedResult {
    double energy, fx0, fx1, wxx;
    bool typed = false; ///< PairLJCutCoulLong tile kernel selection.
};

/// Two atoms of types (ta, tb) a distance r apart along x, optionally bonded.
inline ATV::cpu::Frame dimer(int ta, int tb, double r, bool bonded = false,
                             double qa = 0.0, double qb = 0.0) {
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

/// One `cuda::Evaluate` pass of `pair` (plus Ewald for PairLJCutCoulLong).
template <class Pair>
TypedResult evaluate_pair(ATV::cpu::Frame f, Pair pair) {
    using namespace ATV;
    constexpr bool kCoulLong = std::is_same_v<Pair, cuda::PairLJCutCoulLong>;
    TypedResult out{};
    {
        cuda::Evaluate eval;
        eval.set_neighbor(cuda::NeighborList{typed_lj_cases::kNeighbor, 0.5});
        eval.set_evaluator_ref(pair);
        if constexpr (kCoulLong)
            eval.on(evaluate::Phase::evaluate)
                .add(cuda::KSpaceEwald{kTypedAlpha, 1e-6}, 100);
        eval.build();
        eval.run(f);
        if constexpr (kCoulLong)
            out.typed = pair.typed_kernel();
    }
    out.energy = f.meta.get(kEnergy);
    out.fx0 = f.span(kAtom_fx)[0];
    out.fx1 = f.span(kAtom_fx)[1];
    out.wxx = f.meta.get(kStress)[0];
    return out;
}

inline TypedResult lj_cut(ATV::cpu::Frame f, ATV::cuda::PairLJCut pair) {
    return evaluate_pair(std::move(f), std::move(pair));
}
inline TypedResult coul_long(ATV::cpu::Frame f,
                             ATV::cuda::PairLJCutCoulLong pair) {
    return evaluate_pair(std::move(f), std::move(pair));
}

/// Energy, Newton pair force along x and the pair virial r F.
inline void expect_pair(const TypedResult& got, double energy, double force,
                        double r) {
    EXPECT_NEAR(got.energy, energy, pair_tolerance(energy));
    EXPECT_NEAR(got.fx1, force, pair_tolerance(force));
    EXPECT_NEAR(got.fx0, -force, pair_tolerance(force));
    EXPECT_NEAR(got.wxx, r * force, pair_tolerance(r * force));
}

struct TypedFull {
    double energy;
    std::vector<double> fx;
    std::array<double, 6> w;
};

/// Atoms of `types` on a line at x = `x` (y = z = 10), optionally bonded
/// in sequence, in a cubic box of edge `edge`.
inline ATV::cpu::Frame line(const std::vector<int>& types,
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

template <class Pair>
TypedFull evaluate_full(ATV::cpu::Frame f, Pair pair) {
    using namespace ATV;
    constexpr bool kCoulLong = std::is_same_v<Pair, cuda::PairLJCutCoulLong>;
    {
        cuda::Evaluate eval;
        eval.set_neighbor(cuda::NeighborList{typed_lj_cases::kNeighbor, 0.5});
        eval.set_evaluator_ref(pair);
        if constexpr (kCoulLong)
            eval.on(evaluate::Phase::evaluate)
                .add(cuda::KSpaceEwald{kTypedAlpha, 1e-6}, 100);
        eval.build();
        eval.run(f);
    }
    TypedFull out{f.meta.get(kEnergy), {}, {}};
    for (int i = 0; i < f.nlocal(); ++i)
        out.fx.push_back(f.span(kAtom_fx)[i]);
    for (int d = 0; d < 6; ++d)
        out.w[d] = f.meta.get(kStress)[d];
    return out;
}

/// Types {0, 0, 1} 12 and 16 Å apart: beyond every pair cutoff, so only the
/// tail acts.
inline ATV::cpu::Frame far_triplet(double edge = 40.0) {
    return line({0, 0, 1}, {5.0, 17.0, 29.0}, false, edge);
}

/// Tail of `diagonal_rows()` over the counts {2, 1}, times V.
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

inline void expect_tail(const TypedFull& got, double energy, double virial) {
    const auto near = [](double a, double b) {
        EXPECT_NEAR(a, b, 1e-12 * std::fabs(b) + 1e-16);
    };
    near(got.energy, energy);
    for (int d = 0; d < 3; ++d)
        near(got.w[d], virial);
    for (int d = 3; d < 6; ++d)
        EXPECT_EQ(got.w[d], 0.0);
}

} // namespace atv_test::potentials
