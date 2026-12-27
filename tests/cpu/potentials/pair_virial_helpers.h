/// @file tests/cpu/potentials/pair_virial_helpers.h
/// @brief Pair-virial and request checks shared by the pair styles' tests
///        (test_pair_lj_cut.cpp, test_pair_born.cpp, test_pair_buck.cpp,
///        test_pair_morse.cpp, test_pair_wca.cpp, test_pair_yukawa.cpp,
///        test_pair_gaussian_coul.cpp, test_pair_dpd.cpp,
///        test_pair_lj_cut_tip4p_cut.cpp, test_coul_long.cpp,
///        test_pair_coul_cut.cpp, test_pair_coul_soft.cpp,
///        test_pair_lj_soft.cpp).
///
/// The pair virial each style writes to `kStress` is
/// \(\sum_{\text{pairs}} \Delta r \otimes f\), and its trace is
/// \(-3V\,\mathrm{d}E/\mathrm{d}V\). Two independent statements per style,
/// because they fail independently:
///
/// 1. **Against a direct pair sum.** The six Voigt components must equal
///    \(\sum f_{\text{pair}}\,\Delta_a \Delta_b\) recomputed here over the same
///    pair list. This is what catches a kernel that gets energy and forces
///    right and the virial wrong — the shape of the defect that shipped: the
///    `PairLJCut` xsimd ket loop guarded its six batch reduction chains with a
///    loop-invariant `if (do_virial)`, and GCC 14.3 at the project's own
///    Release flags (`-O3 -march=native`, AVX-512) dropped most of the
///    accumulation. Energy and forces were exact to 1e-17; the virial trace was
///    60 % short.
///
/// 2. **Against \(-3V\,\mathrm{d}E/\mathrm{d}V\).** Scale every coordinate and
///    the cell by the same \(\lambda\) and the virial trace is fixed by the
///    energy alone. This is what catches a style that writes no virial at all —
///    the shape `PairBorn`, `PairBuck`, `PairMorse`, `PairWCA`, `PairYukawa`,
///    `PairGaussianCoul`, `PairDpd` and `PairLJCutTip4pCut` all shipped with.
///    Both statements are exact algebra: no literature value, no golden, and
///    no dependence on optimisation flags.
///
/// The cluster is small and sits well inside a large cell with a cutoff larger
/// than its diameter, so no pair crosses the cutoff under the finite difference
/// and the identity is exact, not asymptotic. `PairWCA` and `PairDpd` carry
/// their own cutoff, but both are \(C^1\) there (energy *and* force vanish at
/// \(r_c\)), so a pair crossing under the finite difference is harmless.
///
/// A third shared check, `expect_force_and_stress_requests_independent`, pins
/// that the force and stress requests of `launch()` gate their own outputs
/// and nothing else.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace atv_test {
namespace potentials {

inline constexpr int kVirialN = 24; ///< ≥ 8 neighbours for the low rows ⇒ the
                                    ///< xsimd ket loop runs (W = 8 on AVX-512)
                                    ///< plus a tail.
inline constexpr double kVirialBox = 40.0;    ///< [Å] — cutoff stays < L/2.
inline constexpr double kVirialCutoff = 14.0; ///< [Å] — larger than the
                                              ///< cluster diameter.

/// @brief Deterministic pseudo-random cluster, all pairs inside the cutoff.
///
/// Spread over ~7 Å so the LJ pair force spans repulsive and attractive
/// branches; nothing sits near the cutoff, so an affine scale never changes
/// the pair set.
inline ATV::cpu::Frame cluster(double lambda) {
    using namespace ATV;
    cpu::Frame f(kVirialN);
    for (int i = 0; i < kVirialN; ++i) {
        const double a = 1.7 * i + 0.3;
        f.span(kAtom_x)[i] =
            lambda * (3.5 * std::sin(a) + 1.1 * std::cos(2.9 * a));
        f.span(kAtom_y)[i] =
            lambda * (3.5 * std::cos(1.3 * a) + 0.9 * std::sin(3.7 * a));
        f.span(kAtom_z)[i] =
            lambda * (3.5 * std::sin(2.1 * a + 0.5) + 1.3 * std::cos(a));
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(kVirialBox * lambda);
    return f;
}

/// @brief The same cluster, alternating ±1 e and two types.
///
/// Type 0 is a Gaussian electrode site, type 1 a point charge, so one run
/// exercises all three `GaussianChargeKernel` branches (Gauss–Gauss,
/// Gauss–point, point–point). Net charge is zero.
inline ATV::cpu::Frame charged_cluster(double lambda) {
    using namespace ATV;
    cpu::Frame f = cluster(lambda);
    for (int i = 0; i < kVirialN; ++i) {
        f.span(kAtom_type)[i] = i % 2;
        f.span(kAtom_charge)[i] = (i % 2 == 0) ? 1.0 : -1.0;
    }
    return f;
}

/// @brief Dense half list: every ordered pair i < j, exactly once.
inline ATV::cpu::md::PairList all_pairs_half(int n) {
    ATV::cpu::md::PairList p;
    p.cutoff = std::numeric_limits<double>::infinity(); // complete graph
    p.inum = n;
    p.n_rows = n;
    p.ilist.resize(n);
    p.numneigh.resize(n);
    p.firstneigh.resize(n);
    int off = 0;
    for (int i = 0; i < n; ++i) {
        p.ilist[static_cast<std::size_t>(i)] = i;
        p.firstneigh[static_cast<std::size_t>(i)] = off;
        p.numneigh[static_cast<std::size_t>(i)] = n - 1 - i;
        for (int j = i + 1; j < n; ++j)
            p.neighbors.push_back(j);
        off += n - 1 - i;
    }
    p.total_pairs = off;
    p.version = 1;
    return p;
}

struct Voigt {
    double v[6] = {0, 0, 0, 0, 0, 0};
    double trace() const { return v[0] + v[1] + v[2]; }
};

/// @brief `sum f_pair * d_a * d_b` over every pair inside @p cutoff.
///
/// @param fp Coefficient of \(\Delta_a\Delta_b\) for pair (i, j) at r², i.e.
///           \(-U'(r)/r\) — whatever sign convention the kernel uses for its
///           own separation vector, the virial is quadratic in it.
template <class FPair>
Voigt reference_virial(const ATV::cpu::Frame& f, double cutoff, FPair fp) {
    using namespace ATV;
    Voigt w;
    const int n = static_cast<int>(f.nlocal());
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            double dx = f.span(kAtom_x)[i] - f.span(kAtom_x)[j];
            double dy = f.span(kAtom_y)[i] - f.span(kAtom_y)[j];
            double dz = f.span(kAtom_z)[i] - f.span(kAtom_z)[j];
            f.box.min_image(dx, dy, dz);
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= cutoff * cutoff)
                continue;
            const double c = fp(i, j, r2);
            w.v[0] += c * dx * dx;
            w.v[1] += c * dy * dy;
            w.v[2] += c * dz * dz;
            w.v[3] += c * dx * dy;
            w.v[4] += c * dx * dz;
            w.v[5] += c * dy * dz;
        }
    return w;
}

/// @brief `sum_k x_k ⊗ f_k` from the per-atom forces the style just wrote.
///
/// Independent of any pair bookkeeping: it only knows where each force ended
/// up. Equal to the pair virial whenever the total force vanishes and no
/// separation was min-imaged, which is why the cluster sits far inside the
/// cell. This is the gate for a style that redistributes forces onto sites
/// other than the ones it measured the separation between (TIP4P's M site).
inline Voigt atomic_virial(const ATV::cpu::Frame& f) {
    using namespace ATV;
    Voigt w;
    const int n = static_cast<int>(f.nlocal());
    for (int i = 0; i < n; ++i) {
        const double x = f.span(kAtom_x)[i];
        const double y = f.span(kAtom_y)[i];
        const double z = f.span(kAtom_z)[i];
        const double fx = f.span(kAtom_fx)[i];
        const double fy = f.span(kAtom_fy)[i];
        const double fz = f.span(kAtom_fz)[i];
        w.v[0] += x * fx;
        w.v[1] += y * fy;
        w.v[2] += z * fz;
        w.v[3] += x * fy;
        w.v[4] += x * fz;
        w.v[5] += y * fz;
    }
    return w;
}

/// @brief Run one pair style over the dense half list; return energy + stress.
template <class Style>
void run_style(Style& style, ATV::cpu::Frame& f, double& energy,
               Voigt& stress) {
    using namespace ATV;
    cpu::md::PairList pairs = all_pairs_half(static_cast<int>(f.nlocal()));
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;
    style.build({ctx, f});
    style.launch({ctx, f, 0, 0});
    energy = f.meta.get(kEnergy);
    // Every pair style books its whole energy as pair energy (LAMMPS
    // `epair`), so `energy` stays the sum of the per-term scalars.
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyPair), energy) << style.name();
    EXPECT_EQ(f.meta.get(kEnergyBond), 0.0) << style.name();
    EXPECT_EQ(f.meta.get(kEnergyAngle), 0.0) << style.name();
    EXPECT_EQ(f.meta.get(kEnergyDihedral), 0.0) << style.name();
    EXPECT_EQ(f.meta.get(kEnergyImproper), 0.0) << style.name();
    for (int k = 0; k < 6; ++k)
        stress.v[k] = f.meta.get(kStress)[k];
}

/// @brief tr(σ) at λ=1, and −3V dE/dV by central difference in λ.
///
/// @param make       Builds a fresh style (components carry state; one per run).
/// @param make_frame Builds the configuration scaled by λ, cell included.
template <class Make, class MakeFrame>
void fd_identity(Make make, MakeFrame make_frame, double& trace,
                 double& minus_3v_dedv) {
    using namespace ATV;
    constexpr double h = 1e-6;
    double e_p = 0, e_m = 0, e_0 = 0;
    Voigt s_p, s_m, s_0;
    cpu::Frame f_p = make_frame(1.0 + h);
    cpu::Frame f_m = make_frame(1.0 - h);
    cpu::Frame f_0 = make_frame(1.0);
    auto a = make();
    auto b = make();
    auto c = make();
    run_style(a, f_p, e_p, s_p);
    run_style(b, f_m, e_m, s_m);
    run_style(c, f_0, e_0, s_0);
    trace = s_0.trace();
    minus_3v_dedv = -3.0 * f_0.box.volume() * (e_p - e_m)
                    / (f_p.box.volume() - f_m.box.volume());
}

/// @brief The six Voigt components `style` writes on `f` equal the direct
///        pair sum with coefficient `fp` over pairs inside `cutoff`.
///
/// The pair sum is exact arithmetic over the identical pair set; only
/// summation order differs, so the tolerance is rounding, not physics.
/// `min_trace` guards the guard: a virial of zero must not pass by accident.
template <class Style, class FPair>
void expect_virial_matches_pair_sum(Style& style, ATV::cpu::Frame& f,
                                    double cutoff, FPair fp, double min_trace) {
    double e = 0;
    Voigt got;
    run_style(style, f, e, got);
    const Voigt want = reference_virial(f, cutoff, fp);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(got.v[k], want.v[k],
                    1e-11 * std::max(1.0, std::fabs(want.v[k])))
            << "Voigt component " << k;
    EXPECT_GT(std::fabs(want.trace()), min_trace);
}

/// @brief tr(σ) of the style `make()` builds equals −3V dE/dV on the
///        configuration `make_frame(λ)`; `min_dedv` is the non-vacuity guard.
template <class Make, class MakeFrame>
void expect_virial_trace_is_minus_three_v_dedv(Make make, MakeFrame make_frame,
                                               double min_dedv) {
    double trace = 0, dedv = 0;
    fd_identity(make, make_frame, trace, dedv);
    EXPECT_NEAR(trace, dedv, 1e-6 * std::fabs(dedv));
    EXPECT_GT(std::fabs(dedv), min_dedv);
}

/// @brief On `charged_cluster(1)`, the force request of `launch()` gates only
///        the forces and the stress request only the stress; the energy is
///        the same for every combination, and each gated output is added on
///        top of what the Frame already held.
template <class Pair>
void expect_force_and_stress_requests_independent(Pair pair) {
    using namespace ATV;
    SCOPED_TRACE(pair.name());
    auto f = charged_cluster(1.0);
    auto pairs = all_pairs_half(f.nlocal());
    cpu::Context runtime;
    runtime.md.pair_list = &pairs;
    pair.build({runtime, f});
    for (int i = 0; i < f.nlocal(); ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    f.meta.get(kStress).fill(0);
    f.meta.get(kEnergy) = 0;
    pair.launch({runtime, f, 0, 9});
    const auto baseline = f;
    ASSERT_NE(f.meta.get(kEnergy), 0);
    for (bool force : {false, true})
        for (bool stress : {false, true}) {
            for (int i = 0; i < f.nlocal(); ++i) {
                f.span(kAtom_fx)[i] = 11;
                f.span(kAtom_fy)[i] = 12;
                f.span(kAtom_fz)[i] = 13;
            }
            f.meta.get(kStress).fill(17);
            f.meta.get(kEnergy) = 0;
            pair.launch({runtime, f, 0, 9, force, stress});
            EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), baseline.meta.get(kEnergy));
            for (int i = 0; i < f.nlocal(); ++i) {
                EXPECT_NEAR(f.span(kAtom_fx)[i],
                            11 + (force ? baseline.span(kAtom_fx)[i] : 0),
                            1e-9);
                EXPECT_NEAR(f.span(kAtom_fy)[i],
                            12 + (force ? baseline.span(kAtom_fy)[i] : 0),
                            1e-9);
                EXPECT_NEAR(f.span(kAtom_fz)[i],
                            13 + (force ? baseline.span(kAtom_fz)[i] : 0),
                            1e-9);
            }
            for (int d = 0; d < 6; ++d)
                EXPECT_NEAR(f.meta.get(kStress)[d],
                            17 + (stress ? baseline.meta.get(kStress)[d] : 0),
                            1e-8);
        }
    pair.destroy({runtime, f});
}

} // namespace potentials
} // namespace atv_test
