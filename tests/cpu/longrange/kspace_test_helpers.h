/// @file tests/cpu/longrange/kspace_test_helpers.h
/// @brief Checks shared by the per-class reciprocal-space tests
///        (test_ewald.cpp, test_pme.cpp, test_pppm.cpp).
///
/// `KSpaceEwald`, `KSpacePME` and `KSpacePPPM` implement the same contract in
/// their own `launch()`: forces match −∇E, the force and stress requests of
/// the launch context gate their writes independently, the virial trace is
/// the negative affine energy derivative (also for a net charge), and a
/// threaded launch is bit-reproducible per thread count. Each check is
/// written once here and instantiated by the test of every solver.
#pragma once

#include <cmath>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

#include "cpu/longrange/periodic_rocksalt.h"

namespace atv_test::longrange {

/// @brief Total electrostatic energy of an n³ rock-salt lattice of spacing
/// `d` from its Madelung constant: −½·N·M·k_C/d (lj units).
inline double nacl_madelung_energy(double d, int n) {
    const int N = n * n * n;
    return -0.5 * N * ATV::test::kMadelungNaCl
           * ATV::units::UnitSystem::lj().coulomb_constant() / d;
}

/// @brief Analytic forces of CoulLong + the reciprocal solver `make()` equal
/// −dE/dx by central differences (h = 1e-5) on a small asymmetric set of
/// charges, so every component is nonzero.
/// @param make Returns a fresh solver at alpha 0.45.
/// @param tol Absolute force tolerance.
template <class Make>
void expect_forces_match_finite_difference(Make make, double tol) {
    using namespace ATV;
    cpu::Frame frame(4);
    const double coords[4][3] = {
        {1.0, 1.0, 1.0}, {3.2, 1.4, 1.1}, {1.3, 3.1, 2.4}, {2.7, 2.2, 3.6}};
    const double q[4] = {0.6, -0.4, 0.5, -0.7};
    for (int i = 0; i < 4; ++i) {
        frame.span(kAtom_x)[i] = coords[i][0];
        frame.span(kAtom_y)[i] = coords[i][1];
        frame.span(kAtom_z)[i] = coords[i][2];
        frame.span(kAtom_charge)[i] = q[i];
        frame.span(kAtom_mass)[i] = 1.0;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_tag)[i] = i + 1;
    }
    // Every pair is nearer than any periodic image (max separation 3.33 Å,
    // nearest image > 5.4 Å), so the dense owner-only list is complete.
    frame.box = cpu::Box::cubic(8.0);
    cpu::md::PairList pairs;
    ATV::test::build_dense_halflist(frame, pairs);
    cpu::Context ctx;
    ctx.md.pair_list = &pairs;

    const double cutoff = 3.9;
    const double alpha = 0.45;
    auto run = [&]() {
        return ATV::test::electrostatic_energy(frame, ctx, alpha, cutoff,
                                               make());
    };
    auto force = [&](int a, int axis) {
        run();
        return axis == 0   ? frame.span(kAtom_fx)[a]
               : axis == 1 ? frame.span(kAtom_fy)[a]
                           : frame.span(kAtom_fz)[a];
    };
    auto energy_at = [&](int a, int axis, double delta) {
        auto pos = axis == 0   ? frame.span(kAtom_x)
                   : axis == 1 ? frame.span(kAtom_y)
                               : frame.span(kAtom_z);
        const double orig = pos[a];
        pos[a] = orig + delta;
        const double e = run();
        pos[a] = orig;
        return e;
    };

    const double h = 1e-5;
    for (int a = 0; a < 4; ++a)
        for (int axis = 0; axis < 3; ++axis) {
            const double f_analytic = force(a, axis);
            const double grad =
                (energy_at(a, axis, h) - energy_at(a, axis, -h)) / (2 * h);
            EXPECT_NEAR(f_analytic, -grad, tol)
                << "atom " << a << " axis " << axis << " F=" << f_analytic
                << " -dE=" << -grad;
        }
}

/// @brief The force and stress requests of a launch are independent: energy
/// is always written, forces and stress are added only when requested, and
/// what is added equals a full launch's contribution.
template <class Solver>
void expect_force_and_stress_requests_independent(Solver solver) {
    using namespace ATV;
    using ATV::test::make_rocksalt;
    using ATV::test::zero_force_energy_stress;
    SCOPED_TRACE(solver.name());
    auto f = make_rocksalt(2.82, 2);
    f.span(kAtom_x)[0] += 0.17;
    cpu::Context runtime;
    solver.build({runtime, f});
    zero_force_energy_stress(f);
    solver.launch({runtime, f, 0, 0});
    const auto baseline = f;
    ASSERT_GT(std::abs(f.span(kAtom_fx)[0]), 1e-5);
    for (bool forces : {false, true})
        for (bool stress : {false, true}) {
            zero_force_energy_stress(f);
            for (int i = 0; i < f.nlocal(); ++i)
                f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] =
                    f.span(kAtom_fz)[i] = 7;
            f.meta.get(kStress).fill(11);
            solver.launch({runtime, f, 0, 0, forces, stress});
            EXPECT_NEAR(f.meta.get(kEnergy), baseline.meta.get(kEnergy), 1e-12);
            for (int i = 0; i < f.nlocal(); ++i) {
                EXPECT_NEAR(f.span(kAtom_fx)[i],
                            7 + (forces ? baseline.span(kAtom_fx)[i] : 0),
                            1e-12);
                EXPECT_NEAR(f.span(kAtom_fy)[i],
                            7 + (forces ? baseline.span(kAtom_fy)[i] : 0),
                            1e-12);
                EXPECT_NEAR(f.span(kAtom_fz)[i],
                            7 + (forces ? baseline.span(kAtom_fz)[i] : 0),
                            1e-12);
            }
            for (int d = 0; d < 6; ++d)
                EXPECT_NEAR(f.meta.get(kStress)[d],
                            11 + (stress ? baseline.meta.get(kStress)[d] : 0),
                            1e-12);
        }
    solver.destroy({runtime, f});
}

/// @brief Trace of the reciprocal virial = −dE/d(ln scale) under an affine
/// rescale of the whole cell, for a neutral and a net-charged rock salt.
/// @param make_solver `make_solver(scale)` returns a solver whose mesh stays
///        fixed under the rescale (spacing scaled with the box).
template <class Make>
void expect_virial_trace_is_negative_affine_energy_derivative(
    Make make_solver) {
    using namespace ATV;
    using ATV::test::make_rocksalt;
    using ATV::test::zero_force_energy_stress;
    for (bool charged : {false, true}) {
        SCOPED_TRACE(charged ? "net charge" : "neutral");
        auto evaluate = [&](double scale, bool stress) {
            auto f = make_rocksalt(2.82 * scale, 2);
            f.span(kAtom_x)[0] += 0.17 * scale;
            if (charged)
                f.span(kAtom_charge)[0] += 0.4;
            auto solver = make_solver(scale);
            cpu::Context runtime;
            solver.build({runtime, f});
            zero_force_energy_stress(f);
            solver.launch({runtime, f, 0, 0, false, true});
            const double result = stress ? f.meta.get(kStress)[0]
                                               + f.meta.get(kStress)[1]
                                               + f.meta.get(kStress)[2]
                                         : f.meta.get(kEnergy);
            solver.destroy({runtime, f});
            return result;
        };
        const double h = 1e-5;
        const double derivative =
            -(evaluate(1 + h, false) - evaluate(1 - h, false)) / (2 * h);
        EXPECT_NEAR(evaluate(1, true), derivative, 2e-7);
    }
}

#ifdef _OPENMP
/// @brief Energy, virial and forces of one reciprocal launch.
struct KSpaceSnapshot {
    double energy = 0.0;
    double stress[6] = {};
    std::vector<double> f;

    bool operator==(const KSpaceSnapshot& o) const {
        for (int k = 0; k < 6; ++k)
            if (stress[k] != o.stress[k])
                return false;
        return energy == o.energy && f == o.f;
    }
};

/// @brief Repeated launches of one built reciprocal solver at OMP 1 / 4 / 8
/// agree bit for bit. (The energy / virial fold is thread-count independent
/// by construction; the FFT and so the forces follow FFTW's threaded plan.)
template <class Make>
void expect_launch_bit_reproducible_per_thread_count(Make make) {
    using namespace ATV;
    using ATV::test::make_rocksalt;
    using ATV::test::zero_force_energy_stress;
    const int saved = omp_get_max_threads();
    const int saved_dynamic = omp_get_dynamic();
    omp_set_dynamic(0);
    for (const int threads : {1, 4, 8}) {
        omp_set_num_threads(threads);
        cpu::Frame f = make_rocksalt(2.82, 8);
        // Break the lattice symmetry so no sum is trivially exact.
        for (int i = 0; i < f.nlocal(); ++i) {
            f.span(kAtom_x)[i] += 0.05 * std::sin(1.3 * i);
            f.span(kAtom_y)[i] += 0.05 * std::cos(0.7 * i);
            f.span(kAtom_z)[i] += 0.05 * std::sin(2.1 * i + 0.4);
        }
        cpu::Context ctx;
        auto recip = make();
        recip.build({ctx, f});
        std::vector<KSpaceSnapshot> runs;
        for (int rep = 0; rep < 4; ++rep) {
            zero_force_energy_stress(f);
            recip.launch({ctx, f, 0, 0, true, true});
            KSpaceSnapshot s;
            s.energy = f.meta.get(kEnergy);
            for (int k = 0; k < 6; ++k)
                s.stress[k] = f.meta.get(kStress)[k];
            for (int i = 0; i < f.nlocal(); ++i) {
                s.f.push_back(f.span(kAtom_fx)[i]);
                s.f.push_back(f.span(kAtom_fy)[i]);
                s.f.push_back(f.span(kAtom_fz)[i]);
            }
            runs.push_back(std::move(s));
        }
        recip.destroy({ctx, f});
        EXPECT_NE(runs[0].energy, 0.0);
        for (int rep = 1; rep < 4; ++rep)
            EXPECT_TRUE(runs[rep] == runs[0])
                << threads << " threads, repeat " << rep;
    }
    omp_set_num_threads(saved);
    omp_set_dynamic(saved_dynamic);
}
#endif

} // namespace atv_test::longrange
