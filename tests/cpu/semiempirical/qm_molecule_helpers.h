/// @file tests/cpu/semiempirical/qm_molecule_helpers.h
/// @brief Small gas-phase molecules and the checks shared by the
///        tight-binding methods (GFN0, GFN1, GFN2, IPEA): analytic force vs
///        a central finite difference of the energy, zero net force, the
///        unsupported-element refusal of `launch()` and SCC convergence on
///        water, plus a message-checking throw expectation used by the DFTB
///        tests. Each method calls these from its own test file.
#pragma once

#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_test::semiempirical {

using ATV::cpu::Frame;

/// Slightly off-equilibrium water (Å), forces and energy zeroed.
inline Frame make_water() {
    using namespace ATV;
    Frame f(3);
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_x)[1] = 0.96;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    f.span(kAtom_atomic_number)[2] = 1;
    f.span(kAtom_x)[2] = -0.24;
    f.span(kAtom_y)[2] = 0.93;
    f.span(kAtom_z)[2] = 0.0;
    for (int i = 0; i < 3; ++i) {
        f.span(kAtom_mass)[i] = (i == 0) ? 15.999 : 1.008;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

/// `make_water()` with the first O–H stretched to 1.10 Å so |F| ≠ 0.
inline Frame make_stretched_water() {
    Frame f = make_water();
    f.span(ATV::kAtom_x)[1] = 1.10;
    return f;
}

/// H2 along x at bond length `r` (Å).
inline Frame make_h2(double r = 0.74) {
    using namespace ATV;
    Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = r;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0;
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    return f;
}

/// Tetrahedral methane, C–H 1.09 Å.
inline Frame make_ch4() {
    using namespace ATV;
    Frame f(5);
    f.span(kAtom_atomic_number)[0] = 6;
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    const double s = 1.09 / std::sqrt(3.0);
    const double hpos[4][3] = {
        {s, s, s}, {s, -s, -s}, {-s, s, -s}, {-s, -s, s}};
    for (int i = 0; i < 4; ++i) {
        f.span(kAtom_atomic_number)[i + 1] = 1;
        f.span(kAtom_x)[i + 1] = hpos[i][0];
        f.span(kAtom_y)[i + 1] = hpos[i][1];
        f.span(kAtom_z)[i + 1] = hpos[i][2];
    }
    for (int i = 0; i < 5; ++i) {
        f.span(kAtom_mass)[i] = (i == 0) ? 12.011 : 1.008;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

/// One fluorine atom (outside the H/C/N/O foothold of the xTB tables).
inline Frame make_fluorine_atom() {
    using namespace ATV;
    Frame f(1);
    f.span(kAtom_atomic_number)[0] = 9;
    f.span(kAtom_x)[0] = f.span(kAtom_y)[0] = f.span(kAtom_z)[0] = 0;
    f.span(kAtom_mass)[0] = 19.0;
    f.span(kAtom_tag)[0] = 1;
    f.box = cpu::Box::cubic(20.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

/// `fn()` throws `Ex` whose message contains every needle.
template <typename Ex, typename Fn>
void expect_throw_has(Fn&& fn, std::initializer_list<const char*> needles) {
    try {
        fn();
        ADD_FAILURE() << "expected an exception that was not thrown";
    } catch (const Ex& e) {
        const std::string msg(e.what());
        for (const char* n : needles)
            EXPECT_NE(msg.find(n), std::string::npos) << msg;
    }
}

/// `launch()` on a fluorine atom throws `std::runtime_error` whose message
/// contains every fragment.
template <class Method>
void expect_launch_rejects_fluorine(
    Method& method, std::initializer_list<const char*> fragments) {
    Frame f = make_fluorine_atom();
    ATV::cpu::Context ctx;
    method.build({ctx, f});
    try {
        method.launch({ctx, f, 0, 0});
        ADD_FAILURE() << "expected throw for unsupported Z";
    } catch (const std::runtime_error& e) {
        const std::string msg(e.what());
        for (const char* fragment : fragments)
            EXPECT_NE(msg.find(fragment), std::string::npos) << msg;
    }
}

/// Analytic x-force on atom 0 and y-force on atom 1 match a central
/// difference (step 1e-4 Å) of energy-only launches; the two components must
/// together exceed `min_force` so the comparison is not trivially zero.
template <class Method>
void expect_force_matches_central_fd(Frame (*make)(), double min_force,
                                     double tol) {
    using namespace ATV;
    Frame f = make();
    cpu::Context ctx;
    Method method;
    method.with_forces = true;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    const double fx0 = static_cast<double>(f.span(kAtom_fx)[0]);
    const double fy1 = static_cast<double>(f.span(kAtom_fy)[1]);
    EXPECT_GT(std::fabs(fx0) + std::fabs(fy1), min_force);

    auto energy_only = [](Frame g) {
        g.meta.get(kEnergy) = 0;
        for (int i = 0; i < g.nlocal(); ++i)
            g.span(kAtom_fx)[i] = g.span(kAtom_fy)[i] = g.span(kAtom_fz)[i] = 0;
        cpu::Context c;
        Method m;
        m.with_forces = false;
        m.build({c, g});
        m.launch({c, g, 0, 0});
        return g.meta.get(kEnergy);
    };
    auto fd = [&](int atom, int k, double h) {
        auto shifted = [&](double s) {
            Frame g = make();
            StorageReal* col = (k == 0)   ? g.span(kAtom_x)
                               : (k == 1) ? g.span(kAtom_y)
                                          : g.span(kAtom_z);
            col[atom] += static_cast<StorageReal>(s);
            return energy_only(g);
        };
        return -(shifted(h) - shifted(-h)) / (2.0 * h);
    };
    constexpr double h = 1.0e-4;
    EXPECT_NEAR(fx0, fd(0, 0, h), tol);
    EXPECT_NEAR(fy1, fd(1, 1, h), tol);
}

/// The analytic forces of one launch sum to zero (1e-10) in every direction.
template <class Method>
void expect_net_force_zero(Frame (*make)()) {
    using namespace ATV;
    Frame f = make();
    cpu::Context ctx;
    Method method;
    method.with_forces = true;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    double net[3] = {0, 0, 0};
    for (int i = 0; i < f.nlocal(); ++i) {
        net[0] += static_cast<double>(f.span(kAtom_fx)[i]);
        net[1] += static_cast<double>(f.span(kAtom_fy)[i]);
        net[2] += static_cast<double>(f.span(kAtom_fz)[i]);
    }
    EXPECT_NEAR(net[0], 0.0, 1e-10);
    EXPECT_NEAR(net[1], 0.0, 1e-10);
    EXPECT_NEAR(net[2], 0.0, 1e-10);
}

/// An energy-only launch on water (scc_tol 1e-8) publishes a finite energy
/// of magnitude above 1 and reports a converged SCC.
template <class Method>
void expect_scc_converges_on_water(Method& method) {
    using namespace ATV;
    Frame f = make_water();
    cpu::Context ctx;
    method.with_forces = false;
    method.scc_tol = 1e-8;
    method.build({ctx, f});
    method.launch({ctx, f, 0, 0});
    const double e = f.meta.get(kEnergy);
    EXPECT_TRUE(std::isfinite(e));
    EXPECT_GT(std::fabs(e), 1.0);
    EXPECT_LT(method.last_scc_residual(), method.scc_tol);
    EXPECT_GT(method.last_scc_iterations(), 0);
}

} // namespace atv_test::semiempirical
