/// @file tests/cpu/potentials/bonded_fd_helpers.h
/// @brief Finite-difference force check shared by the bonded styles' tests
///        (test_bond_harmonic.cpp, test_angle_harmonic.cpp,
///        test_dihedral_multi_harmonic.cpp, test_dihedral_charmm.cpp,
///        test_improper_harmonic.cpp).
///
/// For a perturbed C4 backbone (so every kernel sees a non-trivial geometry),
/// the analytic force a bonded style writes in `launch()` is compared against
/// a central-difference gradient of the same style's energy. A mismatch
/// pinpoints which kernel's force formula is bad.
#pragma once

#include <functional>
#include <string>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_test {
namespace potentials {

/// @brief Four-atom backbone with one bond chain, two angles, one dihedral
///        and one improper, in an off-trans geometry (cos φ != -1,
///        sin φ != 0).
inline ATV::cpu::Frame make_perturbed_butane() {
    using namespace ATV;
    cpu::Frame frame(4);
    frame.span(kAtom_x)[0] = 0.0;
    frame.span(kAtom_y)[0] = 0.0;
    frame.span(kAtom_z)[0] = 0.0;
    frame.span(kAtom_x)[1] = 1.5;
    frame.span(kAtom_y)[1] = 0.0;
    frame.span(kAtom_z)[1] = 0.0;
    frame.span(kAtom_x)[2] = 2.1;
    frame.span(kAtom_y)[2] = 1.3;
    frame.span(kAtom_z)[2] = 0.0;
    frame.span(kAtom_x)[3] = 3.5;
    frame.span(kAtom_y)[3] = 1.1;
    frame.span(kAtom_z)[3] = 0.4;
    for (int i = 0; i < 4; ++i) {
        frame.span(kAtom_mass)[i] = 14.0;
        frame.span(kAtom_type)[i] = 0;
    }
    frame.box = cpu::Box::cubic(50.0);

    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    for (int k = 0; k < 3; ++k) {
        frame.add_bond(k, k + 1, 0);
    }
    for (int k = 0; k < 2; ++k) {
        frame.add_angle(k, k + 1, k + 2, 0);
    }
    frame.add_dihedral(0, 1, 2, 3, 0);
    frame.add_improper(0, 1, 2, 3, 0);
    frame.build_special_list();
    return frame;
}

/// @brief Analytic force on atom `atom_idx`, axis `axis` (0=x, 1=y, 2=z),
///        after running `launch` on a freshly-zeroed-force copy of `frame`.
inline double analytic_force(ATV::cpu::Frame frame,
                             std::function<void(ATV::cpu::Frame&)> launch,
                             int atom_idx, int axis) {
    using namespace ATV;
    for (int i = 0; i < frame.nlocal(); ++i) {
        frame.span(kAtom_fx)[i] = 0;
        frame.span(kAtom_fy)[i] = 0;
        frame.span(kAtom_fz)[i] = 0;
    }
    frame.meta.get(kEnergy) = 0;
    launch(frame);
    if (axis == 0)
        return frame.span(kAtom_fx)[atom_idx];
    if (axis == 1)
        return frame.span(kAtom_fy)[atom_idx];
    return frame.span(kAtom_fz)[atom_idx];
}

/// @brief Central-difference estimate of dE/dx[atom, axis].
inline double fd_gradient(ATV::cpu::Frame frame,
                          std::function<void(ATV::cpu::Frame&)> launch,
                          int atom_idx, int axis, double h) {
    using namespace ATV;
    auto eval = [&](cpu::Frame& f) {
        for (int i = 0; i < f.nlocal(); ++i) {
            f.span(kAtom_fx)[i] = 0;
            f.span(kAtom_fy)[i] = 0;
            f.span(kAtom_fz)[i] = 0;
        }
        f.meta.get(kEnergy) = 0;
        launch(f);
        return f.meta.get(kEnergy);
    };
    auto pos = (axis == 0)   ? frame.span(kAtom_x)
               : (axis == 1) ? frame.span(kAtom_y)
                             : frame.span(kAtom_z);
    const double orig = pos[atom_idx];
    pos[atom_idx] = orig + h;
    const double e_plus = eval(frame);
    pos[atom_idx] = orig - h;
    const double e_minus = eval(frame);
    pos[atom_idx] = orig;
    return (e_plus - e_minus) / (2.0 * h);
}

/// @brief Every Cartesian force component of the style that `make()` builds
///        equals minus the central-difference gradient of its energy on
///        `make_perturbed_butane()`, within `tol`.
template <class Make>
void expect_force_matches_energy_gradient(const std::string& label, Make make,
                                          double tol) {
    using namespace ATV;
    auto launch = [&make](cpu::Frame& f) {
        cpu::Context ctx;
        cpu::BuildContext bctx{ctx, f};
        cpu::LaunchContext lctx{ctx, f, 0, 0};
        auto c = make();
        c.build(bctx);
        c.launch(lctx);
        c.destroy({ctx, f});
    };
    auto frame = make_perturbed_butane();
    const double h = 1.0e-4;
    for (int a = 0; a < frame.nlocal(); ++a) {
        for (int d = 0; d < 3; ++d) {
            const double f_analytic = analytic_force(frame, launch, a, d);
            const double grad = fd_gradient(frame, launch, a, d, h);
            // Analytic force = -grad; compare.
            EXPECT_NEAR(f_analytic, -grad, tol)
                << label << " atom " << a << " axis " << d
                << "  analytic=" << f_analytic << "  -grad=" << -grad;
        }
    }
}

} // namespace potentials
} // namespace atv_test
