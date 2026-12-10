/// @file tests/cpu/potentials/energy_term_helpers.h
/// @brief Per-term energy bookkeeping check shared by the bonded styles'
///        tests (test_bond_harmonic.cpp, test_angle_harmonic.cpp,
///        test_dihedral_multi_harmonic.cpp).
///
/// The thermo schema's invariant `energy ≈ Σ per-term energies` holds because
/// every evaluator writes `+= energy_total` and `+= energy_<term>` on the
/// same line. Each bonded style is checked on its own here: one launch on a
/// four-atom PE-like fragment books all of its energy, non-zero, to its own
/// term. (Pair styles are checked the same way by `run_style` in
/// `pair_virial_helpers.h`.)
#pragma once

#include <cmath>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_test {
namespace potentials {

/// @brief A 4-atom PE-like fragment (one bond 0-1, one angle 0-1-2, one
///        dihedral 0-1-2-3, plus two well-separated extra atoms). Geometry is
///        hand-tuned so every bonded style contributes a non-zero energy —
///        bond stretched off equilibrium, angle off 109.5°, dihedral off
///        cosφ=1.
inline ATV::cpu::Frame make_pe_fragment() {
    using namespace ATV;
    cpu::Frame f(6);
    // Linear chain 0-1-2-3 stretched along x with mild zig.
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 1.6;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    f.span(kAtom_x)[2] = 2.8;
    f.span(kAtom_y)[2] = 1.2;
    f.span(kAtom_z)[2] = 0.0;
    f.span(kAtom_x)[3] = 4.2;
    f.span(kAtom_y)[3] = 1.5;
    f.span(kAtom_z)[3] = 0.6;
    // Two extra atoms outside the bonded set.
    f.span(kAtom_x)[4] = 6.0;
    f.span(kAtom_y)[4] = 0.0;
    f.span(kAtom_z)[4] = 0.0;
    f.span(kAtom_x)[5] = 7.0;
    f.span(kAtom_y)[5] = 0.0;
    f.span(kAtom_z)[5] = 0.0;
    for (int i = 0; i < 6; ++i) {
        f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0.0;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0.0;
        f.span(kAtom_mass)[i] = 14.0; // UA CH₂
        f.span(kAtom_type)[i] = 0;
    }
    f.box = cpu::Box::cubic(40.0); // large box -> no PBC interference

    // In the per-atom topology the force kernels actually read.
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    f.add_bond(0, 1, 0);
    f.add_angle(0, 1, 2, 0);
    f.add_dihedral(0, 1, 2, 3, 0);
    f.build_special_list();
    return f;
}

/// @brief One launch of `component` on `make_pe_fragment()` books its whole,
///        non-zero energy to `term`: `energy == energy_<term>` to FP-strict
///        tolerance (the two are written on the same line).
template <class Component, class Key>
void expect_energy_booked_to_term(Component& component, const Key& term) {
    using namespace ATV;
    cpu::Frame frame = make_pe_fragment();
    frame.meta.get(kEnergy) = 0;
    frame.meta.get(term) = 0;
    cpu::Context ctx;
    component.build({ctx, frame});
    component.launch({ctx, frame, 0, 0});
    component.destroy({ctx, frame});
    EXPECT_NEAR(frame.meta.get(kEnergy), frame.meta.get(term),
                std::fabs(frame.meta.get(kEnergy)) * 1e-12 + 1e-15);
    EXPECT_NE(frame.meta.get(term), 0.0);
}

} // namespace potentials
} // namespace atv_test
