/// @file tests/cpu/scf/mean_field_helpers.h
/// @brief Molecules and methods shared by the unit tests of `MeanFieldMethod`.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/xc/xc_functional.h"

namespace atv_test::scf
{

/// @brief Water (10 electrons), Å.
inline ATV::cpu::Frame make_water()
{
    using namespace ATV;
    cpu::Frame f(3);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.7572;
    f.span(kAtom_x)[2] = -0.7572;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_y)[2] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = -0.5860;
    f.span(kAtom_z)[2] = -0.5860;
    f.span(kAtom_atomic_number)[0] = 8;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_atomic_number)[2] = 1;
    f.span(kAtom_mass)[0] = 15.999;
    f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_mass)[2] = 1.008;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

/// @brief H2O frame (experimental-ish geometry, Å).
inline ATV::cpu::Frame make_h2o()
{
    using namespace ATV;
    cpu::Frame frame(3);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_x)[0] = 0.0;
    frame.span(kAtom_y)[0] = 0.0;
    frame.span(kAtom_z)[0] = 0.1173;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_x)[1] = 0.0;
    frame.span(kAtom_y)[1] = 0.7572;
    frame.span(kAtom_z)[1] = -0.4692;
    frame.span(kAtom_atomic_number)[2] = 1;
    frame.span(kAtom_x)[2] = 0.0;
    frame.span(kAtom_y)[2] = -0.7572;
    frame.span(kAtom_z)[2] = -0.4692;
    frame.box = cpu::Box::cubic(100.0);
    return frame;
}

/// @brief H2 along z (Z = 1, box 20 Å).
/// @param bond H–H separation [Å].
inline ATV::cpu::Frame make_h2_frame(double bond = 0.74)
{
    using namespace ATV;
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_z)[1] = bond;
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_mass)[0] = 1.008;
    f.span(kAtom_mass)[1] = 1.008;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(20.0);
    return f;
}

/// @brief Visit one instance of every mean-field method on neutral water.
template <typename Visit>
void for_each_method(Visit&& visit)
{
    using namespace ATV;
    using namespace ATV::cpu::scf;
    constexpr auto basis = BasisSet::STO3G;
    using cpu::xc::XCType;
    visit(RHF{basis});
    visit(UHF{basis, 6, 4});
    visit(ROHF{basis, 6, 4});
    visit(GHF{basis, 10});
    visit(RKS{basis, XCType::LSDA});
    visit(UKS{basis, 6, 4, XCType::LSDA});
    visit(ROKS{basis, 6, 4, XCType::LSDA});
}

} // namespace atv_test::scf
