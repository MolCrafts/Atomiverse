/// @file tests/cpu/semiempirical/dftb2_helpers.h
/// @brief Molecule and method shared by the unit tests of DFTB2.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace atv_test::semiempirical
{

inline ATV::cpu::Frame make_o2(double r = 1.21)
{
    using namespace ATV;
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = f.span(kAtom_atomic_number)[1] = 8;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = r;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = 0.0;
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_mass)[i] = 15.999;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    f.box = cpu::Box::cubic(30.0);
    f.meta.get(kEnergy) = 0;
    return f;
}

/// @brief `d` limited to one SCC cycle. Two equal atoms have no charge transfer,
///        so the first cycle is already the solution.
inline ATV::cpu::semiempirical::DFTB2 one_cycle(ATV::cpu::semiempirical::DFTB2 d)
{
    d.set_max_iter(1);
    return d;
}

} // namespace atv_test::semiempirical
