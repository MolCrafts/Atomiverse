#pragma once
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/potentials/class2/angle_class2.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"
#include "bonded_derivatives.h"
#include <gtest/gtest.h>

using namespace ATV;
namespace ATV::test
{
using Positions = std::array<Vec3, 3>;
const Positions points{Vec3{-0.7, 0.2, 0.9}, Vec3{0.1, 0.5, -0.2}, Vec3{1.3, 1.1, 0.5}};
const std::array<TagInt, 3> tags{91, 17, 48};

inline cpu::Frame molecule()
{
    cpu::Frame f(3);
    f.box = cpu::Box::cubic(12);
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_tag)[i] = tags[i];
        // Store the first leg across a periodic boundary.
        f.span(kAtom_x)[i] = points[i].x() + (i == 0 ? 12 : 0);
        f.span(kAtom_y)[i] = points[i].y();
        f.span(kAtom_z)[i] = points[i].z();
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 3);
    return f;
}

} // namespace ATV::test
