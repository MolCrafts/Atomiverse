/// @file tests/cpu/semiempirical/gfn2_helpers.h
/// @brief Molecular reference data for the GFN2 tests.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "support/reference.h"

namespace atv_test::semiempirical::gfn2
{
struct Molecule
{
    std::string name;
    double energy{};
    std::vector<std::array<double, 8>> atoms; // Z, x, y, z, q, Fx, Fy, Fz

    void read(atv_test::Reference& in) { in(name, energy, atoms); }
};
} // namespace atv_test::semiempirical::gfn2
