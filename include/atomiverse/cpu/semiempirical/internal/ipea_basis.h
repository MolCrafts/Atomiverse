#pragma once

#include <array>
#include <vector>

#include "atomiverse/cpu/semiempirical/basis_data/ipea_tables.h"

namespace ATV::cpu::semiempirical::internal {

// Geometry-independent contractions and interatomic Hückel factors, indexed
// by element table row and local shell. H leaves its third slot unused.
struct IpeaBasis {
    struct Primitive {
        double a; // Gaussian exponent [Bohr^-2]
        double c; // contraction coefficient including normalization
    };
    static constexpr int stride = std::size(basis_data::kIpeaElements[0].ang);
    static constexpr int slots = stride * basis_data::kIpeaNElements;
    std::array<std::vector<Primitive>, slots> primitives;
    std::array<std::array<double, slots>, slots> scale{};

    IpeaBasis();
    static const basis_data::IpeaElement& element_row(int z);
};

} // namespace ATV::cpu::semiempirical::internal
