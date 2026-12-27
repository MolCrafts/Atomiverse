/// @file cpu/gpw/internal/periodic_d2.h
/// @brief Geometry-only Quickstep D2 correction.
#pragma once

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"

namespace ATV::cpu::gpw::internal {

/// @brief Orthorhombic GPW search geometry in Å for both backends.
struct D2Geometry {
    D2Geometry(const Frame& frame, double cutoff_bohr, double epsilon);
    Vec3 lengths;
    std::vector<Vec3> positions, shifts;
    double width;
};

/// @brief Explicit image rows for the positive GPW translation half.
struct D2Images {
    struct Image {
        int atom;
        int shift;
    };
    D2Images(const Frame& frame, double cutoff);
    D2Geometry geometry;
    std::vector<Image> rows;
    md::PairList list;
};

/// @brief Reject nonfinite GPW corrections before either backend publishes them.
void validate_d2(const pw::internal::DispersionTerm& term);

/// @brief Sum explicit periodic images, ignoring r <= 0.001 Bohr as in CP2K.
/// @param frame Orthorhombic periodic geometry [Å].
/// @param model D2 with effective pair cutoff [Bohr], twice CP2K R_CUTOFF.
/// @return Energy, forces and virial in atomic units.
pw::internal::DispersionTerm periodic_d2(const Frame& frame,
                                         const ATV::pw::D2& model);

} // namespace ATV::cpu::gpw::internal
