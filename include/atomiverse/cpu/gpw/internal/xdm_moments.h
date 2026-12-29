#pragma once

#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"

namespace ATV::cpu::gpw::internal
{
// One monomial times a Gaussian whose value and exponent are already known.
std::array<double, 5> xdm_panel(std::array<int, 3> powers, std::array<double, 3> delta, double alpha, double gaussian,
                                double max_coefficient);

scf::XDM::Pair xdm_pair(std::span<const scf::XDM::Atom> atoms, std::size_t i, std::size_t j);

// The first occupied columns of C define the restricted valence determinant.
// Populate the XDM diagnostics and return the correction in Ha.
double xdm_energy(const GpwGeometry& geometry, const linalg::RealMatrix& C, int occupied,
                  std::span<const dispersion::XDMReference> references, GpwResult& result);
} // namespace ATV::cpu::gpw::internal
