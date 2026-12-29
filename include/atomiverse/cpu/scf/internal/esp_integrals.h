#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/native_integrals.h"
#include <array>
#include <span>
#include <vector>

namespace ATV::cpu::scf::internal
{
/// Contract a spin-summed density against negative unit-probe integrals.
/// Probe coordinates are in Angstrom, shell centers in Bohr, result in Hartree/e.
std::vector<double> electronic_potential(std::span<const native::ShellBlock> blocks, RealMatrix density,
                                         const xt::xtensor<double, 2>* c2s,
                                         std::span<const std::array<double, 3>> probes);
} // namespace ATV::cpu::scf::internal
