/// @brief Kinetically balanced Coulomb pairs and stationary point-nucleus derivatives.
#pragma once
#include "atomiverse/cpu/scf/internal/complex_ghf.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"

namespace ATV::cpu::scf::internal
{
/// Separate terms for fixed-density contractions, in Hartree/Bohr.
/// The positive metric contribution is subtracted from the Hamiltonian derivative.
struct DhfGradient
{
    RealMatrix core, metric, coulomb_exchange, nuclear;
    DhfGradient(const IntegralView& ints, const ComplexMatrix& density, const ComplexMatrix& weighted);
};
} // namespace ATV::cpu::scf::internal
