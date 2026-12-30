/// @file
/// @brief Nuclear and cell derivatives for the periodic Gaussian basis.
#pragma once
#include "atomiverse/cpu/scf/native_integrals.h"
#include <array>
#include <complex>
#include <span>
#include <vector>

namespace ATV::cpu::scf::internal
{
/// @brief Bra derivatives (first three entries) or symmetric strain derivatives.
struct BlochDerivative
{
    std::array<std::complex<double>, 6> overlap{}, kinetic{};
};

/// @brief Bloch sums of dS and dT [1/Bohr, Ha/Bohr], row major.
std::vector<BlochDerivative> bloch_derivatives(const std::vector<native::Shell>& shells,
                                               std::span<const std::array<double, 3>> images,
                                               const std::array<double, 3>& kpt, bool strain = false);

/// @brief Add twice the real bra trace of D dT − (D F D / filling) dS to the gradient [Ha/Bohr].
void contract_bloch(std::span<const BlochDerivative> derivatives, std::span<const int> owner,
                    std::span<const std::complex<double>> density, std::span<const std::complex<double>> fock,
                    double filling, int nk, std::span<double> gradient, bool strain = false);
} // namespace ATV::cpu::scf::internal
