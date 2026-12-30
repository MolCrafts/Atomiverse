#pragma once

#include "atomiverse/cpu/linalg/matrix.h"
#include <span>
#include <vector>

namespace ATV::cpu::pw::internal
{
/// Symmetric orthogonalization on the complete atomic basis at one k point.
/// The basis is borrowed, with G contiguous. Reuse the factorization for both spins.
class LowdinProjection
{
  public:
    LowdinProjection(std::span<const std::complex<double>> basis, int modes, int orbitals);
    /// Squared overlaps in band-major order, with orbitals contiguous.
    void weights(std::span<const std::complex<double>> bands, std::span<double> output);

  private:
    std::span<const std::complex<double>> basis_;
    int modes_;
    int orbitals_;
    linalg::CplxMatrix vectors_;
    std::vector<double> inverse_roots_;
    std::vector<std::complex<double>> amplitudes_;
    std::vector<std::complex<double>> rotated_;
};
} // namespace ATV::cpu::pw::internal
