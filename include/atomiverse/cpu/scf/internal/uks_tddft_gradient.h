/// @file
/// @brief Pure spin-conserving linear response and its orbital adjoint.
#pragma once

#include <array>

#include "atomiverse/cpu/scf/grid.h"
#include "atomiverse/cpu/scf/internal/unrestricted_casida.h"

namespace ATV::cpu::scf::internal
{
class ExactJK;

/// Derivatives of volume energy in atomic units. Spin indices are symmetric.
struct LsdaDerivatives
{
    double energy;
    std::array<double, 2> v;
    std::array<double, 3> f; // aa, ab, bb
    std::array<double, 4> k; // aaa, aab, abb, bbb
};

LsdaDerivatives lsda_derivatives(double alpha, double beta);

/// M = sqrt(gap) H sqrt(gap), H = A+B. One diagonalization supplies
/// both the full response amplitudes and the static adjoint.
class LsdaSpectrum
{
  public:
    LsdaSpectrum(const RealMatrix& a, const std::vector<double>& gaps);
    /// Return only amplitudes so an incomplete spectrum cannot reach the force adjoint.
    [[nodiscard]] static TDHFPack::Roots lowest_roots(const RealMatrix& a, const std::vector<double>& gaps, int count);
    [[nodiscard]] TDHFPack::Roots roots(int count) const;
    [[nodiscard]] RealVector adjoint(const RealVector& b) const;
    void require_isolated(int state) const;

  private:
    LsdaSpectrum(const RealMatrix& a, const std::vector<double>& gaps, int count);
    RealMatrix h_;
    RealMatrix modes_;
    RealVector scale_;
    RealVector squared_;
};

std::vector<double> uks_tddft_forces(const IntegralView& pack, const ExactJK& jk, const SlaterDeterminant& det,
                                     const UnrestrictedCasida& w, const MolecularGrid& grid, GridLevel level,
                                     int state);
} // namespace ATV::cpu::scf::internal
