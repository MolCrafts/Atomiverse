#pragma once
#include "atomiverse/cpu/scf/xdm.h"

namespace ATV::cuda::scf
{
/// @brief FP64 isolated XDM(BJ) for supplied restricted H/O orbitals.
class XDM
{
  public:
    using Reference = cpu::scf::XDM::Reference;
    using Atom = cpu::scf::XDM::Atom;
    using Pair = cpu::scf::XDM::Pair;
    /// @brief Set up the molecular correction.
    /// @param basis STO-3G orbital basis.
    /// @param a1 BJ scale (dimensionless).
    /// @param a2 BJ offset [Å].
    /// @param references One neutral reference per element.
    XDM(cpu::scf::BasisSet basis, double a1, double a2, std::vector<Reference> references);
    /// @brief Evaluate the correction and replace the diagnostics.
    /// @param frame Isolated geometry [Å] and atomic numbers.
    /// @param determinant Matched restricted orbitals in Atomiverse AO order.
    /// @return Correction energy [Ha].
    double calc_energy(const cpu::Frame& frame, const cpu::scf::SlaterDeterminant& determinant);
    /// @brief Integrated atomic properties. @return Frame-ordered diagnostics.
    [[nodiscard]] std::span<const Atom> atoms() const { return atoms_; }
    /// @brief Explicit forces holding moments and damping fixed. @return Ha/Bohr.
    [[nodiscard]] std::span<const std::array<double, 3>> forces() const { return forces_; }
    /// @brief Compute a pair on demand, including diagonal terms.
    /// @param i First Frame row.
    /// @param j Second Frame row.
    /// @return Pair coefficients and damping radius in atomic units.
    [[nodiscard]] Pair pair(std::size_t i, std::size_t j) const;

  private:
    cpu::scf::BasisSet basis_;
    double a1_, a2_;
    std::vector<Reference> references_;
    std::vector<Atom> atoms_;
    std::vector<std::array<double, 3>> forces_;
};
} // namespace ATV::cuda::scf
