#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include <array>
#include <memory>
#include <span>
#include <vector>

namespace ATV::cpu::scf
{
namespace internal
{
struct XDMInput;
struct XDMQuadrature;
} // namespace internal

/// @brief Isolated two-body XDM(BJ) for neutral restricted H/O molecules.
class XDM
{
  public:
    /// @brief Caller-supplied neutral atom data in atomic units.
    struct Reference
    {
        int z{};         ///< Atomic number.
        double volume{}; ///< Free volume [Bohr³].
        double alpha{};  ///< Free polarizability [Bohr³].
        /// Cubics for r²ρ⁰ in ascending powers of q-i/N, q=r/(r+Z^(-1/3)).
        /// N uniform intervals, i=0,...,N-1. Radius is in Bohr.
        std::vector<std::array<double, 4>> spline;
    };
    /// @brief Squared moments [Bohr², Bohr⁴, Bohr⁶], volume and alpha [Bohr³], population [e].
    struct Atom
    {
        double m1, m2, m3, volume, alpha, population;
    };
    /// @brief Dispersion coefficients [Ha Bohr^n] and damped radius [Bohr].
    struct Pair
    {
        double c6, c8, c10, radius;
    };

    /// @brief Use tabulated neutral H/O densities and PBE free volumes.
    /// @param basis STO-3G orbital basis.
    /// @param a1 BJ scale (dimensionless).
    /// @param a2 BJ offset [Å].
    XDM(BasisSet basis, double a1, double a2);
    /// @brief Set up the molecular correction.
    /// @param basis STO-3G orbital basis.
    /// @param a1 BJ scale (dimensionless).
    /// @param a2 BJ offset [Å].
    /// @param references One neutral reference per element.
    XDM(BasisSet basis, double a1, double a2, std::vector<Reference> references);
    /// @brief Orbital basis. @return Basis selected at construction.
    [[nodiscard]] BasisSet basis() const { return basis_; }
    /// @brief BJ damping scale. @return Dimensionless slope.
    [[nodiscard]] double a1() const { return a1_; }
    /// @brief BJ damping offset. @return Offset in Å.
    [[nodiscard]] double a2() const { return a2_; }
    /// @brief Evaluate the correction and replace the diagnostics.
    /// @param frame Isolated geometry [Å] and atomic numbers.
    /// @param determinant Matched restricted orbitals in Atomiverse AO order.
    /// @return Correction energy [Ha].
    double calc_energy(const Frame& frame, const SlaterDeterminant& determinant);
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
    /// Sets the polarizabilities and keeps the atoms and forces.
    double pair_energy_(std::vector<Atom> atoms, const internal::XDMInput& input,
                        const internal::XDMQuadrature& quadrature);

    BasisSet basis_;
    double a1_, a2_;
    std::shared_ptr<const std::vector<Reference>> references_;
    std::vector<Atom> atoms_;
    std::vector<std::array<double, 3>> forces_;
};
} // namespace ATV::cpu::scf
