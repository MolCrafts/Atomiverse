/// @file cpu/scf/response.h
/// @brief CPHF response attached beside a mean-field method.
///
/// Response properties are functions of a converged mean field, not members of
/// the SCF class: `Stability<RHF>`, `TDA<RHF>` (`tdhf.h`) and `Hessian<RHF>`.
/// Static polarizability is the electric-field instance of the same
/// coupled-perturbed solver (`¹(A+B) U^F = −r^{vo}`).
///
/// `MeanFieldMethod` keeps `calc_energy` / `calc_forces` only.
#pragma once

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/vibration/hessian_result.h"

namespace ATV::cpu::scf
{

struct SCFInitialGuess;
class ROHF;
class UHF;

/// @brief Nuclear Hessian of a mean-field or correlated method.
///
/// `run` drives a fresh SCF. RHF and UHF solve nuclear CPHF with Cartesian
/// or real spherical all-electron AOs, without RI. RHF includes the first
/// and second derivatives of the contracted spin-free X2C-1e core when
/// selected. UHF requires a nonrelativistic core. The nuclear axes
/// always follow atom-major Cartesian xyz order. Stationary all-electron
/// UKS with built-in LSDA, Cartesian functions, direct Coulomb and no
/// additional interactions solves coupled spin response including moving-grid
/// derivatives by default. Other supported UKS references, RKS and ROHF
/// differentiate analytic forces by central differences. For `MP2<RHF>`
/// and `MP2<UHF>`, central differences of all-electron Cartesian MP2 forces
/// use a fresh vacuum reference at each displacement (±1e-4 Bohr). UHF reuses
/// both central spin densities as guesses at fixed spin populations.
/// Unlike the UMP2 energy, the Hessian requires a virtual orbital in each
/// spin channel.
/// Active continuum solvation is
/// rejected before the reference SCF. The bound method retains the undisplaced
/// solution and publishes its correlated energy in Frame units. No mass
/// weighting is applied.
/// @tparam Method `RHF`, `UHF`, `RKS`, `UKS`, `ROHF`, `MP2<RHF>`, or `MP2<UHF>`.
template <typename Method>
class Hessian
{
  public:
    /// @brief Bind a method. The method must outlive `*this`.
    /// @param mf Method (not copied).
    /// @param grid_response For analytic UKS LSDA, include point and weight
    ///        derivatives. Other methods require the default (true).
    explicit Hessian(Method& mf, bool grid_response = true);

    /// @brief Report the grid response requested at construction.
    /// @return True by default, false for a fixed quadrature in analytic UKS LSDA.
    [[nodiscard]] bool grid_response() const noexcept { return grid_response_; }

    /// @brief Nuclear Hessian [eV/Å²]. RHF also fills the atomic polar tensor.
    /// @param frame Geometry and output energy (`kEnergy`) in Frame units.
    /// @param guess Optional density guess for the reference SCF (UHF/UKS
    ///        multi-minima). Ignored by callers that pass nullptr.
    /// @throws std::runtime_error for failed UHF convergence, a nonfinite
    /// result, a coupled residual norm above 1e-12 * max(1, norm(rhs))
    /// or asymmetry above 1e-6 Hartree/Bohr² before averaging.
    /// @return Symmetric `[3N, 3N]` Hessian. Frequency fields stay empty.
    vib::HessianResult run(Frame& frame, const SCFInitialGuess* guess = nullptr);

  private:
    Method* mf_ = nullptr;
    bool grid_response_;
};

/// @brief Static dipole polarizability of a converged RHF or UHF reference.
///
/// For UHF use a stable, integer-occupation, all-electron vacuum reference
/// with exact Coulomb and exchange and no applied field. Call
/// `mf.calc_energy` first. `run` solves the three electric-field CPHF responses
/// and returns α_ab = ∂μ_a/∂F_b [a.u.].
/// @tparam Method Concrete mean-field type. Instantiated for `RHF` and `UHF`.
template <typename Method>
class Polarizability
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    explicit Polarizability(Method& mf);

    /// @brief Static polarizability of the most recent SCF.
    /// @return Dense symmetric 3×3 tensor [a.u.], row = dipole axis,
    ///         column = field axis.
    [[nodiscard]] xt::xtensor<double, 2> run() const;

  private:
    Method* mf_ = nullptr;
};

template <>
xt::xtensor<double, 2> Polarizability<UHF>::run() const;

/// @brief Result of the Seeger-Pople stability analysis of a converged RHF
///        solution (Seeger & Pople, J. Chem. Phys. 66, 3045 (1977),
///        DOI 10.1063/1.434318).
///
/// Internal = RHF→RHF (singlet channel of the orbital Hessian); external =
/// RHF→UHF spin-symmetry breaking (triplet channel). The solution is stable
/// in a channel iff the lowest eigenvalue of that channel's (A + B) block is
/// non-negative. Produced by `Stability<RHF>::run`, not a member of `RHF`.
struct StabilityResult
{
    /// @brief Lowest eigenvalue of the singlet (A + B) block [Hartree].
    double internal_eigenvalue = 0.0;
    /// @brief Lowest eigenvalue of the triplet (A + B) block [Hartree].
    double external_eigenvalue = 0.0;
    /// @brief Internal (RHF→RHF) stability: internal_eigenvalue ≥ 0 up to
    ///        the numerical-zero guard (dimensionless flag).
    bool internal_stable = true;
    /// @brief External (RHF→UHF triplet) stability: external_eigenvalue ≥ 0
    ///        up to the numerical-zero guard (dimensionless flag).
    bool external_stable = true;
    /// @brief MO coefficients rotated along the external instability mode
    ///        [n × n_mo, dimensionless] — a broken-symmetry α-channel
    ///        initial guess for UHF. Equals the unrotated C when the
    ///        solution is externally stable.
    RealMatrix rotated_C;
};

/// @brief Seeger-Pople stability of a converged closed-shell RHF.
///
/// Call `mf.calc_energy` first, then `run`. Not a method of `RHF` or `MeanFieldMethod`.
/// @tparam Method Concrete mean-field type. Instantiated for `RHF`.
template <typename Method>
class Stability
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    explicit Stability(const Method& mf);

    /// @brief Lowest singlet and triplet (A + B) eigenvalues of the most
    ///        recent SCF, plus a broken-symmetry rotated coefficient matrix
    ///        when the solution is externally unstable.
    /// @return Eigenvalues [Hartree], stability flags, and `rotated_C`.
    /// @throws std::runtime_error when called before `mf.calc_energy`, or
    ///         std::invalid_argument when the system has no virtual orbitals.
    [[nodiscard]] StabilityResult run() const;

  private:
    const Method* mf_ = nullptr;
};

/// @brief Internal stability of a real restricted open-shell determinant.
struct ROHFStabilityResult
{
    double internal_eigenvalue; ///< Lowest shared spatial rotation curvature [Ha].

    /// @brief Test the lowest curvature against the numerical zero threshold.
    /// @return True for a curvature of at least −1e-5 Ha.
    [[nodiscard]] bool internal_stable() const { return internal_eigenvalue >= -1e-5; }
};

/// @brief Analyze the latest converged ROHF determinant without rotating its orbitals.
template <>
class Stability<ROHF>
{
  public:
    /// @brief Bind a restricted open-shell reference.
    /// @param mf Method that must outlive this analysis.
    explicit Stability(const ROHF& mf) : mf_(mf) {}

    /// @brief Search all real shared rotations between different occupation classes.
    /// @return Internal minimum [Ha] in the unweighted spatial rotation metric.
    /// @throws std::runtime_error Without a converged SCF or if Davidson fails.
    /// @throws std::invalid_argument For unsupported Hamiltonians or empty rotation spaces.
    [[nodiscard]] ROHFStabilityResult run() const;

  private:
    const ROHF& mf_;
};

/// @brief Lowest Seeger–Pople curvatures of a real unrestricted determinant [Hartree].
struct UHFStabilityResult
{
    double internal_eigenvalue;        ///< Real spin-preserving rotations [Ha].
    double real_to_complex_eigenvalue; ///< Imaginary spin-preserving rotations [Ha].
    double uhf_to_ghf_eigenvalue;      ///< Coupled spin-mixing rotations [Ha].

    /// @brief Is the internal curvature at least −1e-5 Ha?
    [[nodiscard]] bool internal_stable() const { return internal_eigenvalue >= -1e-5; }
    /// @brief Is the complex curvature at least −1e-5 Ha?
    [[nodiscard]] bool real_to_complex_stable() const { return real_to_complex_eigenvalue >= -1e-5; }
    /// @brief Is the spin-mixing curvature at least −1e-5 Ha?
    [[nodiscard]] bool uhf_to_ghf_stable() const { return uhf_to_ghf_eigenvalue >= -1e-5; }
};

/// @brief Diagnose the latest real, integer-occupied UHF solution without rotating its orbitals.
template <>
class Stability<UHF>
{
  public:
    /// @brief Bind a UHF reference.
    /// @param mf Method that must outlive this analysis.
    explicit Stability(const UHF& mf) : mf_(mf) {}

    /// @brief Search all three rotation spaces without point-group restrictions.
    /// @return Lowest curvatures [Ha] with a −1e-5 Ha stability threshold.
    /// @throws std::runtime_error Without a converged SCF or if Davidson fails.
    /// @throws std::invalid_argument For unsupported Hamiltonians or empty rotation spaces.
    [[nodiscard]] UHFStabilityResult run() const;

  private:
    const UHF& mf_;
};

} // namespace ATV::cpu::scf
