/// @file cpu/scf/tdhf.h
/// @brief Excited-state result types of the TDHF/RPA and TDA (CIS) solvers.
///
/// Use `TDA<RHF>{mf}.solve` and `TDHF<RHF>{mf}.solve` after `mf.calc_energy`. KS linear response is
/// `TDA<RKS>` / `TDDFT<RKS>` / `TDA<UKS>` / `TDDFT<UKS>`; spin-flip is `SfTDA<UHF>` / `SfTDHF<UHF>`.
///
/// References: Dreuw & Head-Gordon, Chem. Rev. 105, 4009 (2005),
/// DOI 10.1021/cr0505627 (TDHF/RPA response formalism); Hirata &
/// Head-Gordon, Chem. Phys. Lett. 314, 291 (1999),
/// DOI 10.1016/S0009-2614(99)01149-5 (TDA); Szabo & Ostlund §7.
#pragma once

#include <array>
#include <concepts>
#include <optional>
#include <variant>
#include <vector>

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV::cpu
{
class Frame;
namespace scf
{
class RKS;
class UKS;
namespace internal
{
struct CisSnapshot;
}

namespace internal
{
using TransitionSelection = std::variant<std::monostate, int, std::array<double, 2>>;
}

/// @brief Spin symmetry of the excitation out of a closed-shell reference
///        (dimensionless selector): `singlet` (spin-conserving, dipole-
///        allowed) or `triplet` (Mₛ = 0 triplet, dipole-forbidden from
///        a singlet ground state).
enum class ExcitationChannel
{
    singlet,
    triplet
};

/// @brief Excitation energies and length-gauge transition properties of a
///        TDA or TDHF/RPA solve on a converged reference.
struct ExcitedStatesResult
{
    /// @brief Excitation energies ω_0n [eV], ascending.
    std::vector<double> energy_ev;

    /// @brief Full residual norms [Ha] per root, empty for solvers without diagnostics.
    std::vector<double> residual_norm_ha;

    /// @brief Length-gauge transition dipole moments μ_0n [a.u., e·Bohr],
    ///        shape [n_states, 3]. In spin-adapted singlet coordinates:
    ///        μ_0n = √2 Σ_ia (X+Y)_ia ⟨φ_i|r|φ_a⟩ (overall sign is the
    ///        arbitrary eigenvector phase); triplet channel: exactly zero
    ///        (spin-forbidden from the singlet ground state). Unrestricted
    ///        spin-conserving response sums both spins without √2.
    xt::xtensor<double, 2> transition_dipole_au;

    /// @brief Length-gauge oscillator strengths (dimensionless):
    ///        f_0n = (2/3)·ω_0n[Ha]·|μ_0n|²[a.u.]. Zero for the triplet
    ///        channel.
    std::vector<double> oscillator_strength;

    /// @brief Closed-shell spin channel. Unrestricted spin-conserving
    /// response uses singlet and spin-flip response uses triplet for
    /// forbidden intensity. Neither tag implies unrestricted spin purity.
    ExcitationChannel channel = ExcitationChannel::singlet;

    /// @brief true = Tamm-Dancoff approximation (B = 0; CIS on an HF
    ///        reference), false = full TDHF/RPA (dimensionless flag).
    bool tda = false;

    /// @brief true when full MO-product ALDA \(f^{\mathrm{xc}}\) was applied
    ///        to the Casida A matrix (RKS LSDA TDA path).
    bool alda = false;

    /// @brief Dimensionless spin-conserving amplitudes in the reference MO basis.
    /// Each pair holds α then β in row-major [root, occupied, virtual] order.
    /// Each root has Σ_spin,ia (X² − Y²) = 1. Restricted α is the spin-adapted
    /// vector divided by √2, with β equal for singlets and opposite for triplets.
    /// Orbital and root phases are arbitrary, as are bases within degenerate spaces.
    struct Amplitudes
    {
        /// @brief Forward amplitudes.
        std::array<xt::xtensor<double, 3>, 2> x;
        /// @brief Backward amplitudes, exactly zero in TDA.
        std::array<xt::xtensor<double, 3>, 2> y;
    };

    /// @brief Owned X and Y, absent for producers without spin-conserving amplitudes.
    std::optional<Amplitudes> amplitudes;
};

/// @brief Tamm–Dancoff (CIS on HF) excitations of a converged closed-shell
///        reference.
///
/// Call `mf.calc_energy` first. Not a method of `RHF` or `MeanFieldMethod`. RKS / UKS
/// use the same type with their own kernel (`TDA<RKS>` / `TDA<UKS>`).
/// @tparam Method Concrete mean-field type. Instantiated for `RHF`.
template <typename Method>
class TDA
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    explicit TDA(const Method& mf);

    /// @brief Lowest `n_states` roots of the Hermitian A X = ωX problem.
    /// @param n_states Number of lowest excited states (1 ≤ n_states ≤
    ///                 n_occ·n_virt; dimensionless count).
    /// @param channel  Spin channel. Singlet roots carry length-gauge
    ///                 transition dipoles [a.u.] and oscillator strengths;
    ///                 triplet roots are spin-forbidden (μ = 0, f = 0).
    /// @return Excitation energies [eV], transition dipoles [a.u.],
    ///         oscillator strengths, `tda = true`.
    /// @throws std::runtime_error when called before `mf.calc_energy`.
    /// @throws std::invalid_argument when n_states is outside
    ///         [1, n_occ·n_virt] or the system has no virtual orbitals.
    [[nodiscard]] ExcitedStatesResult solve(int n_states, ExcitationChannel channel = ExcitationChannel::singlet) const;

    /// @brief Total forces −∇(E_RHF + ω) for an isolated singlet CIS root.
    /// Solves a fresh canonical all-electron vacuum RHF at the given geometry.
    /// @param frame Geometry in Frame units. No Frame results are published.
    /// @param state Zero-based excited root index.
    /// @param h Central difference step in Frame length units, ignored for analytic forces.
    /// @param analytic Use integral derivatives and one adjoint solve when true.
    /// @return Interleaved (fx,fy,fz) per atom in Frame force units.
    std::vector<double> calc_forces(cpu::Frame& frame, int state = 0, double h = 1e-3, bool analytic = true) const;

    /// @brief Singlet coupling d_ij = ⟨Ψ_i|∇_R|Ψ_j⟩ for molecular RHF.
    ///
    /// Centered 0.002 Å differences of phase-aligned CIS overlaps. For
    /// i < j the first component exceeding 1e-8 /Å in magnitude is positive.
    /// @param frame Geometry in run units, left unchanged.
    /// @param state_i Zero-based singlet root.
    /// @param state_j Distinct zero-based singlet root.
    /// @return Interleaved 3N components in inverse run length (native Å⁻¹).
    ///         Reversing the pair negates the vector.
    /// @throws std::invalid_argument For invalid indices or reference settings.
    /// @throws std::runtime_error For failed solves or unresolved roots.
    std::vector<double> nac_vectors(cpu::Frame& frame, int state_i = 0, int state_j = 1) const;

    /// @brief Euclidean norm of the singlet derivative coupling.
    /// @param frame Geometry in run units, left unchanged.
    /// @param state_i Zero-based singlet root.
    /// @param state_j Distinct zero-based singlet root.
    /// @return Norm in inverse run length (native Å⁻¹).
    double nac_strength(cpu::Frame& frame, int state_i = 0, int state_j = 1) const;

  private:
    friend class AdiabaticPropagation;
    internal::CisSnapshot snapshot(Frame& frame, int highest, const internal::CisSnapshot* center = nullptr) const;
    static RealMatrix overlap(const internal::CisSnapshot& left, const internal::CisSnapshot& right);
    const Method* mf_ = nullptr;
};

class UHF;

/// @brief Spin-conserving CIS on a real unrestricted determinant. Both spins
/// couple in one manifold with no singlet/triplet selector.
template <>
class TDA<UHF>
{
  public:
    /// @brief Borrow a UHF reference.
    /// @param mf Reference that must outlive this solver.
    explicit TDA(const UHF& mf) : mf_(mf) {}

    /// @brief Solve after UHF::calc_energy(frame), for at most 512 singles.
    /// @param n_states Number of lowest roots above 0.001 Ha.
    /// @return Energies [eV], length-gauge dipoles [a.u.] and strengths.
    ExcitedStatesResult solve(int n_states);

    /// @brief Normalized X from the last successful solve.
    /// @return Dimensionless [root, occupied, virtual] tensors, alpha then
    /// beta. The two blocks together have unit norm per root.
    [[nodiscard]] const auto& amplitudes() const { return x_; }

  private:
    const UHF& mf_;
    std::array<xt::xtensor<double, 3>, 2> x_;
};

/// @brief Full TDHF/RPA excitations of a converged closed-shell RHF.
///
/// Call `mf.calc_energy` first. Not a method of `RHF`. An unstable (A+B) block throws.
/// @tparam Method Concrete mean-field type. Instantiated for `RHF`.
template <typename Method>
class TDHF
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    explicit TDHF(const Method& mf);

    /// @brief Lowest `n_states` RPA roots.
    /// @param n_states Number of roots (1 ≤ n_states ≤ n_occ·n_virt).
    /// @param channel Singlet or triplet.
    /// @return Excitation energies [eV], transition dipoles [a.u.],
    ///         oscillator strengths, `tda = false`.
    /// @throws std::runtime_error before `mf.calc_energy`, on an unstable (A+B)
    ///         block, or when (A−B) is not positive definite.
    [[nodiscard]] ExcitedStatesResult solve(int n_states, ExcitationChannel channel = ExcitationChannel::singlet) const;

  private:
    const Method* mf_ = nullptr;
};

/// @brief Full linear-response TDDFT (Casida A/B) on a KS reference.
///
/// Call `mf.calc_energy` before `solve`. Forces use a fresh reference. Instantiated for `RKS`
/// and `UKS`.
/// @tparam Method Concrete mean-field type.
template <typename Method>
class TDDFT
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method (borrowed).
    explicit TDDFT(const Method& mf);

    /// @brief Analytic total forces of one isolated spin-conserving LSDA excitation.
    /// @param frame Molecular geometry in Frame units, left unchanged.
    /// @param state Zero-based excitation in ascending energy order.
    /// @return Negative gradient of E_UKS + omega, 3N values in Frame force units.
    [[nodiscard]] std::vector<double> calc_forces(cpu::Frame& frame, int state = 0) const
        requires std::same_as<Method, UKS>;

    /// @brief Lowest `n_states` Casida RPA roots.
    /// @param n_states Number of roots.
    /// @param channel Singlet or triplet for closed-shell RKS. Ignored for
    ///        UKS (no singlet/triplet split on the open-shell reference).
    /// @return Excitation energies [eV] and transition properties.
    [[nodiscard]] ExcitedStatesResult solve(int n_states, ExcitationChannel channel = ExcitationChannel::singlet) const;

    /// @brief Core-valence separation on a converged RKS or LSDA UKS reference.
    /// @param n_states Number of roots in the selected space.
    /// @param n_core Number of lowest occupied orbitals per spin.
    /// @param channel Singlet or triplet for RKS, ignored for UKS.
    /// @return Excitations [eV] and length-gauge transition properties.
    [[nodiscard]] ExcitedStatesResult cvs(int n_states, int n_core,
                                          ExcitationChannel channel = ExcitationChannel::singlet) const
        requires(std::same_as<Method, RKS> || std::same_as<Method, UKS>);

    /// @brief Restricted energy window on a converged RKS or LSDA UKS reference.
    /// @param n_states Number of roots in the selected space.
    /// @param min_ev Inclusive lower orbital gap [eV].
    /// @param max_ev Inclusive upper orbital gap [eV].
    /// @param channel Singlet or triplet for RKS, ignored for UKS.
    /// @return Excitations [eV] and length-gauge transition properties.
    [[nodiscard]] ExcitedStatesResult rew(int n_states, double min_ev, double max_ev,
                                          ExcitationChannel channel = ExcitationChannel::singlet) const
        requires(std::same_as<Method, RKS> || std::same_as<Method, UKS>);

  private:
    [[nodiscard]] ExcitedStatesResult unrestricted(int n_states, internal::TransitionSelection selection) const
        requires std::same_as<Method, UKS>;
    [[nodiscard]] ExcitedStatesResult restricted(int n_states, ExcitationChannel channel, std::optional<int> core,
                                                 std::optional<std::array<double, 2>> window) const
        requires std::same_as<Method, RKS>;
    const Method* mf_ = nullptr;
};

/// @brief Collinear spin-flip TDA (SF-CIS) on a high-spin UHF reference.
///
/// Flip majority occupied to minority virtual (alpha to beta on ties).
/// Both spins must have integer occupations. Shao, Head-Gordon &
/// Krylov, J. Chem. Phys. 118, 4807 (2003). Call `mf.calc_energy` first.
/// @tparam Method Concrete mean-field type. Instantiated for `UHF`.
template <typename Method>
class SfTDA
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    explicit SfTDA(const Method& mf);

    /// @brief Lowest signed spin-flip roots, including negative and zero energies.
    /// @param n_states Number of roots (1 through the forward dimension). Large spaces use block Davidson.
    /// @return Energies [eV] with zero dipoles [e Bohr] and oscillator strengths.
    /// @throws std::runtime_error if UHF has not converged or the space is empty or Davidson fails.
    [[nodiscard]] ExcitedStatesResult solve(int n_states) const;

  private:
    const Method* mf_ = nullptr;
};

/// @brief Collinear spin-flip TDHF/RPA on a high-spin UHF reference.
///
/// Couple majority-to-minority excitations (alpha to beta on ties)
/// to reverse de-excitations. Requires converged UHF with integer occupations.
/// @tparam Method Concrete mean-field type. Instantiated for `UHF`.
template <typename Method>
class SfTDHF
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    explicit SfTDHF(const Method& mf);

    /// @brief Lowest real poles above 1e-8 Ha with positive metric norm.
    /// The imaginary part must be at most 1e-9 Ha in magnitude and the
    /// metric norm of a Euclidean unit vector must exceed 1e-10.
    /// @param n_states Number of roots (1 through the forward dimension). Large spaces use block Davidson.
    /// @return Energies [eV] with zero dipoles [e Bohr] and oscillator strengths.
    /// @throws std::runtime_error for insufficient physical roots or residual at or above 1e-9 Ha.
    [[nodiscard]] ExcitedStatesResult solve(int n_states) const;

  private:
    const Method* mf_ = nullptr;
};

} // namespace scf
} // namespace ATV::cpu
