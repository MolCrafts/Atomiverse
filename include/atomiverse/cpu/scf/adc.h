/// @file cpu/scf/adc.h
/// @brief Neutral ADC(3), IP-ADC(2) and IP-ADC(3) on UHF and neutral and charged ADC on RHF.
///
/// After `mf.calc_energy`, call `ADC<RHF>{mf}.adc2` / `adc2x` / `ip_adc2` /
/// `ip_adc2_density` / `cvs_ip_adc2` / `cvs_ip_adc2x` / `ea_adc2` / `ea_adc3`. EE is
/// `method_type='ee'` (`adc(2)` or `adc(2)-x`); IP and EA are
/// `method_type='ip'` / `'ea'`.
///
/// EE path: intermediate-state representation of the PP
/// propagator through second order (Schirmer, Phys. Rev. A **26**, 2395
/// (1982); Trofimov & Schirmer, J. Phys. B **28**, 2299 (1995)).
///
/// - Strict ADC(2): second-order singles block, first-order singles–doubles
///   coupling, **zeroth-order** doubles diagonal only.
/// - ADC(2)-x: same singles + coupling, plus **first-order** doubles–doubles
///   (vvvv / oovv / ovvo / oooo).
#pragma once

#include <optional>
#include <string>
#include <vector>
#include <xtensor/containers/xtensor.hpp>

namespace ATV::cpu::scf
{
namespace internal
{
enum class IpOrder;
}

/// @brief ADC(2) / ADC(2)-x electronic excitation energies on a closed-shell
///        RHF reference (singlet EE manifold). Same result shape for both
///        methods; the method is chosen by the caller (`adc2` vs `adc2x`).
struct ADC2Result
{
    /// @brief Excitation energies ω [eV], ascending.
    std::vector<double> energy_ev;

    /// @brief MP2 ground-state correlation energy of the same reference
    ///        [Hartree] (doubles-only MP2).
    double e_corr_mp2_ha = 0.0;
};

/// @brief Ionization potentials from strict ADC(2) on RHF or UHF and extended ADC(2)-x on RHF.
struct IPADC2Result
{
    /// @brief ADC(2) ionization potentials IP [eV], ascending.
    std::vector<double> energy_ev;

    /// @brief MP2 ground-state correlation energy of the same reference
    ///        [Hartree] (doubles-only MP2).
    double e_corr_mp2_ha = 0.0;
};

/// @brief Unrelaxed, spin-summed N-1 state densities in ascending IP order.
struct IPADC2DensityResult
{
    IPADC2Result spectrum;                ///< Ionizations [eV] and MP2 correlation [Ha].
    std::vector<double> residual_norm_ha; ///< Full right residual norms [Ha].
    xt::xtensor<double, 2> mo_coeff;      ///< Reference coefficients [AO, MO].
    xt::xtensor<double, 3> density_mo;    ///< One-particle densities [root, MO, MO], trace N-1.
};

/// @brief Strict EA-ADC(2) electron-attachment energies on a closed-shell RHF
///        reference.
///
/// Singles space is the virtual (1p) manifold; doubles are 2p–1h. Reported
/// energies are the EA eigenvalues ω [eV] of the EA-ADC matrix (positive for
/// endothermic attachment, e.g. H₂/STO-3G LUMO).
struct EAADC2Result
{
    /// @brief EA-ADC(2) attachment energies ω [eV], ascending.
    std::vector<double> energy_ev;

    /// @brief MP2 ground-state correlation energy of the same N-electron
    ///        reference [Hartree] (doubles-only MP2).
    double e_corr_mp2_ha = 0.0;

    /// @brief Dimensionless spin-summed pole strengths in energy_ev order.
    std::vector<double> spec_factor;
};

/// @brief Third-order electron attachment on a closed-shell reference.
struct EAADC3Result
{
    std::vector<double> energy_ev;        ///< Ascending E(N+1) - E(N) [eV].
    std::vector<double> spec_factor;      ///< Paired spin-summed pole strengths, dimensionless.
    std::vector<double> residual_norm_ha; ///< Metric norms of the secular residuals [Ha].
};

/// @brief Neutral and charged ADC on a converged closed-shell mean-field reference.
///
/// Not a method of `RHF` or `MeanFieldMethod`. Call `mf.calc_energy` first.
/// Instantiated for `RHF`.
/// @tparam Method Concrete mean-field type.
template <typename Method>
class ADC
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    explicit ADC(const Method& mf);

    /// @brief Strict ADC(2) singlet excitation energies.
    /// @param n_states Number of lowest roots (1 ≤ n_states ≤ n_occ·n_virt).
    /// @return Excitation energies [eV] and the MP2 correlation energy [Ha].
    /// @throws std::runtime_error when called before `mf.calc_energy`.
    /// @throws std::invalid_argument when n_states is out of range or the
    ///         system has no virtual orbitals.
    [[nodiscard]] ADC2Result adc2(int n_states = 1) const;

    /// @brief ADC(2)-x singlet excitation energies (first-order doubles block).
    /// @param n_states Number of lowest roots (1 ≤ n_states ≤ n_occ·n_virt).
    /// @return Excitation energies [eV] and the MP2 correlation energy [Ha].
    /// @throws std::runtime_error when called before `mf.calc_energy`.
    /// @throws std::invalid_argument when n_states is out of range or the
    ///         system has no virtual orbitals.
    [[nodiscard]] ADC2Result adc2x(int n_states = 1) const;

    /// @brief Strict ADC(2) ionization potentials.
    /// @param n_states Number of lowest IP roots (1 ≤ n_states ≤ n_occ).
    /// @return Ionization potentials [eV] and the MP2 correlation energy [Ha].
    /// @throws std::runtime_error when called before `mf.calc_energy`.
    /// @throws std::invalid_argument when n_states is outside [1, n_occ] or
    ///         the system has no virtual orbitals.
    [[nodiscard]] IPADC2Result ip_adc2(int n_states = 1) const;

    /// @brief Compute all-electron IP-ADC(2) state densities on the latest converged RHF reference.
    /// @param n_states Number of lowest ionizations, from one through the occupied count.
    /// @return Spectrum, residuals [Ha], canonical orbitals and unrelaxed spatial MO densities.
    [[nodiscard]] IPADC2DensityResult ip_adc2_density(int n_states = 1) const;

    /// @brief Core-valence separated IP-ADC(2) with all-electron MP2.
    /// @param n_core Count c of lowest-energy occupied orbitals (1 to o).
    /// @param n_states Lowest roots to return, including satellites, up to
    ///        c + v c (2 o - c) for o occupied and v virtual orbitals.
    /// @return Ascending ionization energies [eV] and MP2 correlation [Ha].
    /// @throws std::runtime_error if the reference has no converged result.
    /// @throws std::invalid_argument for invalid counts or no virtuals.
    [[nodiscard]] IPADC2Result cvs_ip_adc2(int n_core, int n_states = 1) const;

    /// @brief Core-valence separated IP-ADC(2)-x with first-order doubles interactions.
    /// @param n_core Count c of lowest-energy occupied orbitals (1 to o).
    /// @param n_states Lowest roots including satellites, from 1 to c + v c (2 o - c).
    /// @return Ascending ionization energies [eV] and all-electron MP2 correlation [Ha].
    /// @throws std::runtime_error for missing reference or unconverged roots.
    /// @throws std::invalid_argument for invalid counts or no virtuals.
    [[nodiscard]] IPADC2Result cvs_ip_adc2x(int n_core, int n_states = 1) const;

    /// @brief Strict EA-ADC(2) electron-attachment energies.
    /// @param n_states Number of lowest EA roots
    ///                 (1 ≤ n_states ≤ n_virt + n_occ·n_virt²).
    /// @return Attachment energies [eV], pole strengths and MP2 correlation [Ha].
    /// @throws std::runtime_error when called before `mf.calc_energy`.
    /// @throws std::invalid_argument when n_states is out of range or the
    ///         system has no virtual orbitals.
    [[nodiscard]] EAADC2Result ea_adc2(int n_states = 1) const;

    /// @brief EA-ADC(3) on the latest canonical RHF result, with full transition moments.
    /// Correlates all explicit electrons. An effective core potential (ECP) in the
    /// RHF reference continues to represent the core electrons it replaces.
    /// @param n_states Lowest roots to return, from 1 through v + o v² for o occupied and v virtual orbitals.
    /// @return Signed attachment energies [eV], pole strengths and residual norms [Ha].
    /// @throws std::invalid_argument For unsupported references or invalid root counts.
    /// @throws std::runtime_error For missing convergence, an MP2 doubles denominator
    ///         of magnitude below 1e-12 Ha or a failed residual check.
    [[nodiscard]] EAADC3Result ea_adc3(int n_states = 1) const;

  private:
    [[nodiscard]] IPADC2Result solve_ip(int n_states, int n_core, internal::IpOrder order,
                                        IPADC2DensityResult* density = nullptr) const;
    const Method* mf_ = nullptr;
};

class UHF;

/// @brief Spin-conserving neutral ADC(3) roots on a UHF determinant.
struct ADC3Result
{
    std::vector<double> energy_ev;        ///< Signed excitation energies [eV], ascending.
    std::vector<double> residual_norm_ha; ///< Norms of the full secular residuals [Ha].
};

/// @brief Unrestricted IP-ADC(3) spectrum, with one entry per root.
struct UIPADC3Result
{
    /// @brief Ascending signed E(N−1) − E(N) [eV].
    std::vector<double> energy_ev;
    /// @brief Removed electron spin ("alpha" or "beta").
    std::vector<std::string> removed_spin;
    /// @brief Norm of each normalized eigenvector's residual [Ha].
    std::vector<double> residual_norm_ha;
};

/// @brief All-electron neutral ADC(3), IP-ADC(2) and IP-ADC(3) on canonical UHF.
template <>
class ADC<UHF>
{
  public:
    /// @brief Borrow a reference that must outlive this solver.
    /// @param mf Real unrestricted Hartree–Fock method.
    explicit ADC(const UHF& mf) : mf_(mf) {}
    /// @brief Solve on the latest converged canonical determinant.
    /// @param n_states Number of lowest roots, including negative and near-zero roots.
    /// @return Energies [eV] and residual norms [Ha] in ascending energy order.
    [[nodiscard]] ADC3Result solve(int n_states = 1) const;

    /// @brief Solve both spin-removal sectors without freezing ground-state orbitals.
    /// Requires direct Coulomb integrals without density fitting.
    /// @param n_core Positive number of lowest occupied orbitals per spin, or
    ///        std::nullopt to include all occupied orbitals of each spin.
    /// @param n_states Number of lowest roots including satellites and multiplicities.
    /// @return Ascending ionization energies [eV] and all-electron MP2 correlation [Ha].
    /// @throws std::invalid_argument For incompatible references or out-of-range counts.
    /// @throws std::runtime_error For absent or stale results or numerical failure.
    [[nodiscard]] IPADC2Result cvs_ip_adc2(std::optional<int> n_core, int n_states = 1) const;

    /// @brief Solve the non-Dyson IP-ADC(3) eigenproblem with all orbitals.
    /// @param n_states Number of lowest roots across the two removal sectors.
    /// @return Signed ionization energies [eV], spin labels and residuals [Ha].
    /// @throws std::invalid_argument For invalid counts or incompatible references.
    /// @throws std::runtime_error For stale or unconverged references or eigenvectors.
    [[nodiscard]] UIPADC3Result ip_adc3(int n_states = 1) const;

  private:
    const UHF& mf_;
};

} // namespace ATV::cpu::scf
