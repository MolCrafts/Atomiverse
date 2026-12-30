/// @file cpu/scf/bse.h
/// @brief Bethe–Salpeter equation (BSE) excitation energies.
///
/// Use `BSE<RHF>{mf}.solve(n_states, tda)` after `mf.calc_energy`.
/// Spectral G0W0 quasiparticle poles replace the mean-field
/// orbital energies in the ph/hp Casida matrices; the particle–hole
/// attraction is the **static direct-RPA** screened Coulomb \(W\) (exact
/// 4-centre form, no density fitting). Working equations: Hillenbrand, Li &
/// Zhu, JCP 162, 174117 (2025); J. Comput. Chem. 38, 383 (2017), evaluated with
/// frequency-exact G0W0 poles (`G0W0<RHF>::run`) and exact four-centre
/// integrals.
///
/// Singlet channel (closed-shell spatial MOs):
/// \f{align*}{
///   A_{ia,jb} &= (\varepsilon_a^{\mathrm{QP}}-\varepsilon_i^{\mathrm{QP}})
///               \delta_{ij}\delta_{ab} + 2(ia|jb) - W_{ij,ab}
///   \\ B_{ia,jb} &= 2(ia|jb) - W_{ib,aj}
/// \f}
/// with static RPA \(W = v + v\,\Pi\,v\),
/// \(\Pi = 4\,(D^{-1}-4v_{\mathrm{ph}})^{-1}\),
/// \(D^{-1}_{ia}=\varepsilon_i^{\mathrm{QP}}-\varepsilon_a^{\mathrm{QP}}\).
#pragma once

#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/scf/g0w0.h"
#include "atomiverse/cpu/scf/tdhf.h"

namespace ATV::cpu::scf
{

/// @brief Singlet BSE@G0W0 excitation spectrum of a closed-shell RHF reference.
struct BSEResult
{
    /// @brief Excitation energies ω_0n [eV], ascending (lowest `n_states`).
    std::vector<double> energy_ev;

    /// @brief Dimensionless length-gauge oscillator strengths in energy order.
    std::vector<double> oscillator_strength;

    /// @brief Cartesian transition moments [e Bohr], shape [n_states, 3].
    /// Each row has an arbitrary overall eigenvector sign.
    xt::xtensor<double, 2> transition_dipole_au;

    /// @brief true = Tamm–Dancoff BSE (B = 0); false = full BSE/RPA.
    bool tda = false;

    /// @brief Spin channel (singlet only).
    ExcitationChannel channel = ExcitationChannel::singlet;

    /// @brief G0W0 quasiparticle data used for the poles and static W.
    G0W0Result gw;
};

/// @brief Singlet BSE@G0W0 on a converged closed-shell mean-field reference.
///
/// Not a method of `RHF` or `MeanFieldMethod`. Call `mf.calc_energy` first.
/// Instantiated for `RHF`.
/// @tparam Method Concrete mean-field type.
template <typename Method>
class BSE
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    explicit BSE(const Method& mf);

    /// @brief Lowest singlet BSE roots.
    /// @param n_states Number of roots in `[1, n_occ·n_virt]`.
    /// @param tda If true, Tamm–Dancoff (B = 0); else full BSE.
    /// @return Energies [eV], dipoles [e Bohr], strengths and the G0W0 result.
    /// @throws std::runtime_error when called before `mf.calc_energy`, on a
    ///         non-restricted reference, or when G0W0 / BSE is ill-conditioned.
    /// @throws std::invalid_argument when `n_states` is out of range or the
    ///         reference lacks occupied or virtual orbitals or integer Aufbau occupations.
    [[nodiscard]] BSEResult solve(int n_states = 1, bool tda = false) const;

  private:
    const Method* mf_ = nullptr;
};

/// @brief Spin-conserving neutral excitations of a UHF reference.
struct UBSEResult
{
    /// @brief Excitation energies in ascending order [eV].
    std::vector<double> energy_ev;
    /// @brief Whether the coupling to de-excitations was omitted.
    bool tda = false;
    /// @brief Spectral G0W0 energies [Ha], alpha and beta rows in original MO order.
    xt::xtensor<double, 2> qp_energy_ha;
};

/// @brief Spin-conserving BSE on UHF with shared direct-RPA screening.
template <>
class BSE<UHF>
{
  public:
    /// @brief Borrow the method whose latest converged orbitals supply the reference.
    /// @param mf UHF method with direct Coulomb and no density fitting. It must outlive this solver.
    explicit BSE(const UHF& mf) : mf_(mf) {}

    /// @brief Solve the coupled alpha and beta excitation problem.
    /// @param n_states Number of roots, from one through the total number of same-spin singles.
    /// @param tda Omit de-excitations for the Tamm–Dancoff approximation.
    /// @return Lowest positive roots [eV] and spin-resolved quasiparticle energies [Ha].
    /// @throws std::invalid_argument For invalid counts or incompatible references.
    /// @throws std::runtime_error For stale or unconverged references, failed roots or unstable response.
    [[nodiscard]] UBSEResult solve(int n_states, bool tda = false) const;

  private:
    const UHF& mf_;
};

} // namespace ATV::cpu::scf
