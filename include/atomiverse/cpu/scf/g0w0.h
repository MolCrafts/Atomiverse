/// @file cpu/scf/g0w0.h
/// @brief Spectral and contour-deformation G0W0 on closed-shell RHF.
///
/// User path: `G0W0<RHF>{mf}.run()` after `mf.calc_energy` (not a member of
/// `RHF`). Spectral (frequency-exact) G0W0 with direct-RPA (dRPA) screening of
/// W. Choose the strongest quasiparticle root per orbital (default) or
/// linearize the quasiparticle equation about each HF orbital energy.
///
/// References: Hybertsen & Louie, Phys. Rev. B 34, 5390 (1986),
/// DOI 10.1103/PhysRevB.34.5390; van Setten et al., JCTC 11, 5665 (2015);
/// Zhu & Chan, JCTC 17, 727 (2021).
#pragma once

#include <optional>
#include <vector>

#include <xtensor/core/xtensor_forward.hpp>

namespace ATV::cpu::scf
{
template <typename Method>
class BSE;

/// @brief Diagonal G0W0 quasiparticle energies of a closed-shell RHF reference.
struct G0W0Result
{
    /// @brief Quasiparticle orbital energies ε_p^QP [Hartree], same order as
    ///        the RHF MO spectrum (not re-sorted).
    std::vector<double> qp_energy_ha;

    /// @brief Mean-field (RHF) orbital energies ε_p [Hartree].
    std::vector<double> mf_energy_ha;

    /// @brief Dimensionless Z = 1 / (1 − Re Σ′) at each RHF energy, in MO order.
    ///        Absent for nonlinear roots.
    std::optional<std::vector<double>> z_factors;

    /// @brief HOMO→LUMO quasiparticle gap (ε_LUMO^QP − ε_HOMO^QP) [eV].
    double gap_ev = 0.0;

    /// @brief Vertical ionization potential −ε_HOMO^QP [eV].
    double ip_ev = 0.0;

    /// @brief Vertical electron affinity ε_LUMO^QP [eV] (positive ⇒ unbound
    ///        temporary anion still reported as the LUMO QP energy).
    double ea_ev = 0.0;

    /// @brief Number of occupied spatial MOs (closed-shell).
    int n_occ = 0;

    /// @brief true when every orbital's QP solve converged.
    bool converged = false;
};

/// @brief Spectral and contour-deformation G0W0 quasiparticle energies of a converged closed-shell RHF.
///
/// Call `mf.calc_energy` first. Each call to `run` builds the full dRPA screening.
/// @tparam Method Concrete mean-field type. Instantiated for `RHF`.
template <typename Method>
class G0W0
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    /// @param linearized Expand at each RHF energy with broadening 1e-8 Hartree.
    ///        By default solve for the strongest nonlinear root.
    explicit G0W0(const Method& mf, bool linearized = false);

    /// @brief Report the selected treatment of the quasiparticle equation.
    /// @return True for linearization at the RHF energies.
    [[nodiscard]] bool linearized() const { return linearized_; }

    /// @brief Diagonal G0W0 quasiparticle spectrum.
    /// @return QP energies [Hartree], HOMO–LUMO gap / IP / EA [eV].
    /// @throws std::runtime_error for a missing or unrestricted reference,
    ///         ill-conditioned dRPA, or a singular or nonfinite linearization.
    /// @throws std::invalid_argument when n_occ = 0 or n_virt = 0.
    [[nodiscard]] G0W0Result run() const;

    /// @brief Set the imaginary-axis quadrature and pole broadening for subsequent contour solves.
    /// @param nw Positive number of mapped Gauss–Legendre nodes (default 100).
    /// @param eta_ha Positive finite broadening [Hartree] (default 0.001).
    /// @throws std::invalid_argument If either setting is invalid, both retain their previous values.
    void set_contour(int nw, double eta_ha);

    /// @brief Report the imaginary-axis grid size.
    /// @return Number of mapped Gauss–Legendre nodes.
    [[nodiscard]] int nw() const { return nw_; }

    /// @brief Report the contour broadening.
    /// @return Pole broadening [Hartree].
    [[nodiscard]] double eta_ha() const { return eta_ha_; }

    /// @brief Solve nonlinear diagonal G0W0 by contour deformation on unfitted molecular RHF.
    ///        Screen with all orbitals and spherical def2-universal-jkfit.
    /// @param orbitals Nonempty list of zero-based molecular orbital indices.
    /// @return Quasiparticle energies [Hartree] in the requested order.
    /// @throws std::invalid_argument For linearization, invalid indices or unsupported references.
    /// @throws std::runtime_error For a missing result, failed factorization or unconverged root.
    [[nodiscard]] std::vector<double> solve_cd(const std::vector<int>& orbitals) const;

  private:
    friend class BSE<Method>;
    // Retain the MO tensor for singlet screening. Only (ia|pq) with p > q
    // is scratch for transition densities and cannot be read as an integral.
    [[nodiscard]] G0W0Result spectral_(xt::xtensor<double, 4>& eri) const;

    const Method* mf_;
    bool linearized_;
    int nw_ = 100;
    double eta_ha_ = 0.001;
};

} // namespace ATV::cpu::scf
