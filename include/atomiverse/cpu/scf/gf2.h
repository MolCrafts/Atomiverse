/// @file cpu/scf/gf2.h
/// @brief One-shot second-order Green's function (G0F2 / GF2) quasiparticle
///        energies.
///
/// Use `GF2<RHF>{mf}.solve()` after `mf.calc_energy`.
/// Builds the second-order self-energy in the auxiliary (Lehmann) representation
/// from the HF Green's function (2h1p + 2p1h), solves the Dyson equation once
/// with the HF Fock matrix, and reports the physical poles as quasiparticle
/// energies. One-shot: the self-energy is not iterated to self-consistency.
///
/// References: Backhouse, Holzmann & Booth, JCTC **17**, 3414 (2021); Galitskii
/// & Migdal, Sov. Phys. JETP **7**, 96 (1958).
#pragma once

#include <vector>

namespace ATV::cpu::scf
{

/// @brief One-shot GF2 quasiparticle spectrum of a closed-shell RHF reference.
struct GF2Result
{
    /// @brief One pole per HF MO [Hartree]. HOMO and LUMO are the physical
    ///        removal and addition edges (total residue >= 1e-11). Other MOs
    ///        maximize orbital residue on their side of the cut, breaking ties
    ///        by proximity to the HF energy then by ascending pole index.
    std::vector<double> qp_energy_ha;

    /// @brief Mean-field (RHF) orbital energies ε_p [Hartree].
    std::vector<double> mf_energy_ha;

    /// @brief Full Dyson-spectrum pole energies [Hartree] (physical +
    ///        satellite), sorted ascending — length n_mo + n_aux.
    std::vector<double> pole_energy_ha;

    /// @brief HOMO→LUMO quasiparticle gap (ε_LUMO^QP − ε_HOMO^QP) [eV]
    ///        equivalently IP + EA from the charged poles.
    double gap_ev = 0.0;

    /// @brief Vertical ionization potential −ε_HOMO^QP [eV].
    double ip_ev = 0.0;

    /// @brief Vertical addition energy (positive sign convention) ε_LUMO^QP [eV].
    double ea_ev = 0.0;

    /// @brief Galitskii–Migdal correlation energy from the one-shot SE
    ///        (equals canonical MP2 for a pure HF reference) [Hartree].
    double e_corr = 0.0;

    /// @brief Total energy E_HF + e_corr [Hartree].
    double e_tot = 0.0;

    /// @brief Number of occupied spatial MOs (closed-shell).
    int n_occ = 0;

    /// @brief Target minus integrated removal weight [electrons, including spin].
    ///        A one-shot calculation need not conserve particle number exactly.
    double electron_count_error = 0.0;

    /// @brief True if the absolute electron count error is below 1e-6 electrons.
    bool converged = false;
};

/// @brief One-shot GF2 quasiparticle spectrum of a converged closed-shell
///        reference.
///
/// Not a method of `RHF` or `MeanFieldMethod`. Call `mf.calc_energy` first.
/// Instantiated for `RHF`.
/// @tparam Method Concrete mean-field type.
template <typename Method>
class GF2
{
  public:
    /// @brief Bind a mean-field reference. The reference must outlive `*this`.
    /// @param mf Mean-field method that has already been run (not copied).
    explicit GF2(const Method& mf);

    /// @brief One-shot Dyson poles from the HF Green's function.
    /// @return QP energies [Hartree], HOMO–LUMO gap / IP / EA [eV],
    ///         Galitskii–Migdal e_corr [Hartree] and all poles even if the
    ///         electron count misses tolerance. A result requires a separated
    ///         cut and all Dyson residuals at most 1e-9 Hartree.
    /// @throws std::runtime_error for an unconverged reference or unusable spectrum.
    /// @throws std::invalid_argument unless occupied and virtual orbitals form separate
    ///         integer-occupation blocks in ascending energy order.
    [[nodiscard]] GF2Result solve() const;

  private:
    const Method* mf_ = nullptr;
};

} // namespace ATV::cpu::scf
