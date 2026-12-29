/// @file cpu/potentials/pim_induced_dipole.h
/// @brief Classical PIM self-consistent induced dipoles (bulk) — CPU.
///
/// Polarizable Ion Model for bulk electrolytes / molten salts: each atom type
/// carries isotropic polarizability \(\alpha\) [Å³]. Induced dipoles obey
/// \(\boldsymbol{\mu}_i=\alpha_i\mathbf{E}_i^{\mathrm{tot}}\) with permanent
/// field from Frame charges and mutual induction via a Thole-damped (and
/// optionally Tang–Toennies-damped) dipole tensor. Polarization energy
/// \(E_{\mathrm{pol}}=-\frac12\sum_i\boldsymbol{\mu}_i\cdot\mathbf{E}_i^{\mathrm{perm}}\)
/// [eV] and Hellmann–Feynman forces (charge–dipole + dipole–dipole) are
/// written to Frame, together with the matching configurational virial
/// \(W=\tfrac12\sum_{i\neq j}\mathbf r_{ij}\otimes\mathbf f_{ij}\) into
/// `frame.meta.get(kStress)` (Voigt xx yy zz xy xz yz, eV) so barostats
/// (NPT/NPH) see the polarization pressure. Permanent charge–charge Coulomb is
/// **not** included — use `PairCoulCut` / long-range Coulomb separately.
///
/// Refs: Thole, *Chem. Phys.* **59**, 341 (1981); Applequist; Marin-Laflèche et
/// al., JOSS **5**, 2373 (2020), bulk PIM form. Units: e, Å, eV, eV/Å.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/potentials/internal/pim.h"

namespace ATV::cpu
{

/// @brief Bulk PIM self-consistent induced-dipole Potential.
///
/// Many-body (SCC) — inherits `Potential`, not `Pair`. Walks the full rows of
/// the mounted `NeighborList`; two atoms couple through their nearest image.
class PimInducedDipole : public Potential, public NeighborConsumer
{
  public:
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @param cutoff Real-space multipole cutoff [Å] (must be > 0).
    /// @param alpha_by_type Isotropic polarizability [Å³] per atom type index
    ///        (`kAtom_type`). Types outside the vector → α = 0 (non-polarizable).
    /// @throws std::invalid_argument for a cutoff or polarizability outside its range.
    PimInducedDipole(double cutoff, std::vector<double> alpha_by_type);

    /// @return Cutoff [Å].
    [[nodiscard]] double cutoff() const { return cutoff_; }
    /// @return α [Å³] by type index.
    [[nodiscard]] const std::vector<double>& alpha_by_type() const { return alpha_by_type_; }

    /// @brief Set the short-range damping of the dipole tensor.
    /// @param thole_a Thole exponential factor (dimensionless, > 0); `std::nullopt` for none.
    /// @param tt_b Tang–Toennies range parameter [Å⁻¹] (> 0); `std::nullopt` for none.
    /// @throws std::invalid_argument if a given value is not finite and positive.
    void set_damping(std::optional<double> thole_a, std::optional<double> tt_b = {})
    {
        potentials::internal::check_pim_damping(thole_a, tt_b);
        thole_a_ = thole_a;
        tt_b_ = tt_b;
    }
    /// @return Thole factor, 0.39 unless set.
    [[nodiscard]] std::optional<double> thole_a() const { return thole_a_; }
    /// @return Tang–Toennies range parameter [Å⁻¹], none unless set.
    [[nodiscard]] std::optional<double> tt_b() const { return tt_b_; }

    /// @brief Set the threshold of the induced-dipole iteration.
    /// @param tol Largest accepted change of a dipole component [e·Å], > 0.
    /// @throws std::invalid_argument if `tol` is not finite and positive.
    void set_convergence(double tol) { tol_ = potentials::internal::checked_pim_tol(tol); }
    /// @return Convergence threshold [e·Å].
    [[nodiscard]] double tol() const { return tol_; }

    /// @brief Set the iteration cap.
    /// @param max_iter At least 1.
    /// @throws std::invalid_argument if `max_iter < 1`.
    void set_max_iter(int max_iter) { max_iter_ = potentials::internal::checked_pim_max_iter(max_iter); }
    /// @return Iteration cap.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Give the initial dipoles of the next `launch`, which uses them once.
    ///
    /// Without them, or when their count is not that of the local atoms, the iteration
    /// starts from μ = 0. `PimXlDipole` sets them on every step.
    /// @param dipoles Packed xyz [e·Å], 3·nlocal values in row order.
    void set_initial_dipoles(std::vector<double> dipoles) { guess_ = std::move(dipoles); }

    [[nodiscard]] std::string name() const override { return "pim_induced_dipole"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @brief Polarization energy of the last launch in run energy units.
    [[nodiscard]] double last_pol_energy() const { return e_pol_; }
    /// @brief SCC iterations used on the last launch.
    [[nodiscard]] int last_pol_iters() const { return last_pol_iters_; }
    /// @brief Whether induced-dipole SCC converged on the last launch.
    [[nodiscard]] bool last_pol_converged() const { return last_pol_converged_; }
    /// @brief Induced dipoles in owned row order (packed xyz, e·Å), empty on failure.
    [[nodiscard]] const std::vector<double>& last_mu() const { return last_mu_; }
    /// @brief Identify the atoms of the last induced-dipole solution.
    /// @return One tag per xyz triple of last_mu(), valid until the next build or launch.
    [[nodiscard]] std::span<const TagInt> dipole_tags() const { return tags_; }

  private:
    double cutoff_;
    std::vector<double> alpha_by_type_;
    std::optional<double> thole_a_ = 0.39;
    std::optional<double> tt_b_;
    double tol_ = 1e-10;
    int max_iter_ = 100;
    std::vector<double> guess_;
    std::vector<TagInt> tags_;
    double e_pol_ = 0;
    int last_pol_iters_ = 0;
    bool last_pol_converged_ = false;
    std::vector<double> alpha_, inv_root_, e_perm_, next_mu_, last_mu_;
    /// Damped 1/r³ and 1/r⁵ of one pair [1/Å³, 1/Å⁵].
    struct Tensor
    {
        double f3, f5;
    };
    std::vector<Tensor> tensor_;
    PairList nearest_; ///< Nearest images only, in a cell not wider than twice the cutoff.
};

} // namespace ATV::cpu
