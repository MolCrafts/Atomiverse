/// @file cpu/multiscale/qmmm_polarizable.h
/// @brief Polarizable QM/MM: embedding engine + induced MM dipoles.
#pragma once

#include <algorithm>
#include <array>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/multiscale/internal/qm_mm_vdw.h"
#include "atomiverse/cpu/multiscale/internal/qm_subsystem.h"

namespace ATV::cpu
{

class NearestPairs;

/// @brief Solve isotropic induced-dipole SCC (Applequist/Thole).
/// @param n Number of polarizable sites.
/// @param pos Site positions, length 3n [Å].
///            Each pair of sites with positive polarizabilities must have a
///            positive, finite separation in the supplied images.
/// @param alpha Isotropic polarizability per site [Å³].
/// @param e_perm Permanent field per site, length 3n [e/Å²].
/// @param thole_a Thole damping (0 disables).
/// @param tol Max |Δμ| [e·Å].
/// @param max_iter Maximum SCC iterations.
/// @param[out] mu Induced dipoles, length 3n [e·Å].
/// @param[out] iters_used Optional iteration count.
/// @return Polarization energy per unit Coulomb constant, −½ Σ μ·E
///         [charge²/length]; multiply by the run's qqrd2e for energy.
double solve_induced_dipoles(int n, const double* pos, const double* alpha, const double* e_perm, double thole_a,
                             double tol, int max_iter, std::vector<double>& mu, int* iters_used = nullptr);

namespace multiscale::internal
{
// One symmetric off-diagonal block T = longitudinal d dᵀ − isotropic I.
struct DipolePair
{
    int i, j;
    std::array<double, 3> d;
    double longitudinal, isotropic;
};
} // namespace multiscale::internal

/// @brief Electrostatic embedding with isotropic, mutually induced MM dipoles.
///
/// Real QM atoms supply the charges written by the chosen engine on its
/// private frame. Polarization forces hold these charges fixed. The permanent
/// field uses nearest images and the MM tensor uses the supplied images.
/// Each active MM site needs a positive, finite nearest-image distance to
/// every other atom, including uncharged sites. Pairs of active MM sites
/// also need a positive, finite separation in the supplied images.
/// The full neighbor list must cover both cutoffs and every pair involving
/// an active MM atom. Induced dipoles are written in Frame charge times length.
class QmmmPolarizable : public Potential, public NeighborConsumer
{
  public:
    bool requires_full_frame() const override { return true; }
    bool requires_tag_index() const override { return true; }
    const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    AccReal neighbor_cutoff() const override { return std::max(vdw_.cutoff(), sub_.embed_cutoff()); }
    NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    /// @brief Set the cross interaction and site selection.
    /// @param cross_lj QM–MM LJ table.
    /// @param lj_cutoff LJ cutoff [run length].
    /// @param embed_cutoff Embedding site cutoff [run length].
    QmmmPolarizable(const std::vector<LJTypeCoeff>& cross_lj, double lj_cutoff, double embed_cutoff);

    std::string name() const override { return "qmmm_polarizable"; }

    /// @brief Choose the induced dipoles of the MM sites.
    /// @param alpha Isotropic polarizability of every MM site [run length³] (≥ 0, 0 turns the dipoles off).
    /// @param thole_a Thole damping factor (≥ 0, 0 turns the damping off).
    /// @throws std::invalid_argument when a value is out of range.
    void set_polarization(double alpha, double thole_a = 0.39);
    /// @brief Choose when the dipoles have converged.
    /// @param tol Largest change of a dipole component [run charge × length] (> 0).
    /// @throws std::invalid_argument when the value is out of range.
    void set_convergence(double tol);
    /// @brief Choose the largest number of dipole iterations.
    /// @param max_iter Iteration budget (≥ 1).
    /// @throws std::invalid_argument when the value is out of range.
    void set_max_iter(int max_iter);

    /// @return Isotropic polarizability of every MM site [run length³].
    [[nodiscard]] double alpha() const { return alpha_; }
    /// @return Thole damping factor.
    [[nodiscard]] double thole_a() const { return thole_a_; }
    /// @return Largest change of a converged dipole component [run charge × length].
    [[nodiscard]] double tol() const { return tol_; }
    /// @return Iteration budget of the dipoles.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Choose where the hydrogen of each cut bond sits.
    /// @param g Fraction from the QM atom to its MM partner, 0 < g < 1.
    /// @throws std::invalid_argument when `g` is out of range.
    void set_link_scale(double g) { sub_.set_link_scale(g); }
    /// @return Fraction from the QM atom to its MM partner.
    [[nodiscard]] double link_scale() const { return sub_.link_scale(); }
    /// @brief Choose whether every ordinary launch starts from a fresh guess.
    /// @param reset True drops the electronic history before each launch.
    void set_reset_history_each_launch(bool reset) { sub_.set_reset_history_each_launch(reset); }
    /// @return Whether each launch drops the electronic history.
    [[nodiscard]] bool reset_history_each_launch() const { return sub_.reset_history_each_launch(); }

    template <typename E>
    void set_evaluator(E&& e)
        requires(!std::is_lvalue_reference_v<E>)
    {
        sub_.set_evaluator(std::forward<E>(e));
    }
    template <typename E>
    void set_evaluator_ref(E& e)
    {
        sub_.set_evaluator_ref(e);
    }
    template <typename E>
    void set_evaluator(E&) = delete;

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    /// @return Embedded engine energy in run units.
    double last_qm_energy() const { return e_qm_; }
    /// @return Cross LJ energy in run units.
    double last_mm_energy() const { return e_vdw_; }
    /// @return Stationary polarization energy in run units.
    double last_pol_energy() const { return e_pol_; }
    /// @return Completed iterations, zero if disabled or unsuccessful.
    int last_pol_iters() const { return last_pol_iters_; }

  private:
    void prepare_field_(const LaunchContext& ctx, const NearestPairs& pairs);
    void add_forces_(Frame& frame, const NearestPairs& pairs, double coulomb) const;

    std::vector<double> charges_, polarizabilities_, field_, mu_, next_;
    std::vector<std::array<double, 3>> positions_;
    std::vector<int> seen_;
    std::vector<multiscale::internal::DipolePair> tensors_;
    double alpha_ = 1.0;
    double thole_a_ = 0.39;
    double tol_ = 1e-8;
    int max_iter_ = 50;
    multiscale::internal::QmSubsystem sub_;
    multiscale::internal::QmMmVdw vdw_;
    double e_qm_ = 0, e_vdw_ = 0, e_pol_ = 0;
    int last_pol_iters_ = 0;
};

} // namespace ATV::cpu
