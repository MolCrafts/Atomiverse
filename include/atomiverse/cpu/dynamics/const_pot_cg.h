/// @file cpu/dynamics/const_pot_cg.h
/// @brief Constant-potential electrode charge solve via conjugate gradient (E2).
///
/// Same Gaussian elastance \(A\) and electrolyte RHS \(b\) as `ConstPotBO`, but
/// solves \(A Q = \Psi-b\) (and the neutrality projector) with Jacobi-PCG
/// instead of dense inverse. Component on `cpu::md::MD` at `pre_force`; writes
/// electrode charges to `kAtom_charge`. Not a Driver category and not part of
/// `KSpace*`.
#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h" // ElectrodeGroup
#include "atomiverse/cpu/dynamics/electrode_rows.h"

namespace ATV::cpu::md
{

/// @brief Constant-potential CG electrode charge solver (large \(N_{\mathrm{elec}}\)).
///
/// @code
/// cpu::md::ConstPotCG conp(/*eta [1/Å]=*/2.0);
/// conp.add_electrode(/*type=*/1, /*Psi [V]=*/0.0);
/// conp.add_electrode(/*type=*/2, /*Psi [V]=*/1.0);
/// conp.set_convergence(1e-10);
/// sim.on(md::Phase::pre_force).add(std::move(conp));
/// @endcode
class ConstPotCG : public cpu::Component
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @param eta Gaussian charge width \(\eta\) [1/Å] (shared by all
    ///            electrode sites in v1).
    explicit ConstPotCG(double eta);

    /// @brief Register one electrode group (type + applied potential).
    /// @param type Atom type of electrode sites.
    /// @param psi Applied potential [V].
    void add_electrode(int type, double psi);

    [[nodiscard]] std::string name() const override { return "const_pot_cg"; }

    /// @brief Declares the mid-step charge rewrite: under MPI DD the MD
    /// solver posts `ChargePacker` through `ctx.md.comm->forward_comm`.
    [[nodiscard]] bool updates_owned_charges() const override { return true; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        // Same slot as ConstPotBO: before pair/kspace; after Zero*.
        return {ATV::make_binding(ATV::md::Phase::pre_force, -50)};
    }

    void build(const BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& ctx) override;
    /// @brief Electrode sites are re-resolved by tag after atom sorting.
    /// @return true.
    [[nodiscard]] bool requires_tag_index() const override { return true; }
    void destroy(const DestroyContext& ctx) override;

    /// @brief Total charge on electrode group `ie` [e] after last launch.
    /// @param ie Electrode index in registration order.
    [[nodiscard]] double total_charge(std::size_t ie) const;

    /// @brief \(\Psi_{\mathrm{last}}-\Psi_{\mathrm{first}}\) [V].
    [[nodiscard]] double delta_psi() const;

    /// @brief \(\lvert\sum_i Q_i\rvert\) [e] over all electrode sites.
    [[nodiscard]] double neutrality_residual() const;

    /// @brief \(\lVert AQ-(\Psi-b)\rVert_\infty\) after last solve.
    [[nodiscard]] double solve_residual() const { return residual_; }

    /// @brief Number of electrode atoms in the last solve.
    [[nodiscard]] int n_electrode() const { return static_cast<int>(elec_atoms_.size()); }

    /// @brief CG iterations used by the primary \(A v=\Psi-b\) solve (last launch).
    [[nodiscard]] int cg_iterations() const { return cg_iters_primary_; }

    /// @brief Gaussian width \(\eta\) of the electrode sites [1/Å].
    [[nodiscard]] double eta() const noexcept { return eta_; }

    /// @brief Project the electrode charges on \(\sum_i Q_i = 0\) (default) or not.
    /// @param neutral Whether the projection runs.
    void set_electroneutrality(bool neutral) noexcept { electroneutrality_ = neutral; }
    /// @brief Whether the electrode charges sum to zero.
    [[nodiscard]] bool electroneutrality() const noexcept { return electroneutrality_; }

    /// @brief Half-range of the explicit 2D \(xy\) image sum.
    /// @param range Images on each side, 0 for the minimum image (default).
    void set_xy_image_range(int range);
    /// @brief Half-range of the explicit \(xy\) image sum.
    [[nodiscard]] int xy_image_range() const noexcept { return xy_image_range_; }

    /// @brief Build \(A\) again on every launch, for electrodes that move.
    /// @param rebuild Default false: the electrodes are frozen.
    void set_rebuild_matrix_every_step(bool rebuild) noexcept { rebuild_matrix_every_step_ = rebuild; }
    /// @brief Whether every launch builds the matrix.
    [[nodiscard]] bool rebuild_matrix_every_step() const noexcept { return rebuild_matrix_every_step_; }

    /// @brief Convergence of the linear solves.
    /// @param tol Bound on the 2-norm of the residual relative to the
    ///        right-hand side, > 0.
    void set_convergence(double tol);
    /// @brief Relative residual bound.
    [[nodiscard]] double tol() const noexcept { return tol_; }

    /// @brief Limit the iterations of one linear solve. A solve that needs
    ///        more throws.
    /// @param max_iter Iterations, >= 1.
    void set_max_iter(int max_iter);
    /// @brief Iteration limit of one linear solve.
    [[nodiscard]] int max_iter() const noexcept { return max_iter_; }

  private:
    double eta_;
    bool electroneutrality_ = true;
    int xy_image_range_ = 0;
    bool rebuild_matrix_every_step_ = false;
    double tol_ = 1e-12;
    int max_iter_ = 1000;
    units::Conversion potential_units_;
    units::Conversion field_units_;
    double qqrd2e_ = 1.0; ///< The run's qqrd2e, cached at build().
    std::vector<ElectrodeGroup> groups_;

    std::vector<int> elec_atoms_;

    ElectrodeRows sites_; ///< tag order; rows follow sorts
    std::vector<int> elec_group_;
    std::vector<double> psi_vec_;
    std::vector<double> Q_;
    std::vector<double> b_;
    std::vector<double> A_; ///< Row-major elastance [V/e].
    std::vector<double> total_Q_;
    bool matrix_ready_ = false;
    double residual_ = 0.0;
    int cg_iters_primary_ = 0;

    void collect_electrodes_(const cpu::Frame& frame);
    void build_matrix_(const cpu::Frame& frame);
    void build_rhs_(const cpu::Frame& frame);
    void solve_();
    void write_charges_(cpu::Frame& frame) const;
    [[nodiscard]] double pair_A_(double r, double eta_i, double eta_j) const;
    [[nodiscard]] double pair_b_(double r, double q, double eta_i) const;

    /// Jacobi-PCG for dense SPD \(A x = rhs\). Returns iteration count.
    int pcg_solve_(const std::vector<double>& rhs, std::vector<double>& x) const;
};

} // namespace ATV::cpu::md
